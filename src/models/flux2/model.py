from typing import Any, Dict, Optional, Union, List, Tuple
from dataclasses import dataclass

from diffusers.configuration_utils import ConfigMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.modeling_utils import ModelMixin
from diffusers.loaders.peft import PeftAdapterMixin
from diffusers.loaders import FromOriginalModelMixin, FluxTransformer2DLoadersMixin
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.attention import AttentionMixin
from diffusers import Flux2Transformer2DModel
from diffusers.utils.outputs import BaseOutput
from torch.nn.utils.rnn import pad_sequence
import torch

from .modules.layout_embedder import TextBoundingboxProjection
from .modules.rope_embedder import RopeEmbedder
from .modules.block import Flux2DualBlock, Flux2SingleBlock
from .mixin.preprocess import PreprocessMixin
from .mixin.lora_hook_mixin import LoraHookMixin
from src.utils.lora import enable_lora

@dataclass
class Flux2Transformer2DModelOutput(BaseOutput):
    sample: "torch.Tensor"
    kv_cache = None

class Flux2VariantTransformer(
    ModelMixin,
    ConfigMixin,
    PeftAdapterMixin,
    FromOriginalModelMixin,
    FluxTransformer2DLoadersMixin,
    CacheMixin,
    AttentionMixin,
    PreprocessMixin,
    LoraHookMixin,
):
    @register_to_config
    def __init__(
        self,
        flux_transformer: Flux2Transformer2DModel,
        use_cond: bool = True,
        **args,
    ):
        super().__init__()
        self.dual_blocks = [
            Flux2DualBlock(block)
            for block in flux_transformer.transformer_blocks
        ]
        self.single_blocks = [
            Flux2SingleBlock(block)
            for block in flux_transformer.single_transformer_blocks
        ]
        self.transformer = flux_transformer

        self.rope_embedder = RopeEmbedder(
            theta=flux_transformer.config.rope_theta, axes_dims=flux_transformer.config.axes_dims_rope
        )

        if use_cond:
            self.layout_embbedder = TextBoundingboxProjection(
                fourier_dim=64,
                out_dim=flux_transformer.inner_dim,
                text_embed_dim=flux_transformer.config.joint_attention_dim,
            )

    @property
    def config(self):
        return self.transformer.config
        
    def preprocess_latents(
        self,
        hidden_states,
        encoder_hidden_states,
        device,
        cond_dict = None,
    ):
        return self._preprocess_latents(
            hidden_states,
            encoder_hidden_states,
            device=device,
            ref_info=cond_dict,
        )
    
    def _blend_dual_stream_adaln_inputs(
        self,
        dual_adaln_inputs,
        adaln_inputs,
        modulator_pair,
    ):
        img_modulator, txt_modulator = modulator_pair
        for img_temb, emb_temb in adaln_inputs:
            img_adaln_input = img_modulator(img_temb)           
            txt_adaln_input = txt_modulator(emb_temb)
            dual_adaln_inputs.append((img_adaln_input, txt_adaln_input))
        
        return dual_adaln_inputs
    
    def _blend_single_stream_adaln_inputs(
        self,
        main_adaln_inputs,
        adaln_inputs,
        dual_seq_lens,
        single_stream_modulator,
    ):
        BS = main_adaln_inputs.shape[0]
        for (img_len, emb_len), (img_temb, emb_temb) in zip(dual_seq_lens, adaln_inputs):
            img_adaln_input = single_stream_modulator(img_temb).unsqueeze(1).expand(-1, img_len, -1)
            txt_adaln_input = single_stream_modulator(emb_temb).unsqueeze(1).expand(-1, emb_len, -1)
            
            main_adaln_inputs = torch.cat([
                main_adaln_inputs, img_adaln_input, txt_adaln_input
            ], dim=1)

        return main_adaln_inputs
    
    def image_tokenize(self, hidden_states: torch.Tensor):
        hidden_states, _ = self.pack_latents(hidden_states)
        return self.transformer.x_embedder(hidden_states)
    
    def tokenize(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        cond_dict = None,
    ):
        transformer = self.transformer
        hidden_states = transformer.x_embedder(hidden_states)
        encoder_hidden_states = transformer.context_embedder(encoder_hidden_states)

        if cond_dict is not None:
            layout_embedding = self.layout_embbedder(
                bbox=cond_dict["bbox_emb"],
                text_embedding=cond_dict["region_txt_emb"],
                layout_seqlens=cond_dict["layout_seqlens"],
            )

            ref_tokens = torch.cat(cond_dict["ref_image"], dim=0)
            ref_tokens = transformer.x_embedder(ref_tokens)
            ref_tokens = list(ref_tokens.split(cond_dict["ref_seqlens"], dim=0))
            ref_tokens = pad_sequence(ref_tokens, batch_first=True, padding_value=0.0)

            cond_dict = {
                "tokens_pair": [ref_tokens, layout_embedding],
                "gsc_mask": cond_dict["gsc_mask"],
            }

        return hidden_states, encoder_hidden_states, cond_dict

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        return_dict: bool = True,
        guidance: Optional[torch.Tensor] = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        cond_dict = None,
        patchified: bool = False,
        tokenized: bool = False,
        RoPE_embeds: Optional[torch.Tensor] = None,
        cond_lora_pairs = [["ref", "layout"]],
        main_lora_name = "default",
        latents_shape: Optional[List[int]] = None,
        ref_fixed_timestep: float = 0.0,
    ):
        _dtype = hidden_states.dtype
        device = hidden_states.device
        transformer = self.transformer

        timestep = timestep.to(_dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(_dtype) * 1000
        
        temb = transformer.time_guidance_embed(timestep, guidance)
        single_adaln_inputs = transformer.single_stream_modulation(temb)
        dual_img_adaln_input = transformer.double_stream_modulation_img(temb)
        dual_emb_adaln_input = transformer.double_stream_modulation_txt(temb)
        dual_adaln_inputs = [(dual_img_adaln_input, dual_emb_adaln_input)]

        if not patchified:
            BS, C, H, W = hidden_states.shape
            (
                hidden_states,
                encoder_hidden_states,
                RoPE_embeds,
                cond_dict
            ) = self.preprocess_latents(
                hidden_states, encoder_hidden_states, device, cond_dict
            )
        else:
            BS, C, H, W = latents_shape
        
        if not tokenized:
            hidden_states, encoder_hidden_states, cond_dict = self.tokenize(
                hidden_states,
                encoder_hidden_states,
                cond_dict,
            )

        denoising_len = hidden_states.shape[1]
        txt_len = encoder_hidden_states.shape[1]
        dual_hidden_pairs = [[hidden_states, encoder_hidden_states]]
        dual_lora_pairs = [["", ""]]

        if cond_dict is not None:
            ref_tokens, layout_embedding = cond_dict["tokens_pair"]
            dual_hidden_pairs.append([ref_tokens, layout_embedding])
            dual_lora_pairs.extend(cond_lora_pairs)
            ref_fixed_temb = transformer.time_guidance_embed(
               torch.full_like(timestep, ref_fixed_timestep * 1000) , guidance
            )

            dual_adaln_inputs = self._blend_dual_stream_adaln_inputs(
                dual_adaln_inputs,
                [(ref_fixed_temb, temb)],
                (transformer.double_stream_modulation_img, transformer.double_stream_modulation_txt)
            )
            single_adaln_inputs = single_adaln_inputs.unsqueeze(1).expand(
                -1,
                denoising_len + txt_len,
                -1,
            )
            single_adaln_inputs = self._blend_single_stream_adaln_inputs(
                single_adaln_inputs,
                [(ref_fixed_temb, temb)],
                [(ref_tokens.shape[1], layout_embedding.shape[1])],
                transformer.single_stream_modulation,
            )
            attn_mask = cond_dict["gsc_mask"]
        else:
            attn_mask = None

        for index_block, block in enumerate(self.dual_blocks):
            dual_hidden_pairs = block(
                dual_hidden_pairs=dual_hidden_pairs,
                adaln_inputs=dual_adaln_inputs,
                dual_lora_pairs=dual_lora_pairs,
                attn_mask=attn_mask,
                RoPE_embeds=RoPE_embeds,)
        
        hidden_states = torch.cat([x for pair in dual_hidden_pairs for x in pair], dim=1)
        for index_block, block in enumerate(self.single_blocks):
            hidden_states = block(
                hidden_states=hidden_states,
                adaln_inputs=single_adaln_inputs,
                RoPE_embeds=RoPE_embeds,
                attn_mask=attn_mask,
                lora_enable=main_lora_name,)
        
        hidden_states = hidden_states[:, :denoising_len]
        hidden_states = transformer.norm_out(hidden_states, temb)
        output = transformer.proj_out(hidden_states)
        output = self.unpack(output, H, W, C)

        if not return_dict:
            return (output,)

        return Flux2Transformer2DModelOutput(sample=output)

