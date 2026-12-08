from typing import Tuple, Optional, List

from diffusers.models.transformers.transformer_flux2 import (
    Flux2TransformerBlock,
    Flux2SingleTransformerBlock,
    Flux2Modulation
)

import torch

from .attention import Flux2DualAttention, Flux2SingleAttention
from src.utils.lora import enable_lora

class Flux2DualBlock:
    def __init__(
        self,
        flux_block: Flux2TransformerBlock,
    ):
        self.block = flux_block
        self.attention = Flux2DualAttention(flux_block.attn)
    
    def __call__(
        self,
        dual_hidden_pairs,
        dual_lora_pairs,
        attn_mask: Optional[torch.Tensor] = None,
        RoPE_embeds: Optional[List[torch.Tensor]] = None,
        adaln_inputs = None,
        **kwargs,
    ) -> torch.Tensor:
        block = self.block

        attn_outputs = []
        adaln_params = []

        for i, (img_h, emb_h) in enumerate(dual_hidden_pairs):
            img_temb, emb_temb = adaln_inputs[i]

            (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(img_temb, 2)
            (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(
                emb_temb, 2
            )

            norm_img_h = block.norm1(img_h)
            norm_img_h = (1 + scale_msa) * norm_img_h + shift_msa

            norm_emb_h = block.norm1_context(emb_h)
            norm_emb_h = (1 + c_scale_msa) * norm_emb_h + c_shift_msa

            attn_outputs.append((norm_img_h, norm_emb_h))
            adaln_params.append((gate_msa, shift_mlp, scale_mlp, gate_mlp, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp))
        
        attn_outputs = self.attention(
            dual_hidden_pairs=attn_outputs,
            dual_lora_pairs=dual_lora_pairs,
            attn_mask=attn_mask,
            RoPE_embeds=RoPE_embeds,
        )

        for i, (img_out_h, emb_out_h) in enumerate(attn_outputs):
            img_h, emb_h = dual_hidden_pairs[i]
            img_lora, emb_lora = dual_lora_pairs[i]
            (gate_msa, shift_mlp, scale_mlp, gate_mlp, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp) = adaln_params[i]

            img_out_h = img_out_h * gate_msa
            img_h = img_h + img_out_h

            norm_img_h = block.norm2(img_h)
            norm_img_h = norm_img_h * (1 + scale_mlp) + shift_mlp

            with enable_lora([block.ff], [img_lora]):
                ff_output = block.ff(norm_img_h)
            img_h = img_h + gate_mlp * ff_output

            emb_out_h = c_gate_msa * emb_out_h
            emb_h = emb_h + emb_out_h

            norm_emb_h = block.norm2_context(emb_h)
            norm_emb_h = norm_emb_h * (1 + c_scale_mlp) + c_shift_mlp

            with enable_lora([block.ff_context], [emb_lora]):
                ff_output = block.ff_context(norm_emb_h)
            emb_h = emb_h + c_gate_mlp * ff_output
            
            dual_hidden_pairs[i] = (img_h, emb_h)

        return dual_hidden_pairs


class Flux2SingleBlock:
    def __init__(
        self,
        flux_block: Flux2SingleTransformerBlock,
    ):
        self.block = flux_block
        self.attention = Flux2SingleAttention(flux_block.attn)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        RoPE_embeds: Optional[List[torch.Tensor]] = None,
        lora_enable: Optional[str] = None,
        adaln_inputs = None,
    ):
        block = self.block

        mod_shift, mod_scale, mod_gate = Flux2Modulation.split(adaln_inputs, 1)[0]

        norm_hidden_states = block.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift

        attn_output = self.attention(
            hidden_states=norm_hidden_states,
            attn_mask=attn_mask,
            RoPE_embeds=RoPE_embeds,
            lora_enable=lora_enable,
        )

        return hidden_states + mod_gate * attn_output