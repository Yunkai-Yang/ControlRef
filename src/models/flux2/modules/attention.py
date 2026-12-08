from typing import Tuple, Optional, List

from diffusers.utils.torch_utils import maybe_allow_in_graph
from diffusers.models.transformers.transformer_flux2 import (
    Flux2Attention,
    Flux2ParallelSelfAttention
)
from diffusers.models.attention_dispatch import dispatch_attention_fn
from torch import nn

import torch

from src.utils.lora import enable_lora
from src.utils.rope import apply_rotary_emb

class Flux2DualAttention:
    def __init__(
        self,
        flux_attn: Flux2Attention,
    ):
        self.heads = flux_attn.heads
        self.attention = flux_attn
    
    def __call__(
        self,
        dual_hidden_pairs,
        dual_lora_pairs,
        attn_mask: Optional[torch.Tensor] = None,
        RoPE_embeds: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        attn = self.attention
        n_head = self.heads
        _dtype = dual_hidden_pairs[0][0].dtype
        
        query = []
        key = []
        value = []
        h_lens = []

        for i, (img_h, emb_h) in enumerate(dual_hidden_pairs):
            img_lora, emb_lora = dual_lora_pairs[i]

            with enable_lora([attn.to_q, attn.to_k, attn.to_v], [img_lora]):
                _query = attn.to_q(img_h).unflatten(-1, (n_head, -1))
                _key = attn.to_k(img_h).unflatten(-1, (n_head, -1))
                _value = attn.to_v(img_h)
                
            _query = attn.norm_q(_query)
            _key = attn.norm_k(_key)

            query.append(_query)
            key.append(_key)
            value.append(_value)
            h_lens.append(img_h.shape[1])

            with enable_lora([attn.add_q_proj, attn.add_k_proj, attn.add_v_proj], [emb_lora]):
                _query = attn.add_q_proj(emb_h).unflatten(-1, (n_head, -1))
                _key = attn.add_k_proj(emb_h).unflatten(-1, (n_head, -1))
                _value = attn.add_v_proj(emb_h)

            _query = attn.norm_added_q(_query)
            _key = attn.norm_added_k(_key)

            query.append(_query)
            key.append(_key)
            value.append(_value)
            h_lens.append(emb_h.shape[1])

        query = torch.cat(query, dim=1)
        key = torch.cat(key, dim=1)
        value = torch.cat(value, dim=1).unflatten(-1, (n_head, -1))

        query = apply_rotary_emb(query, RoPE_embeds)
        key = apply_rotary_emb(key, RoPE_embeds)

        if attn_mask is not None and attn_mask.ndim < 4:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask[:, None, None, :]
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask[:, None, :, :]

        attn_output = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=None,
            parallel_config=None
        ).flatten(2, 3).to(_dtype)

        attn_output = list(attn_output.split(h_lens, dim=1))

        for i, (img_lora, emb_lora) in enumerate(dual_lora_pairs):
            img_attn_out = attn_output[i*2]
            emb_attn_out = attn_output[i*2+1]

            with enable_lora([attn.to_out[0]], [img_lora]):
                img_attn_out = attn.to_out[0](img_attn_out)
                img_attn_out = attn.to_out[1](img_attn_out)
            
            with enable_lora([attn.to_add_out], [emb_lora]):
                emb_attn_out = attn.to_add_out(emb_attn_out)

            dual_hidden_pairs[i] = [img_attn_out, emb_attn_out]
        
        return dual_hidden_pairs

class Flux2SingleAttention:
    def __init__(
        self,
        flux_attn: Flux2ParallelSelfAttention,
    ):
        self.attention = flux_attn

    def __call__(
        self,
        hidden_states: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        RoPE_embeds: Optional[List[torch.Tensor]] = None,
        lora_enable: Optional[str] = None,
    ):
        attn = self.attention
        _dtype = hidden_states.dtype

        with enable_lora([attn.to_qkv_mlp_proj], [lora_enable]):
            hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1
        )

        query, key, value = qkv.chunk(3, dim=-1)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        query = apply_rotary_emb(query, RoPE_embeds)
        key = apply_rotary_emb(key, RoPE_embeds)

        if attn_mask is not None and attn_mask.ndim < 4:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask[:, None, None, :]
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask[:, None, :, :]

        attn_output = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=None,
            parallel_config=None
        ).flatten(2, 3).to(_dtype)

        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)

        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=-1)
        with enable_lora([attn.to_out], [lora_enable]):
            hidden_states = attn.to_out(hidden_states)

        return hidden_states