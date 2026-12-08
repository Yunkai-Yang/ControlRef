from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch import Tensor


def get_fourier_embeds_from_boundingbox(box, embed_dim: int = 256):
    batch_size, num_boxes = box.shape[:2]

    emb = 10000 ** (torch.arange(embed_dim) / embed_dim)
    emb = emb[None, None, None].to(device=box.device, dtype=box.dtype)
    emb = emb * box.unsqueeze(-1)

    emb = torch.stack((emb.sin(), emb.cos()), dim=-1)
    emb = emb.permute(0, 1, 3, 4, 2).reshape(batch_size, num_boxes, embed_dim * 2 * 4)

    return emb


class LoraProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, inner_dim: int = 256, bias: bool = False):
        super().__init__()
        self.a = nn.Linear(in_dim, inner_dim, bias=bias)
        self.b = nn.Linear(inner_dim, out_dim, bias=bias)
    
    def forward(self, x):
        return self.b(self.a(x))

class PixArtAlphaTextProjection(nn.Module):
    def __init__(self, in_features: int, hidden_size: Optional[int] = None, out_features: Optional[int] = None):
        super().__init__()
        if out_features is None:
            out_features = in_features
        if hidden_size is None:
            hidden_size = int(2.67 * in_features)
        
        self.gate_proj = LoraProjection(in_features, hidden_size, 256)
        self.up_proj   = LoraProjection(in_features, hidden_size, 256)
        self.down_proj = LoraProjection(hidden_size, out_features, 256)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class TextBoundingboxProjection(nn.Module):
    def __init__(self, out_dim: int, fourier_dim: int = 256, text_embed_dim: int = 2560):
        super().__init__()
        self.fourier_dim = fourier_dim
        self.text_embed_dim = text_embed_dim
        self.bbox_embed_dim = fourier_dim * 2 * 4

        self.linears = PixArtAlphaTextProjection(
            in_features=self.text_embed_dim + self.bbox_embed_dim,
            out_features=out_dim
        )

    def forward(
        self,
        bbox: List[Tensor],
        text_embedding: List[Tensor],
        layout_seqlens: List[int],
    ):  
        bbox = torch.cat(bbox, dim=0)
        text_embedding = torch.cat(text_embedding, dim=0)

        bbox = get_fourier_embeds_from_boundingbox(bbox.unsqueeze(0), self.fourier_dim).squeeze(0)
        layout_embeds = self.linears(torch.cat((text_embedding, bbox), dim=-1))

        layout_embeds = list(layout_embeds.split(layout_seqlens, dim=0))
        return pad_sequence(layout_embeds, batch_first=True, padding_value=0.0)