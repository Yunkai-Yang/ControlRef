import torch
import torch.nn as nn

class RopeEmbedder(nn.Module):
    def __init__(
        self,
        theta: float = 256.0,
        axes_dims: list[int] = (16, 56, 56),
    ):
        super().__init__()
        self.theta = theta
        self.axes_dims = axes_dims

    def _compute_freqs_for_axis(self, pos: torch.Tensor, dim: int) -> torch.Tensor:
        device = pos.device
        powers = torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim
        freqs = 1.0 / (self.theta ** powers)
        freqs_matrix = torch.outer(pos.to(torch.float64), freqs)
        ones = torch.ones_like(freqs_matrix)
        return torch.polar(ones, freqs_matrix).to(torch.complex64)

    def forward(self, ids: torch.Tensor):
        results = []
        for i, dim in enumerate(self.axes_dims):
            axis_pos = ids[:, i]
            axis_freqs = self._compute_freqs_for_axis(axis_pos, dim)
            results.append(axis_freqs)

        return torch.cat(results, dim=-1)