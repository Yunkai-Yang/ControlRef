import torch

class RefPositionMixin:
    @staticmethod
    def process_ref_pos_id(start, size):
        axes = [torch.arange(x0, x0 + span, dtype=torch.int32) for x0, span in zip(start, size)]
        grids = torch.meshgrid(axes, indexing="ij")
        return torch.stack(grids, dim=-1).flatten(0, 1)