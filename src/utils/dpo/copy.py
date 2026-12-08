import torch

def tensor_copy(item, dim: int = 0):
    if isinstance(item, torch.Tensor):
        return torch.cat([item, item], dim=dim)
    elif isinstance(item, list):
        return [tensor_copy(it, dim) for it in item]
    return item