"""V6 tensor-parallel primitives used by the torchrun demo."""
from __future__ import annotations

try:
    import torch
    import torch.distributed as dist
except ImportError as exc:  # pragma: no cover - depends on optional environment
    raise ImportError("V6 requires PyTorch: install with `pip install -e '.[gpu]'`") from exc


def column_parallel_linear(x: "torch.Tensor", weight: "torch.Tensor", group=None) -> "torch.Tensor":
    """Shard output features, then all-gather the output activations."""
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if weight.shape[0] % world_size:
        raise ValueError("output features must be divisible by world size")
    local_weight = weight.chunk(world_size, dim=0)[rank].contiguous()
    local_output = x.matmul(local_weight.t())
    gathered = [torch.empty_like(local_output) for _ in range(world_size)]
    dist.all_gather(gathered, local_output, group=group)
    return torch.cat(gathered, dim=-1)


def row_parallel_linear(x: "torch.Tensor", weight: "torch.Tensor", group=None) -> "torch.Tensor":
    """Shard input features and sum partial outputs with all-reduce."""
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if weight.shape[1] % world_size:
        raise ValueError("input features must be divisible by world size")
    local_x = x.chunk(world_size, dim=-1)[rank].contiguous()
    local_weight = weight.chunk(world_size, dim=1)[rank].contiguous()
    output = local_x.matmul(local_weight.t())
    dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
    return output

