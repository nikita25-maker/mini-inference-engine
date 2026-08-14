#!/usr/bin/env python3
"""Run with: torchrun --standalone --nproc-per-node=2 benchmarks/tensor_parallel_demo.py"""
from __future__ import annotations

import argparse
import json
import os
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--input-features", type=int, default=1024)
    parser.add_argument("--output-features", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    try:
        import torch
        import torch.distributed as dist
        from mini_inference.distributed import column_parallel_linear, row_parallel_linear
    except ImportError as exc:
        print(json.dumps({"status": "skipped", "reason": str(exc)}))
        return

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if args.input_features % world_size or args.output_features % world_size:
        raise ValueError("input and output feature counts must be divisible by world size")

    torch.manual_seed(11)
    x = torch.randn(args.batch, args.input_features, device=device)
    weight = torch.randn(args.output_features, args.input_features, device=device)
    expected = x.matmul(weight.t())
    column_actual = column_parallel_linear(x, weight)
    row_actual = row_parallel_linear(x, weight)
    column_error = (column_actual - expected).abs().max().item()
    row_error = (row_actual - expected).abs().max().item()
    if column_error > 1e-4 or row_error > 1e-4:
        raise AssertionError("tensor-parallel result diverged from the full matmul")

    dist.barrier()
    started = time.perf_counter()
    for _ in range(args.iterations):
        column_parallel_linear(x, weight)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if rank == 0:
        print(
            json.dumps(
                {
                    "backend": backend,
                    "world_size": world_size,
                    "column_parallel_max_error": column_error,
                    "row_parallel_max_error": row_error,
                    "column_parallel_mean_ms": elapsed / args.iterations * 1_000,
                    "collectives": ["all_gather", "all_reduce"],
                },
                indent=2,
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
