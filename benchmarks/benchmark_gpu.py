#!/usr/bin/env python3
"""Benchmark RMSNorm variants with synchronized, warmed-up measurements."""
from __future__ import annotations

import argparse
import json
import statistics
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    try:
        import torch
        from mini_inference.gpu_kernels import (
            compiled_rms_norm,
            rms_norm_pytorch,
            rms_norm_triton,
            triton_available,
            validate_rms_norm,
        )
    except ImportError as exc:
        print(json.dumps({"status": "skipped", "reason": str(exc)}, indent=2))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    x = torch.randn(args.rows, args.width, device=device, dtype=dtype)
    weight = torch.randn(args.width, device=device, dtype=dtype)
    variants = [("pytorch", rms_norm_pytorch)]
    if hasattr(torch, "compile"):
        variants.append(("torch.compile", compiled_rms_norm()))
    if triton_available():
        variants.append(("triton", rms_norm_triton))

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    rows = []
    reference = rms_norm_pytorch(x.float(), weight.float())
    for name, function in variants:
        try:
            for _ in range(args.warmup):
                actual = function(x, weight)
            max_abs_error = (actual.float() - reference).abs().max().item()
            sync()
            samples = []
            for _ in range(args.iterations):
                started = time.perf_counter()
                function(x, weight)
                sync()
                samples.append((time.perf_counter() - started) * 1_000)
        except Exception as exc:
            rows.append(
                {
                    "implementation": name,
                    "status": "skipped",
                    "reason": "%s: %s" % (type(exc).__name__, str(exc).splitlines()[0]),
                }
            )
            continue
        median_ms = statistics.median(samples)
        bytes_moved = (x.numel() * 2 + weight.numel()) * x.element_size()
        rows.append(
            {
                "implementation": name,
                "status": "ok",
                "median_ms": round(median_ms, 4),
                "approx_bandwidth_gb_s": round(bytes_moved / (median_ms / 1_000) / 1e9, 2),
                "max_abs_error": max_abs_error,
            }
        )
    print(json.dumps({"validation": validate_rms_norm(), "benchmarks": rows}, indent=2))


if __name__ == "__main__":
    main()
