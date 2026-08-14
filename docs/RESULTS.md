# Local verification results

Captured on 2026-08-10 on an Apple Silicon macOS host. Absolute timings are not
portable; the scripts are the source of truth for a new machine.

## Scheduler throughput

Command:

```bash
PYTHONPATH=src python3 benchmarks/benchmark_engines.py \
  --requests 32 --prompt-length 16 --output-length 24 --batch-size 8 --repeats 5
```

| Engine | Median seconds | Requests/s | Output tokens/s | Decode calls |
|---|---:|---:|---:|---:|
| V0 naïve | 0.422795 | 75.69 | 922.43 | 390 |
| V1 static | 0.104182 | 307.16 | 3,743.47 | 96 |
| V2 continuous | 0.093097 | 343.73 | 4,189.19 | 62 |

Continuous batching improved request throughput by about 12% over static for
this mixed-length arrival trace and by about 4.5x over naïve execution. Its key
mechanical win is fewer decode calls because completed slots are backfilled.

## Prefix cache

With 32 serialized requests sharing a 128-token prefix:

| Prefix cache | Seconds | Prefill tokens computed | Blocks reused |
|---|---:|---:|---:|
| Off | 0.058058 | 4,128 | 0 |
| On | 0.015798 | 160 | 248 |

The cache reduced modeled prefill work by 96.1%. Each request still computes its
one-token unique suffix; full shared blocks are reused.

## Kernel lab

PyTorch 2.8.0 was installed in a temporary Python 3.9 environment for validation.
For a small 128 x 256 float32 input, eager RMSNorm matched the float32 reference
exactly and measured 0.0424 ms median. `torch.compile` was exercised but skipped
after Inductor could not find the host C++ standard-library header `<algorithm>`.
Triton was unavailable because this host has no NVIDIA GPU.

## Distributed lab

Two local Gloo ranks were launched with explicit localhost rendezvous. The
column-parallel result had zero max error; the row-parallel result had
`9.5367431640625e-07` max error. Both `all_gather` and `all_reduce` executed.
NCCL, NVLink, and multi-node transports require appropriate NVIDIA hardware and
were not available on this host.

