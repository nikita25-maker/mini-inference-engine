# mini-inference-engine

An inspectable inference-runtime lab that grows from `for request: generate()`
into continuous batching, paged KV memory, prefix reuse, a Triton kernel, and
tensor parallel collectives. The core runs on stock Python; PyTorch/CUDA/Triton
are optional for the hardware milestones.

## Quick start

```bash
cd outputs/mini-inference-engine
PYTHONPATH=src python3 -m mini_inference.cli --engine continuous
make test
make benchmark
make benchmark-prefix
```

Or install it in a virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
mini-engine --engine continuous --requests 16 --batch-size 8
```

## What is implemented

- **V0 — naïve:** completes each request before starting the next.
- **V1 — static batching:** amortizes one model call over a fixed request group.
- **V2 — continuous batching:** admits arrivals and backfills freed slots at
  token boundaries, with sequence and token budgets.
- **V3 — KV cache management:** fixed-size physical blocks, per-sequence block
  tables, reference counts, atomic rollback, fragmentation/pressure metrics,
  and LRU eviction.
- **V4 — prefix caching:** reuses full KV blocks keyed by cumulative token
  prefixes and charges prefill only for uncached suffixes.
- **V5 — GPU optimization:** compares float32-accumulating RMSNorm in PyTorch,
  `torch.compile`, and Triton.
- **V6 — multi-process tensor parallelism:** demonstrates column parallel +
  `all_gather` and row parallel + `all_reduce`, using NCCL or CPU Gloo.

See [the architecture](docs/ARCHITECTURE.md) for the state machine and allocator
invariants, and [the milestone checklist](docs/MILESTONES.md) for completion
criteria. [Local verification results](docs/RESULTS.md) record the benchmark and
hardware checks performed while building this version.

## Benchmarks

The toy model performs deterministic work with a fixed per-call component. It
does not pretend to report GPU performance; it makes batching effects measurable
without downloading weights. Run the scripts on the target machine rather than
comparing the absolute numbers below.

```bash
make benchmark
make benchmark-prefix
```

The engine benchmark mixes short and long outputs and staggered arrivals. It
reports request throughput, output-token throughput, prefill/decode call counts,
and scheduler steps. The prefix benchmark serializes requests with a shared
128-token prefix so reuse is easy to inspect.

## GPU kernel lab

```bash
pip install -e '.[gpu]'
make gpu                         # eager and torch.compile

# Linux + NVIDIA GPU
pip install -e '.[triton]'
make gpu                         # adds Triton
```

The benchmark warms each implementation, synchronizes CUDA, validates maximum
absolute error against float32 RMSNorm, and reports median milliseconds plus
approximate memory bandwidth. Profiling follow-up:

```bash
nsys profile python benchmarks/benchmark_gpu.py
ncu python benchmarks/benchmark_gpu.py --iterations 10
```

## Tensor-parallel lab

PyTorch is the only required optional dependency. Two CPU processes use Gloo;
CUDA processes select NCCL automatically.

```bash
pip install -e '.[gpu]'
PYTHONPATH=src torchrun --nnodes=1 --nproc-per-node=2 \
  --master-addr=127.0.0.1 --master-port=29671 \
  benchmarks/tensor_parallel_demo.py
```

On a multi-GPU machine, limit visible devices as appropriate. Feature dimensions
must be divisible by world size. The demo first checks both sharded outputs
against the full matmul, then times the column-parallel path.

## Repository map

```text
src/mini_inference/
  engines.py        V0, V1, V2 scheduler implementations
  kv_cache.py       V3 block allocator and V4 prefix cache
  model.py          deterministic batched model + cost accounting
  gpu_kernels.py    V5 eager, compiled, and Triton RMSNorm
  distributed.py    V6 tensor-parallel linear primitives
benchmarks/         reproducible CLI benchmark entry points
tests/              scheduler, allocator, pressure, and reuse tests
docs/               design rationale and milestone criteria
```

## Design honesty

The KV manager stores token identities and allocation metadata, not real
per-layer K/V tensors. The toy model is deliberately small and deterministic.
Those choices keep the runtime mechanics readable and testable. V5 and V6 are
the places where actual PyTorch tensors, CUDA kernels, NCCL/Gloo collectives, and
hardware timing enter the project.
