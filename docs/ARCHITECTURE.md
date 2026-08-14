# Architecture

`mini-inference-engine` separates model execution, scheduling, and KV memory so
each milestone can be measured independently.

```text
GenerationRequest
       |
       v
ContinuousBatchingEngine ---- iteration admission / decode / completion
       |                 \
       |                  +--> PagedKVCacheManager
       |                       block tables, refcounts, LRU prefix cache
       v
ToyAutoregressiveModel
prefill_batch + decode_batch
```

## Scheduler state machine

```text
future --arrival_step--> waiting --KV allocation--> running --EOS/length--> finished
                                      |                  |
                                      +--pressure--------+
```

On every iteration the scheduler:

1. Releases newly arrived requests into the FIFO waiting queue.
2. Admits as many requests as the sequence and KV-capacity limits allow.
3. Reserves append blocks before forming the decode batch.
4. Calls the model once for one token per scheduled sequence.
5. Appends KV slots, finishes eligible sequences, frees their blocks, and backfills.

This is iteration-level continuous batching: a request that finishes does not
hold its slot until other members of its original batch finish.

## Paged KV cache

Logical sequence tokens map to fixed-size physical blocks:

```text
sequence A [0..15] [16..31] [32..]
              |        |       |
block table  [7,       2,      11]
              |        |       |
physical KV pool: 0 1 2 3 4 5 6 7 8 9 10 11 ...
```

The implementation tracks allocation/frees, failures, high watermark, active
internal fragmentation, pressure, reuse, and eviction. Allocation is atomic:
partially allocated block tables roll back if pressure cannot be relieved.

Full prompt blocks are immutable and cacheable. Cache keys use the entire
cumulative token prefix at each block boundary. This matters: an equal token
chunk at a different position does **not** have equal keys or equal transformer
KV state. The cache holds one reference and active sequences hold additional
references. Only cache-only LRU blocks can be evicted.

## Model boundary

The deterministic toy model is not a transformer. It exists to make scheduling
reproducible on any laptop. It models two costs:

- a fixed per-call cost, analogous to launch/dispatch overhead;
- per-token work, analogous to model compute.

Its output is invariant to batch composition, so every engine can be checked for
semantic equivalence. `ModelStats` separately records prefill calls/tokens,
decode calls/tokens, and synthetic work.

## GPU and distributed labs

`gpu_kernels.py` implements RMSNorm in eager PyTorch, `torch.compile`, and a
one-program-per-row Triton kernel with float32 accumulation. The benchmark uses
warmups, synchronization, median latency, validation against float32, and an
approximate bandwidth calculation.

`distributed.py` implements both common tensor-parallel linear patterns:

- column parallel: shard output features, compute local outputs, `all_gather`;
- row parallel: shard input features, compute partial outputs, `all_reduce`.

The `torchrun` demo selects NCCL on CUDA and Gloo on CPU, validates both paths
against an unsharded matmul, and reports collective latency. It intentionally
keeps full weights on each rank before slicing: this is a correctness lab, not a
production checkpoint loader.

## Intentional boundaries

This project teaches inference-runtime mechanisms, not production serving. It
does not load Hugging Face weights, expose an HTTP API, implement sampling, or
store real per-layer K/V tensors. Those are useful follow-on projects once the
scheduler and allocator behavior is understood.

