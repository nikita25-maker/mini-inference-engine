# Milestones

| Version | Capability | Evidence |
|---|---|---|
| V0 | Sequential request-at-a-time generation | `NaiveEngine`; benchmark call count |
| V1 | Fixed static batches | `StaticBatchEngine`; throughput comparison |
| V2 | Iteration-level continuous batching | arrivals, backfill, batch history, lifecycle tests |
| V3 | Fixed-block KV allocator | block tables, atomic allocation, refcounts, pressure and fragmentation metrics |
| V4 | Cumulative-prefix KV reuse | LRU cached blocks, active/cache refs, eviction, prefill benchmark |
| V5 | GPU kernel optimization | eager/compiled/Triton RMSNorm, validation and benchmark harness |
| V6 | Tensor parallel inference lab | column/all-gather and row/all-reduce paths under `torchrun` |

## Completion criteria

- Core algorithms run with the Python standard library.
- Engine outputs are invariant across V0/V1/V2.
- Scheduler admits arrivals and backfills completed slots.
- KV invariants survive allocation, rollback, sharing, freeing, and eviction.
- Prefix caching reduces prefill work without changing generated tokens.
- Hardware-only commands skip clearly when optional dependencies are absent.
- GPU/distributed implementations include correctness checks before timing.

