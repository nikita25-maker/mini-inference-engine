#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time

from mini_inference import (
    ContinuousBatchingEngine,
    GenerationRequest,
    PagedKVCacheManager,
    SchedulerConfig,
    ToyAutoregressiveModel,
)


def run(enabled, count, prefix_length, block_size):
    shared = tuple(range(1, prefix_length + 1))
    requests = [
        GenerationRequest("request-%d" % index, shared + (30_000 + index,), max_new_tokens=4)
        for index in range(count)
    ]
    model = ToyAutoregressiveModel(call_overhead=500, token_work=80)
    cache = PagedKVCacheManager(4096, block_size, enable_prefix_cache=enabled)
    engine = ContinuousBatchingEngine(model, cache, SchedulerConfig(1, 1))
    started = time.perf_counter()
    engine.run(requests)
    elapsed = time.perf_counter() - started
    return {
        "prefix_cache": enabled,
        "seconds": round(elapsed, 6),
        "prefill_tokens_computed": model.stats.prefill_tokens,
        "cache_hits": cache.metrics.cache_hits,
        "blocks_reused": cache.metrics.blocks_reused,
        "evictions": cache.metrics.evictions,
        "synthetic_work_units": model.stats.synthetic_work_units,
    }


def main():
    parser = argparse.ArgumentParser(description="Measure shared-prefix KV reuse")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--prefix-length", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()
    rows = [
        run(False, args.requests, args.prefix_length, args.block_size),
        run(True, args.requests, args.prefix_length, args.block_size),
    ]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

