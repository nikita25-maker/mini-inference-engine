#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict

from mini_inference import (
    ContinuousBatchingEngine,
    NaiveEngine,
    PagedKVCacheManager,
    SchedulerConfig,
    StaticBatchEngine,
    ToyAutoregressiveModel,
)
from mini_inference.model import make_requests
from mini_inference.types import GenerationRequest


def measure(name, factory, requests, repeats):
    samples = []
    last_model = None
    last_engine = None
    for _ in range(repeats):
        model = ToyAutoregressiveModel(call_overhead=10_000, token_work=15)
        engine = factory(model)
        started = time.perf_counter()
        engine.generate(requests) if hasattr(engine, "generate") else engine.run(requests)
        samples.append(time.perf_counter() - started)
        last_model = model
        last_engine = engine
    elapsed = statistics.median(samples)
    output_tokens = sum(request.max_new_tokens for request in requests)
    return {
        "engine": name,
        "requests": len(requests),
        "output_tokens": output_tokens,
        "median_seconds": round(elapsed, 6),
        "requests_per_second": round(len(requests) / elapsed, 2),
        "output_tokens_per_second": round(output_tokens / elapsed, 2),
        "prefill_calls": last_model.stats.prefill_calls,
        "decode_calls": last_model.stats.batch_calls,
        "synthetic_work_units": last_model.stats.synthetic_work_units,
        "scheduler_steps": getattr(last_engine, "step_id", None),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare V0, V1, and V2 runtime throughput")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--prompt-length", type=int, default=16)
    parser.add_argument("--output-length", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    base = make_requests(args.requests, args.prompt_length, args.output_length, staggered=False)
    # Deliberately mix short and long outputs. Static batches leave slots idle as
    # short requests finish; continuous batching can backfill them.
    requests = [
        GenerationRequest(
            request.request_id,
            request.prompt_token_ids,
            max(1, args.output_length // 4) if index % 3 else args.output_length,
            arrival_step=index // 2,
        )
        for index, request in enumerate(base)
    ]
    rows = [
        measure("V0 naive", lambda model: NaiveEngine(model), requests, args.repeats),
        measure("V1 static", lambda model: StaticBatchEngine(model, args.batch_size), requests, args.repeats),
        measure(
            "V2 continuous",
            lambda model: ContinuousBatchingEngine(
                model,
                PagedKVCacheManager(4096, block_size=16),
                SchedulerConfig(args.batch_size, args.batch_size),
            ),
            requests,
            args.repeats,
        ),
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    columns = ("engine", "median_seconds", "requests_per_second", "output_tokens_per_second", "decode_calls")
    print(" | ".join(columns))
    print(" | ".join("---" for _ in columns))
    for row in rows:
        print(" | ".join(str(row[column]) for column in columns))


if __name__ == "__main__":
    main()
