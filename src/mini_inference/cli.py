from __future__ import annotations

import argparse
import json

from .engines import ContinuousBatchingEngine, NaiveEngine, StaticBatchEngine
from .kv_cache import PagedKVCacheManager
from .model import ToyAutoregressiveModel, make_requests
from .types import SchedulerConfig


def main() -> None:
    parser = argparse.ArgumentParser(prog="mini-engine")
    parser.add_argument("--engine", choices=("naive", "static", "continuous"), default="continuous")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--prompt-length", type=int, default=8)
    parser.add_argument("--output-length", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prefix-cache", action="store_true")
    args = parser.parse_args()

    requests = make_requests(args.requests, args.prompt_length, args.output_length, staggered=True)
    model = ToyAutoregressiveModel()
    if args.engine == "naive":
        engine = NaiveEngine(model)
        results = engine.generate(requests)
    elif args.engine == "static":
        engine = StaticBatchEngine(model, args.batch_size)
        results = engine.generate(requests)
    else:
        cache = PagedKVCacheManager(1024, 16, enable_prefix_cache=args.prefix_cache)
        engine = ContinuousBatchingEngine(model, cache, SchedulerConfig(args.batch_size, args.batch_size))
        results = engine.run(requests)
    print(
        json.dumps(
            {
                "engine": args.engine,
                "completed": len(results),
                "decode_calls": model.stats.batch_calls,
                "prefill_tokens": model.stats.prefill_tokens,
                "sample": {
                    "request_id": results[0].request_id,
                    "generated_token_ids": results[0].generated_token_ids,
                } if results else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
