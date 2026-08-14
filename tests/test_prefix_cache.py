import unittest

from mini_inference import (
    ContinuousBatchingEngine,
    GenerationRequest,
    PagedKVCacheManager,
    SchedulerConfig,
    ToyAutoregressiveModel,
)


class PrefixCacheTests(unittest.TestCase):
    def _run(self, enabled):
        shared = tuple(range(1, 17))
        requests = [
            GenerationRequest("r%d" % i, shared + (100 + i,), max_new_tokens=2)
            for i in range(6)
        ]
        model = ToyAutoregressiveModel(call_overhead=0, token_work=1)
        cache = PagedKVCacheManager(64, block_size=4, enable_prefix_cache=enabled)
        engine = ContinuousBatchingEngine(model, cache, SchedulerConfig(1, 1))
        results = engine.run(requests)
        return model, cache, results

    def test_prefix_cache_reduces_prefill_work_without_changing_tokens(self):
        plain_model, _, plain_results = self._run(False)
        cached_model, cache, cached_results = self._run(True)
        self.assertLess(cached_model.stats.prefill_tokens, plain_model.stats.prefill_tokens)
        self.assertGreater(cache.metrics.cache_hits, 0)
        self.assertEqual(
            [r.generated_token_ids for r in plain_results],
            [r.generated_token_ids for r in cached_results],
        )


if __name__ == "__main__":
    unittest.main()

