import unittest

from mini_inference import (
    ContinuousBatchingEngine,
    GenerationRequest,
    NaiveEngine,
    PagedKVCacheManager,
    SchedulerConfig,
    StaticBatchEngine,
    ToyAutoregressiveModel,
)
from mini_inference.model import make_requests


class EngineTests(unittest.TestCase):
    def test_all_engines_produce_identical_tokens(self):
        requests = make_requests(9, prompt_length=5, output_length=7)
        outputs = []

        model = ToyAutoregressiveModel(call_overhead=0, token_work=1)
        outputs.append(NaiveEngine(model).generate(requests))

        model = ToyAutoregressiveModel(call_overhead=0, token_work=1)
        outputs.append(StaticBatchEngine(model, batch_size=4).generate(requests))

        model = ToyAutoregressiveModel(call_overhead=0, token_work=1)
        cache = PagedKVCacheManager(num_blocks=128, block_size=4)
        outputs.append(
            ContinuousBatchingEngine(model, cache, SchedulerConfig(4, 4)).run(requests)
        )

        token_sets = [
            [result.generated_token_ids for result in engine_results]
            for engine_results in outputs
        ]
        self.assertEqual(token_sets[0], token_sets[1])
        self.assertEqual(token_sets[0], token_sets[2])

    def test_continuous_batch_replaces_finished_requests(self):
        requests = [
            GenerationRequest("A", (1, 2), max_new_tokens=4),
            GenerationRequest("B", (3, 4), max_new_tokens=6),
            GenerationRequest("C", (5, 6), max_new_tokens=2),
        ]
        engine = ContinuousBatchingEngine(
            ToyAutoregressiveModel(call_overhead=0, token_work=0),
            PagedKVCacheManager(32, block_size=4),
            SchedulerConfig(max_num_sequences=2, max_batch_tokens=2),
        )
        results = engine.run(requests)
        history = engine.batch_history
        self.assertIn(["A", "B"], history)
        self.assertIn(["B", "C"], history)
        self.assertEqual([r.request_id for r in results], ["A", "B", "C"])

    def test_arrival_steps_are_honored(self):
        requests = [
            GenerationRequest("early", (1,), 2, arrival_step=0),
            GenerationRequest("late", (2,), 1, arrival_step=3),
        ]
        engine = ContinuousBatchingEngine(
            ToyAutoregressiveModel(call_overhead=0, token_work=0),
            PagedKVCacheManager(16, 2),
            SchedulerConfig(2, 2),
        )
        results = {r.request_id: r for r in engine.run(requests)}
        self.assertGreaterEqual(results["late"].admitted_step, 3)

    def test_zero_length_and_impossible_requests_terminate(self):
        requests = [
            GenerationRequest("zero", (1,), 0),
            GenerationRequest("too-large", tuple(range(1, 9)), 20),
        ]
        engine = ContinuousBatchingEngine(
            ToyAutoregressiveModel(call_overhead=0, token_work=0),
            PagedKVCacheManager(2, 4),
        )
        results = {r.request_id: r for r in engine.run(requests)}
        self.assertEqual(results["zero"].finish_reason, "length")
        self.assertEqual(results["too-large"].finish_reason, "capacity")


if __name__ == "__main__":
    unittest.main()

