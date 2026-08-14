import unittest

from mini_inference.kv_cache import OutOfBlocksError, PagedKVCacheManager


class KVCacheTests(unittest.TestCase):
    def test_allocate_append_free_and_fragmentation(self):
        cache = PagedKVCacheManager(num_blocks=8, block_size=4)
        table = cache.allocate_sequence("A", [1, 2, 3, 4, 5])
        self.assertEqual(len(table), 2)
        self.assertAlmostEqual(cache.snapshot()["internal_fragmentation"], 3 / 8)
        cache.append_token("A", 6)
        cache.free_sequence("A")
        self.assertEqual(cache.free_blocks, 8)
        cache.assert_invariants()

    def test_prefix_reuse_requires_same_cumulative_prefix(self):
        cache = PagedKVCacheManager(12, block_size=2, enable_prefix_cache=True)
        cache.allocate_sequence("A", [1, 2, 3, 4])
        first = cache.block_table("A")
        cache.free_sequence("A")

        cache.allocate_sequence("B", [1, 2, 3, 4, 9])
        second = cache.block_table("B")
        self.assertEqual(first, second[:2])
        self.assertEqual(cache.reused_prefix_tokens("B"), 4)
        self.assertEqual(cache.metrics.cache_hits, 2)
        cache.free_sequence("B")
        cache.assert_invariants()

    def test_equal_block_at_different_position_is_not_false_hit(self):
        cache = PagedKVCacheManager(12, block_size=2, enable_prefix_cache=True)
        cache.allocate_sequence("A", [1, 2, 7, 8])
        original_second = cache.block_table("A")[1]
        cache.free_sequence("A")
        cache.allocate_sequence("B", [9, 9, 7, 8])
        self.assertNotEqual(cache.block_table("B")[1], original_second)

    def test_cache_only_blocks_are_evicted_under_pressure(self):
        cache = PagedKVCacheManager(2, block_size=2, enable_prefix_cache=True)
        cache.allocate_sequence("A", [1, 2, 3, 4])
        cache.free_sequence("A")
        self.assertEqual(cache.free_blocks, 0)
        cache.allocate_sequence("B", [5, 6])
        self.assertEqual(cache.metrics.evictions, 1)
        cache.free_sequence("B")
        cache.assert_invariants()

    def test_allocation_is_rolled_back_on_failure(self):
        cache = PagedKVCacheManager(2, block_size=2)
        cache.allocate_sequence("A", [1, 2])
        with self.assertRaises(OutOfBlocksError):
            cache.allocate_sequence("B", [3, 4, 5])
        self.assertEqual(cache.used_blocks, 1)
        cache.assert_invariants()


if __name__ == "__main__":
    unittest.main()

