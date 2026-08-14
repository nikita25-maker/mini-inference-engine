from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from math import ceil
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


class OutOfBlocksError(RuntimeError):
    pass


@dataclass
class CacheMetrics:
    allocations: int = 0
    frees: int = 0
    allocation_failures: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    blocks_reused: int = 0
    evictions: int = 0
    high_watermark_blocks: int = 0


@dataclass
class PhysicalBlock:
    block_id: int
    tokens: Tuple[int, ...] = ()
    sequence_refs: int = 0
    cached: bool = False

    @property
    def ref_count(self) -> int:
        return self.sequence_refs + int(self.cached)


class PagedKVCacheManager:
    """Block allocator modeling a paged GPU KV cache.

    Full prompt blocks may be cached by token content. The cache owns one
    reference; active sequences add their own. LRU cache-only blocks are evicted
    under pressure, while blocks referenced by active sequences are never evicted.
    """

    def __init__(self, num_blocks: int, block_size: int = 16, enable_prefix_cache: bool = False) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache
        self._blocks = [PhysicalBlock(i) for i in range(num_blocks)]
        self._free = set(range(num_blocks))
        self._tables: Dict[str, List[int]] = {}
        self._sequence_lengths: Dict[str, int] = {}
        self._reused_prefix_lengths: Dict[str, int] = {}
        self._prefix_lru: "OrderedDict[Tuple[int, ...], int]" = OrderedDict()
        self.metrics = CacheMetrics()

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def _record_watermark(self) -> None:
        self.metrics.high_watermark_blocks = max(self.metrics.high_watermark_blocks, self.used_blocks)

    def _evict_one(self) -> bool:
        for tokens, block_id in list(self._prefix_lru.items()):
            block = self._blocks[block_id]
            if block.sequence_refs == 0:
                del self._prefix_lru[tokens]
                block.cached = False
                block.tokens = ()
                self._free.add(block_id)
                self.metrics.evictions += 1
                return True
        return False

    def _take_free_block(self) -> int:
        if not self._free and self.enable_prefix_cache:
            self._evict_one()
        if not self._free:
            self.metrics.allocation_failures += 1
            raise OutOfBlocksError("KV cache is out of physical blocks")
        block_id = min(self._free)
        self._free.remove(block_id)
        self.metrics.allocations += 1
        self._record_watermark()
        return block_id

    def _cache_or_allocate_full_block(self, cache_key: Tuple[int, ...], tokens: Tuple[int, ...]) -> Tuple[int, bool]:
        if self.enable_prefix_cache and cache_key in self._prefix_lru:
            block_id = self._prefix_lru.pop(cache_key)
            self._prefix_lru[cache_key] = block_id
            self._blocks[block_id].sequence_refs += 1
            self.metrics.cache_hits += 1
            self.metrics.blocks_reused += 1
            return block_id, True
        block_id = self._take_free_block()
        block = self._blocks[block_id]
        block.tokens = tokens
        block.sequence_refs = 1
        if self.enable_prefix_cache:
            block.cached = True
            self._prefix_lru[cache_key] = block_id
            self.metrics.cache_misses += 1
        return block_id, False

    def allocate_sequence(self, sequence_id: str, token_ids: Sequence[int]) -> List[int]:
        if sequence_id in self._tables:
            raise ValueError("sequence %r already has a block table" % sequence_id)
        if not token_ids:
            raise ValueError("cannot allocate an empty sequence")
        needed = ceil(len(token_ids) / self.block_size)
        if needed > self.num_blocks:
            self.metrics.allocation_failures += 1
            raise OutOfBlocksError("sequence cannot fit in the KV cache")

        allocated: List[int] = []
        reused_prefix = 0
        prefix_is_contiguous = True
        try:
            for start in range(0, len(token_ids), self.block_size):
                chunk = tuple(token_ids[start : start + self.block_size])
                if len(chunk) == self.block_size:
                    cache_key = tuple(token_ids[: start + self.block_size])
                    block_id, was_reused = self._cache_or_allocate_full_block(cache_key, chunk)
                    if prefix_is_contiguous and was_reused:
                        reused_prefix += self.block_size
                    else:
                        prefix_is_contiguous = False
                else:
                    block_id = self._take_free_block()
                    block = self._blocks[block_id]
                    block.tokens = chunk
                    block.sequence_refs = 1
                allocated.append(block_id)
        except OutOfBlocksError:
            self._release_block_ids(allocated)
            raise
        self._tables[sequence_id] = allocated
        self._sequence_lengths[sequence_id] = len(token_ids)
        self._reused_prefix_lengths[sequence_id] = reused_prefix
        return list(allocated)

    def can_append(self, sequence_id: str) -> bool:
        length = self._sequence_lengths[sequence_id]
        return length % self.block_size != 0 or bool(self._free) or self._has_evictable_block()

    def append_requires_block(self, sequence_id: str) -> bool:
        return self._sequence_lengths[sequence_id] % self.block_size == 0

    @property
    def append_block_capacity(self) -> int:
        evictable = sum(
            1 for block_id in self._prefix_lru.values() if self._blocks[block_id].sequence_refs == 0
        )
        return len(self._free) + evictable

    def reused_prefix_tokens(self, sequence_id: str) -> int:
        return self._reused_prefix_lengths[sequence_id]

    def _has_evictable_block(self) -> bool:
        return any(self._blocks[block_id].sequence_refs == 0 for block_id in self._prefix_lru.values())

    def append_token(self, sequence_id: str, token_id: int) -> int:
        table = self._tables[sequence_id]
        length = self._sequence_lengths[sequence_id]
        offset = length % self.block_size
        if offset == 0:
            block_id = self._take_free_block()
            block = self._blocks[block_id]
            block.tokens = (token_id,)
            block.sequence_refs = 1
            table.append(block_id)
        else:
            block_id = table[-1]
            block = self._blocks[block_id]
            # Cached/shared full blocks are immutable; partial blocks are private.
            block.tokens = block.tokens + (token_id,)
        self._sequence_lengths[sequence_id] = length + 1
        return block_id

    def _release_block_ids(self, block_ids: Iterable[int]) -> None:
        for block_id in block_ids:
            block = self._blocks[block_id]
            block.sequence_refs -= 1
            if block.sequence_refs < 0:
                raise AssertionError("negative KV block reference count")
            if block.ref_count == 0:
                block.tokens = ()
                self._free.add(block_id)
                self.metrics.frees += 1

    def free_sequence(self, sequence_id: str) -> None:
        block_ids = self._tables.pop(sequence_id)
        self._sequence_lengths.pop(sequence_id)
        self._reused_prefix_lengths.pop(sequence_id)
        self._release_block_ids(block_ids)

    def evict_cached_blocks(self, count: Optional[int] = None) -> int:
        evicted = 0
        while count is None or evicted < count:
            if not self._evict_one():
                break
            evicted += 1
        return evicted

    def block_table(self, sequence_id: str) -> Tuple[int, ...]:
        return tuple(self._tables[sequence_id])

    def snapshot(self) -> Dict[str, object]:
        allocated_slots = sum(self._sequence_lengths.values())
        active_capacity = sum(len(table) * self.block_size for table in self._tables.values())
        internal_fragmentation = 0.0
        if active_capacity:
            internal_fragmentation = (active_capacity - allocated_slots) / active_capacity
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "used_blocks": self.used_blocks,
            "free_blocks": self.free_blocks,
            "active_sequences": len(self._tables),
            "cached_blocks": len(self._prefix_lru),
            "internal_fragmentation": internal_fragmentation,
            "memory_pressure": self.used_blocks / self.num_blocks,
            "metrics": asdict(self.metrics),
        }

    def assert_invariants(self) -> None:
        referenced = set()
        computed_refs = [0] * self.num_blocks
        for table in self._tables.values():
            for block_id in table:
                referenced.add(block_id)
                computed_refs[block_id] += 1
        for block in self._blocks:
            if computed_refs[block.block_id] != block.sequence_refs:
                raise AssertionError("sequence refcount mismatch for block %d" % block.block_id)
            if block.block_id in self._free and block.ref_count != 0:
                raise AssertionError("referenced block marked free")
            if block.block_id not in self._free and block.ref_count == 0:
                raise AssertionError("orphaned allocated block")
