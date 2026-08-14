from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple


@dataclass
class ModelStats:
    prefill_calls: int = 0
    prefill_tokens: int = 0
    batch_calls: int = 0
    tokens_processed: int = 0
    synthetic_work_units: int = 0


class ToyAutoregressiveModel:
    """A deterministic stand-in for an autoregressive transformer.

    It deliberately charges a fixed amount of Python work per model invocation.
    Batching amortizes that launch-like overhead, so scheduler benchmarks expose
    the same qualitative effect as GPU kernel-launch amortization without needing
    model weights or a GPU.
    """

    def __init__(
        self,
        vocab_size: int = 32_000,
        call_overhead: int = 1_000,
        token_work: int = 20,
    ) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        self.vocab_size = vocab_size
        self.call_overhead = max(0, call_overhead)
        self.token_work = max(0, token_work)
        self.stats = ModelStats()

    def reset_stats(self) -> None:
        self.stats = ModelStats()

    @staticmethod
    def _mix(value: int, rounds: int) -> int:
        for _ in range(rounds):
            value = ((value ^ (value >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        return value

    def decode_batch(self, token_batches: Sequence[Sequence[int]]) -> List[int]:
        """Produce one next token for each sequence in a single model call."""
        if not token_batches:
            return []
        self.stats.batch_calls += 1
        # Do launch-like work once, but never let batch composition affect output.
        self._mix(len(token_batches) + 17, self.call_overhead)
        output: List[int] = []
        for token_ids in token_batches:
            if not token_ids:
                raise ValueError("each sequence needs at least one context token")
            value = 0x9E3779B9 ^ len(token_ids)
            for position, token_id in enumerate(token_ids):
                value = (value + (position + 1) * (token_id + 1)) & 0xFFFFFFFF
            value = self._mix(value, self.token_work)
            output.append(1 + (value % (self.vocab_size - 1)))
        self.stats.tokens_processed += len(token_batches)
        self.stats.synthetic_work_units += self.call_overhead + self.token_work * len(token_batches)
        return output

    def prefill_batch(
        self,
        token_batches: Sequence[Sequence[int]],
        cached_prefix_lengths: Sequence[int] = (),
    ) -> None:
        """Account for prompt tokens whose KV state must be computed."""
        if not token_batches:
            return
        if not cached_prefix_lengths:
            cached_prefix_lengths = [0] * len(token_batches)
        if len(token_batches) != len(cached_prefix_lengths):
            raise ValueError("one cached-prefix length is required per prompt")
        self.stats.prefill_calls += 1
        self._mix(len(token_batches) + 29, self.call_overhead)
        uncached = 0
        for tokens, cached in zip(token_batches, cached_prefix_lengths):
            if cached < 0 or cached > len(tokens):
                raise ValueError("invalid cached-prefix length")
            uncached += len(tokens) - cached
            self._mix(sum(tokens[cached:]) + len(tokens), self.token_work * (len(tokens) - cached))
        self.stats.prefill_tokens += uncached
        self.stats.synthetic_work_units += self.call_overhead + self.token_work * uncached

    def generate(
        self,
        prompt_token_ids: Sequence[int],
        max_new_tokens: int,
        eos_token_id: "Optional[int]" = None,
    ) -> Tuple[int, ...]:
        self.prefill_batch([prompt_token_ids])
        context = list(prompt_token_ids)
        generated: List[int] = []
        for _ in range(max_new_tokens):
            token_id = self.decode_batch([context])[0]
            generated.append(token_id)
            context.append(token_id)
            if eos_token_id is not None and token_id == eos_token_id:
                break
        return tuple(generated)


def make_requests(
    count: int,
    prompt_length: int = 8,
    output_length: int = 16,
    staggered: bool = False,
) -> List["GenerationRequest"]:
    from .types import GenerationRequest

    requests = []
    for request_index in range(count):
        tokens = tuple(((request_index * 31 + i * 7) % 997) + 1 for i in range(prompt_length))
        requests.append(
            GenerationRequest(
                request_id="request-%04d" % request_index,
                prompt_token_ids=tokens,
                max_new_tokens=output_length + (request_index % 3 if staggered else 0),
                arrival_step=request_index // 2 if staggered else 0,
            )
        )
    return requests
