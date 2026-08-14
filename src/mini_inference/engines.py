from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Iterable, List, Optional, Sequence

from .kv_cache import OutOfBlocksError, PagedKVCacheManager
from .model import ToyAutoregressiveModel
from .types import (
    GenerationRequest,
    GenerationResult,
    SchedulerConfig,
    SequenceState,
    SequenceStatus,
)


def _result(state: SequenceState) -> GenerationResult:
    if state.admitted_step is None or state.finished_step is None or state.finish_reason is None:
        raise AssertionError("cannot build a result for an unfinished sequence")
    return GenerationResult(
        request_id=state.request.request_id,
        prompt_token_ids=state.request.prompt_token_ids,
        generated_token_ids=tuple(state.generated_token_ids),
        finish_reason=state.finish_reason,
        admitted_step=state.admitted_step,
        finished_step=state.finished_step,
    )


class NaiveEngine:
    """V0: finish each request before beginning the next one."""

    def __init__(self, model: ToyAutoregressiveModel) -> None:
        self.model = model

    def generate(self, requests: Sequence[GenerationRequest]) -> List[GenerationResult]:
        results = []
        step = 0
        for request in requests:
            generated = self.model.generate(
                request.prompt_token_ids, request.max_new_tokens, request.eos_token_id
            )
            elapsed = len(generated)
            step += elapsed
            reason = "eos" if request.eos_token_id is not None and generated and generated[-1] == request.eos_token_id else "length"
            results.append(
                GenerationResult(
                    request_id=request.request_id,
                    prompt_token_ids=request.prompt_token_ids,
                    generated_token_ids=generated,
                    finish_reason=reason,
                    admitted_step=step - elapsed,
                    finished_step=step,
                )
            )
        return results


class StaticBatchEngine:
    """V1: run a fixed batch until every request in it finishes."""

    def __init__(self, model: ToyAutoregressiveModel, batch_size: int = 8) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model = model
        self.batch_size = batch_size

    def generate(self, requests: Sequence[GenerationRequest]) -> List[GenerationResult]:
        results: Dict[str, GenerationResult] = {}
        global_step = 0
        for start in range(0, len(requests), self.batch_size):
            states = [SequenceState(r, status=SequenceStatus.RUNNING, admitted_step=global_step) for r in requests[start : start + self.batch_size]]
            for state in list(states):
                if state.request.max_new_tokens == 0:
                    state.status = SequenceStatus.FINISHED
                    state.finish_reason = "length"
                    state.finished_step = global_step
                    results[state.request.request_id] = _result(state)
            states = [state for state in states if not state.is_finished]
            self.model.prefill_batch([state.request.prompt_token_ids for state in states])
            while states:
                contexts = [state.all_token_ids for state in states]
                next_tokens = self.model.decode_batch(contexts)
                global_step += 1
                survivors = []
                for state, token_id in zip(states, next_tokens):
                    state.generated_token_ids.append(token_id)
                    reason = state.should_finish(token_id)
                    if reason:
                        state.status = SequenceStatus.FINISHED
                        state.finish_reason = reason
                        state.finished_step = global_step
                        results[state.request.request_id] = _result(state)
                    else:
                        survivors.append(state)
                states = survivors
        return [results[request.request_id] for request in requests]


class ContinuousBatchingEngine:
    """V2-V4: iteration-level scheduling backed by a paged KV allocator."""

    def __init__(
        self,
        model: ToyAutoregressiveModel,
        cache: PagedKVCacheManager,
        config: SchedulerConfig = SchedulerConfig(),
        validate_each_step: bool = False,
    ) -> None:
        self.model = model
        self.cache = cache
        self.config = config
        self.validate_each_step = validate_each_step
        self.step_id = 0
        self._future: List[GenerationRequest] = []
        self._waiting: Deque[SequenceState] = deque()
        self._running: List[SequenceState] = []
        self._finished: Dict[str, GenerationResult] = {}
        self.batch_history: List[List[str]] = []

    def submit(self, request: GenerationRequest) -> None:
        known = {r.request_id for r in self._future}
        known.update(s.request.request_id for s in self._waiting)
        known.update(s.request.request_id for s in self._running)
        known.update(self._finished)
        if request.request_id in known:
            raise ValueError("duplicate request_id %r" % request.request_id)
        self._future.append(request)
        self._future.sort(key=lambda item: item.arrival_step)

    @property
    def has_work(self) -> bool:
        return bool(self._future or self._waiting or self._running)

    @property
    def results(self) -> Dict[str, GenerationResult]:
        return dict(self._finished)

    def _release_arrivals(self) -> None:
        while self._future and self._future[0].arrival_step <= self.step_id:
            self._waiting.append(SequenceState(self._future.pop(0)))

    def _admit(self) -> None:
        admitted: List[SequenceState] = []
        while self._waiting and len(self._running) < self.config.max_num_sequences:
            state = self._waiting[0]
            if state.request.max_new_tokens == 0:
                self._waiting.popleft()
                state.status = SequenceStatus.FINISHED
                state.admitted_step = self.step_id
                state.finished_step = self.step_id
                state.finish_reason = "length"
                self._finished[state.request.request_id] = _result(state)
                continue
            required_blocks = (len(state.request.prompt_token_ids) + state.request.max_new_tokens + self.cache.block_size - 1) // self.cache.block_size
            if required_blocks > self.cache.num_blocks:
                self._waiting.popleft()
                state.status = SequenceStatus.REJECTED
                state.admitted_step = self.step_id
                state.finished_step = self.step_id
                state.finish_reason = "capacity"
                self._finished[state.request.request_id] = _result(state)
                continue
            try:
                self.cache.allocate_sequence(state.request.request_id, state.request.prompt_token_ids)
            except OutOfBlocksError:
                break
            self._waiting.popleft()
            state.status = SequenceStatus.RUNNING
            state.admitted_step = self.step_id
            self._running.append(state)
            admitted.append(state)
        if admitted:
            self.model.prefill_batch(
                [state.request.prompt_token_ids for state in admitted],
                [self.cache.reused_prefix_tokens(state.request.request_id) for state in admitted],
            )

    def step(self) -> List[GenerationResult]:
        self._release_arrivals()
        self._admit()
        if not self._running:
            self.batch_history.append([])
            self.step_id += 1
            return []

        token_budget = self.config.max_batch_tokens
        append_blocks = self.cache.append_block_capacity
        scheduled: List[SequenceState] = []
        for state in self._running:
            if token_budget <= 0:
                break
            needs_block = self.cache.append_requires_block(state.request.request_id)
            if not needs_block or append_blocks > 0:
                scheduled.append(state)
                token_budget -= 1
                if needs_block:
                    append_blocks -= 1

        if not scheduled:
            raise OutOfBlocksError("no running sequence can append a KV token; increase cache capacity")

        self.batch_history.append([state.request.request_id for state in scheduled])
        next_tokens = self.model.decode_batch([state.all_token_ids for state in scheduled])
        completed: List[GenerationResult] = []
        for state, token_id in zip(scheduled, next_tokens):
            self.cache.append_token(state.request.request_id, token_id)
            state.generated_token_ids.append(token_id)
            reason = state.should_finish(token_id)
            if reason:
                state.status = SequenceStatus.FINISHED
                state.finish_reason = reason
                state.finished_step = self.step_id + 1
                self.cache.free_sequence(state.request.request_id)
                result = _result(state)
                self._finished[state.request.request_id] = result
                completed.append(result)
        if completed:
            completed_ids = {item.request_id for item in completed}
            self._running = [state for state in self._running if state.request.request_id not in completed_ids]

        self.step_id += 1
        self._release_arrivals()
        self._admit()
        if self.validate_each_step:
            self.cache.assert_invariants()
        return completed

    def run(self, requests: Optional[Sequence[GenerationRequest]] = None) -> List[GenerationResult]:
        if requests is not None:
            for request in requests:
                self.submit(request)
        order = [request.request_id for request in requests] if requests is not None else None
        while self.has_work:
            self.step()
        if order is None:
            return list(self._finished.values())
        return [self._finished[request_id] for request_id in order]
