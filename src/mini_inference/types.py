from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple


class SequenceStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    REJECTED = "rejected"


@dataclass(frozen=True)
class GenerationRequest:
    """Tokenized generation request used by every engine version."""

    request_id: str
    prompt_token_ids: Tuple[int, ...]
    max_new_tokens: int = 16
    eos_token_id: Optional[int] = None
    arrival_step: int = 0

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if not self.prompt_token_ids:
            raise ValueError("prompt_token_ids must not be empty")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if self.arrival_step < 0:
            raise ValueError("arrival_step must be non-negative")


@dataclass
class SequenceState:
    request: GenerationRequest
    generated_token_ids: List[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    admitted_step: Optional[int] = None
    finished_step: Optional[int] = None
    finish_reason: Optional[str] = None

    @property
    def all_token_ids(self) -> Tuple[int, ...]:
        return self.request.prompt_token_ids + tuple(self.generated_token_ids)

    @property
    def is_finished(self) -> bool:
        return self.status in (SequenceStatus.FINISHED, SequenceStatus.REJECTED)

    def should_finish(self, token_id: int) -> Optional[str]:
        if self.request.eos_token_id is not None and token_id == self.request.eos_token_id:
            return "eos"
        if len(self.generated_token_ids) >= self.request.max_new_tokens:
            return "length"
        return None


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    prompt_token_ids: Tuple[int, ...]
    generated_token_ids: Tuple[int, ...]
    finish_reason: str
    admitted_step: int
    finished_step: int


@dataclass(frozen=True)
class SchedulerConfig:
    max_num_sequences: int = 4
    max_batch_tokens: int = 256

    def __post_init__(self) -> None:
        if self.max_num_sequences <= 0:
            raise ValueError("max_num_sequences must be positive")
        if self.max_batch_tokens <= 0:
            raise ValueError("max_batch_tokens must be positive")

