"""One generation request (Megatron's ``DynamicInferenceRequest``).

The context reads a request only when admitting it: the tokens to prefill
and how many more it may generate. Everything after that lives in the
context's slot tensors, keyed by ``request_id``. The engine owns the
request object and appends each sampled token to ``generated_tokens``.

An evicted request loses its KV blocks. It is admitted again later, from
the start: its prompt and everything it generated so far are prefilled
together, which recomputes exactly the cache it lost, and it generates
only what remains of its budget.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import torch


class Status(enum.Enum):
    WAITING = "waiting"
    ACTIVE = "active"
    FINISHED = "finished"


@dataclass
class DynamicInferenceRequest:
    request_id: int
    prompt_tokens: torch.Tensor  # 1-D int64, CPU
    num_tokens_to_generate: int
    generated_tokens: list[int] = field(default_factory=list)
    status: Status = Status.WAITING
    evict_count: int = 0

    def __post_init__(self):
        self.prompt_tokens = torch.as_tensor(self.prompt_tokens, dtype=torch.int64).flatten()
        if self.prompt_tokens.numel() == 0:
            raise ValueError(f"request {self.request_id} has an empty prompt")
        if self.num_tokens_to_generate < 1:
            raise ValueError(
                f"request {self.request_id}: num_tokens_to_generate must be >= 1, "
                f"got {self.num_tokens_to_generate}"
            )

    @property
    def prefill_tokens(self) -> torch.Tensor:
        """What admission prefills: the prompt, then anything generated before an eviction."""
        if not self.generated_tokens:
            return self.prompt_tokens
        generated = torch.tensor(self.generated_tokens, dtype=torch.int64)
        return torch.cat((self.prompt_tokens, generated))

    @property
    def remaining_tokens_to_generate(self) -> int:
        return self.num_tokens_to_generate - len(self.generated_tokens)

    @property
    def total_length(self) -> int:
        """Prompt plus the whole output budget: the most KV it can ever need."""
        return self.prompt_tokens.numel() + self.num_tokens_to_generate
