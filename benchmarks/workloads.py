"""The fixed benchmark scenarios every phase is measured on.

A scenario is a list of requests, each a prompt and a number of tokens to
generate. Every request arrives at time 0 (offline serving), and output
lengths are fixed: generation ignores EOS, so every engine does exactly the
same work and only the time differs.

``static_batch_size`` is how the baseline, which can only run a fixed batch
to completion, groups the requests: in arrival order, ``static_batch_size``
at a time. Engines with in-flight batching ignore it.

Prompt tokens are random ids drawn from a seeded generator, so a scenario is
the same on every run, rank and phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    prompt_lengths: tuple[int, ...]
    output_lengths: tuple[int, ...]
    static_batch_size: int
    # Tokens every prompt starts with (prefix-caching scenarios).
    shared_prefix_length: int = 0
    seed: int = 0

    @property
    def num_requests(self) -> int:
        return len(self.prompt_lengths)

    @property
    def max_total_length(self) -> int:
        return max(p + o for p, o in zip(self.prompt_lengths, self.output_lengths))

    def prompts(self, vocab_size: int) -> list[torch.Tensor]:
        """One int64 CPU tensor of token ids per request."""
        gen = torch.Generator().manual_seed(self.seed + 1)
        prefix = torch.randint(0, vocab_size, (self.shared_prefix_length,), generator=gen)
        prompts = []
        for length in self.prompt_lengths:
            suffix = torch.randint(0, vocab_size, (length - self.shared_prefix_length,), generator=gen)
            prompts.append(torch.cat([prefix, suffix]))
        return prompts


def _uniform(gen: torch.Generator, n: int, low: int, high: int) -> tuple[int, ...]:
    return tuple(torch.randint(low, high + 1, (n,), generator=gen).tolist())


def _fixed(name, description, batch, prompt, output) -> Scenario:
    return Scenario(name, description, (prompt,) * batch, (output,) * batch, static_batch_size=batch)


def _variable() -> Scenario:
    gen = torch.Generator().manual_seed(1234)
    n = 64
    return Scenario(
        "variable",
        "64 requests, prompts U[64, 1024], outputs U[32, 256]; baseline batches 16 at a time",
        _uniform(gen, n, 64, 1024),
        _uniform(gen, n, 32, 256),
        static_batch_size=16,
    )


def _shared_prefix() -> Scenario:
    gen = torch.Generator().manual_seed(4321)
    n, prefix = 64, 512
    return Scenario(
        "shared_prefix",
        "64 requests sharing a 512-token prefix, plus U[64, 256] own tokens; outputs U[32, 128]",
        tuple(prefix + s for s in _uniform(gen, n, 64, 256)),
        _uniform(gen, n, 32, 128),
        static_batch_size=16,
        shared_prefix_length=prefix,
    )


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        *(_fixed(f"prefill_p{p}", f"1 request, {p}-token prompt, 1 output token", 1, p, 1)
          for p in (128, 512, 1024, 2048)),
        _fixed("prefill_b8_p1024", "8 requests, 1024-token prompts, 1 output token", 8, 1024, 1),
        *(_fixed(f"decode_b{b}", f"{b} request(s), 512-token prompts, 128 output tokens", b, 512, 128)
          for b in (1, 8, 32)),
        _variable(),
        _shared_prefix(),
    ]
}
