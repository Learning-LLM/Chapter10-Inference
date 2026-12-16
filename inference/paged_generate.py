"""Greedy generation through the paged KV cache: the smallest loop that drives the context.

Requests are admitted first in, first out while they fit, each step runs
the model once over the flat token row, every active request takes the
argmax of its last-token logits, and evicted requests go back to the
front of the queue. Phase 4's engine replaces this with sampling,
termination and a request API; until then the checks and the
``paged_static`` benchmark run through here.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Callable

import torch

from inference.dynamic_context import DynamicInferenceContext
from inference.request import DynamicInferenceRequest, Status
from model.nvtx import nvtx_range
from model.transformer import Transformer


@dataclass
class PagedGenerationResult:
    tokens: list[list[int]]
    # Per request, the logits each generated token was chosen from, (output_len, vocab) fp32.
    logits: list[torch.Tensor] | None
    steps: int = 0
    decode_only_steps: int = 0
    # Requests still paused when an update returned, summed over steps.
    kept_paused: int = 0
    evictions: int = 0
    step_token_counts: list[int] = field(default_factory=list)


@torch.no_grad()
def paged_generate(
    model: Transformer,
    ctx: DynamicInferenceContext,
    prompts: list[torch.Tensor],
    num_tokens_to_generate: list[int],
    *,
    vocab_size: int | None = None,
    forced_tokens: list[list[int]] | None = None,
    collect_logits: bool = False,
    on_tokens: Callable[[list[int]], None] | None = None,
) -> PagedGenerationResult:
    """Generate greedily for every prompt; returns the tokens in prompt order.

    ``vocab_size`` is the tokenizer's: logits above it are padding and never
    chosen. ``forced_tokens`` replaces each request's choices with given
    tokens (teacher forcing), so two runs can be compared logit for logit
    even where their argmaxes would differ. ``on_tokens(request_indices)``
    is called right after each step's tokens are chosen, before they are
    read back to the host (the benchmark records a CUDA event there).
    """
    if model.training:
        model.eval()
    requests = [
        DynamicInferenceRequest(i, prompt.cpu(), n) for i, (prompt, n) in enumerate(zip(prompts, num_tokens_to_generate))
    ]
    logits_rows: list[list[torch.Tensor]] = [[] for _ in requests]
    waiting = collections.deque(range(len(requests)))
    result = PagedGenerationResult(tokens=[], logits=None)
    ctx.reset()

    while waiting or ctx.total_request_count:
        while waiting and all(ctx.check_availability(requests[waiting[0]])):
            req = requests[waiting.popleft()]
            ctx.add_request(req)
            req.status = Status.ACTIVE
        if ctx.active_request_count == 0:
            raise RuntimeError(f"request {waiting[0]} does not fit an empty context")

        decode_only = ctx.is_decode_only()
        ctx.initialize_attention_state()
        input_ids, _ = ctx.current_input_and_position_ids()
        with nvtx_range(f"step {result.steps} tokens={ctx.active_token_count} padded={ctx.padded_active_token_count}"):
            out = model(input_ids, inference_context=ctx)
            logits = out[0] if ctx.materialize_only_last_token_logits else ctx.last_token_logits(out)
            logits = logits[:, :vocab_size]
            ids = ctx.active_request_ids().tolist()
            if forced_tokens is not None:
                chosen = torch.tensor(
                    [forced_tokens[i][len(requests[i].generated_tokens)] for i in ids], device=logits.device
                )
            else:
                chosen = logits.argmax(dim=-1)
            if on_tokens is not None:
                on_tokens(ids)
            if collect_logits:
                for row, i in enumerate(ids):
                    logits_rows[i].append(logits[row].float())
        result.steps += 1
        result.decode_only_steps += decode_only
        result.step_token_counts.append(ctx.active_token_count)

        mask, tokens = [], chosen.tolist()
        for i, tok in zip(ids, tokens):
            req = requests[i]
            req.generated_tokens.append(tok)
            done = req.remaining_tokens_to_generate == 0
            if done:
                req.status = Status.FINISHED
            mask.append(0 if done else 1)
        update = ctx.update_requests(torch.tensor(mask), torch.tensor(tokens))
        evicted = update["evict_request_ids"]
        if update["newly_paused_request_ids"] is not None:
            result.kept_paused += update["newly_paused_request_ids"].numel()
        if evicted is not None:
            evicted = evicted.tolist()
            result.evictions += len(evicted)
            for i in evicted:
                requests[i].status = Status.WAITING
            waiting.extendleft(reversed(evicted))

    result.tokens = [req.generated_tokens for req in requests]
    if collect_logits:
        result.logits = [torch.stack(rows) for rows in logits_rows]
    return result
