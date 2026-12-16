"""Attention of a dynamic-batching step against the paged KV cache.

By the time this runs, the layer has written the step's keys and values
into the cache (``DynamicInferenceContext.append_key_value_cache``), so
every request's keys, earlier steps' and this one's, are in its blocks.
Each request attends over its first ``kv_len`` cached keys with its
``q_len`` queries, the last ``q_len`` of them: query ``i`` sees keys
``0 … kv_len − q_len + i``, a causal mask aligned to the bottom right.

Two backends, chosen by ``ctx.attention_backend``:

* ``flash``: flash-attention's paged kernels, as Megatron's FA2 path.
  ``flash_attn_with_kvcache`` for decode-only steps (one query per
  request), ``flash_attn_varlen_func``'s kernel with a block table for
  steps with prefill. bf16 or fp16; blocks a multiple of 256 tokens (phase 0).
* ``torch``: the reference. For each request it gathers the keys through
  the block table and runs ordinary masked attention, softmax in fp32 as in
  the model's ``math`` path. Any dtype and block size; one launch group per
  request, so it is for checks, not speed.

Both take queries ``(padded_tokens, heads, d_head)`` and return the same
shape, with zeros for the padding tokens.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from inference.dynamic_context import DynamicInferenceContext


def attention(ctx: DynamicInferenceContext, layer_number: int, query: torch.Tensor, scale: float) -> torch.Tensor:
    if ctx.attention_backend == "flash":
        out = _flash_attention(ctx, layer_number, query, scale)
    else:
        out = _torch_attention(ctx, layer_number, query, scale)
    # The kernels leave rows past the real tokens unwritten (or divide by zero
    # keys): zero them, so padding carries no NaN into the rest of the step.
    out[ctx.active_token_count :] = 0
    return out


def _flash_attention(ctx, layer_number, query, scale):
    from flash_attn import flash_attn_with_kvcache
    from flash_attn.flash_attn_interface import flash_attn_gpu

    k_cache, v_cache = ctx.key_value_cache(layer_number)
    g, padded_requests = ctx.gpu_view, ctx.padded_active_request_count
    block_table = g.mha_block_table[:padded_requests]
    if ctx.is_decode_only():
        # One query per (padded) request: padded_tokens == padded_requests.
        out = flash_attn_with_kvcache(
            query.unsqueeze(1),
            k_cache,
            v_cache,
            cache_seqlens=g.mha_kv_seq_lengths[:padded_requests],
            block_table=block_table,
            softmax_scale=scale,
            causal=True,
        )
        return out.squeeze(1)
    # flash_attn_varlen_func's forward, minus its autograd and torch.library
    # custom-op wrappers: 9 µs of host time per layer instead of 38. The
    # positional signature is flash-attn 2.7.4's (phase 0 pins it).
    out, _, _, _ = flash_attn_gpu.varlen_fwd(
        query,
        k_cache,
        v_cache,
        None,  # out
        g.mha_cu_query_seq_lengths[: padded_requests + 1],
        g.mha_cu_kv_seq_lengths[: padded_requests + 1],
        None,  # seqused_k
        None,  # leftpad_k
        block_table,
        None,  # alibi_slopes
        ctx.max_seqlen_q,
        ctx.max_seqlen_k,
        0.0,  # dropout_p
        scale,
        False,  # zero_tensors
        True,  # causal
        -1,  # window_size_left
        -1,  # window_size_right
        0.0,  # softcap
        False,  # return_softmax
        None,  # generator
    )
    return out


def causal_mask(q_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
    """``(q_len, kv_len)``, True where query ``i`` may see key ``j``: ``j <= kv_len - q_len + i``."""
    q = torch.arange(q_len, device=device)[:, None]
    k = torch.arange(kv_len, device=device)[None, :]
    return k <= q + (kv_len - q_len)


def _torch_attention(ctx, layer_number, query, scale):
    k_cache, v_cache = ctx.key_value_cache(layer_number)
    block_size = ctx.block_size_tokens
    # The step's metadata from the host copy, so the loop needs no sync. The
    # GPU view is a byte copy of it.
    cu_q = ctx.cpu_view.mha_cu_query_seq_lengths.tolist()
    kv_lens = ctx.cpu_view.mha_kv_seq_lengths.tolist()
    table = ctx.gpu_view.mha_block_table
    out = torch.empty_like(query)
    for i in range(ctx.active_request_count):
        q_start, q_end, kv_len = cu_q[i], cu_q[i + 1], kv_lens[i]
        num_blocks = -(-kv_len // block_size)
        blocks = table[i, :num_blocks].long()
        k = k_cache[blocks].flatten(0, 1)[:kv_len]  # (kv_len, heads, d_head)
        v = v_cache[blocks].flatten(0, 1)[:kv_len]
        q = query[q_start:q_end]
        scores = torch.einsum("qhd,khd->hqk", q, k) * scale
        scores = scores.masked_fill(~causal_mask(q_end - q_start, kv_len, query.device), float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        out[q_start:q_end] = torch.einsum("hqk,khd->qhd", probs.to(v.dtype), v)
    return out
