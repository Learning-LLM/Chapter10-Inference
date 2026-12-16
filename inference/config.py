"""Sizing knobs of the dynamic inference context (Megatron's ``InferenceConfig``).

Only the fields the context uses so far. The engine's knobs (sampling,
CUDA graphs, chunked prefill, prefix caching) join in later phases.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InferenceConfig:
    # Tokens per KV block. Flash-attention's paged kernels need a multiple of
    # 256 (phase 0); the PyTorch reference takes any size, which lets tests
    # use tiny blocks that fill quickly.
    block_size_tokens: int = 256
    # KV cache memory per rank. The block count is this over the size of one
    # block (both K and V, every layer on this pipeline stage).
    buffer_size_gb: float = 20.0
    # Overrides buffer_size_gb: the block count, including the dummy block.
    num_blocks: int | None = None
    # How many of the pool's blocks paused requests may keep across steps.
    # None is 0: a paused request is resumed or evicted in the same update.
    paused_buffer_size_gb: float | None = None
    # Overrides paused_buffer_size_gb, in blocks.
    paused_num_blocks: int | None = None
    # Requests in the context at once (paused and active). None: one per
    # usable block, rounded down to a multiple of 4 and of TP.
    max_requests: int | None = None
    # Tokens in one step. None: 16384.
    max_tokens: int | None = None
    # Prompt plus output, per request. None: the model's max_seq_len.
    max_sequence_length: int | None = None
    # "flash" (flash-attention's paged kernels: bf16 or fp16, blocks a
    # multiple of 256), "torch" (the reference: any dtype, any block size),
    # or "auto": flash where it can run.
    attention_backend: str = "auto"
    # Run the final norm and the LM head on each request's last token only.
    materialize_only_last_token_logits: bool = True
