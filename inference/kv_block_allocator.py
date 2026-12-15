"""The KV cache's free-block stack (Megatron's ``KVBlockAllocator``).

The cache is a pool of ``pool_size`` blocks of ``block_size_tokens`` slots
each. The last block, ``dummy_block_idx``, is never handed out: the padding
tokens of a step write their K/V there, so padding never lands in a block a
request owns. ``pool_size - 1`` blocks are usable.

Free ids live in ``block_bag[:pool_avail]``, used as a stack: allocation
takes ids from the top, release pushes them back. All of it is on the CPU;
the GPU only ever sees block ids through the context's block table.

``paused_limit`` is how many blocks paused requests may keep across steps
(the context's ``evict_overflow_paused_requests`` enforces it). It must
leave at least one usable block outside it, so that a step whose requests
are all paused can always free a block and make progress.

Prefix caching (phase 8) adds reference counts and block hashes here.
"""

from __future__ import annotations

import torch


class KVBlockAllocator:
    def __init__(self, context, pool_size: int, paused_limit: int = 0):
        if pool_size < 2:
            raise ValueError(f"pool_size must be >= 2 (one usable block and the dummy), got {pool_size}")
        if not 0 <= paused_limit <= pool_size - 2:
            raise ValueError(
                f"paused_limit must be in [0, pool_size - 2] = [0, {pool_size - 2}], got {paused_limit}"
            )
        self.context = context
        self.pool_size = pool_size
        self.paused_limit = paused_limit
        self.dummy_block_idx = pool_size - 1
        self.block_bag = torch.arange(pool_size, dtype=torch.int32)
        self.pool_avail = pool_size - 1

    @property
    def total_count(self) -> int:
        """Usable blocks: the pool without the dummy."""
        return self.pool_size - 1

    def get_total_used(self) -> int:
        return self.total_count - self.pool_avail

    def get_active_used(self) -> int:
        ctx = self.context
        return int(ctx.request_kv_block_counts[ctx.paused_request_count : ctx.total_request_count].sum())

    def get_paused_used(self) -> int:
        ctx = self.context
        return int(ctx.request_kv_block_counts[: ctx.paused_request_count].sum())

    def get_allocatable_count(self) -> int:
        """Blocks an allocation could get now. Prefix caching adds evictable cached blocks."""
        return self.pool_avail

    def is_memory_available(self, num_blocks: int) -> bool:
        return self.get_allocatable_count() >= num_blocks

    def allocate_memory_blocks(self, num_blocks: int) -> torch.Tensor | None:
        """Pop ``num_blocks`` ids (int32), or None if there are not enough."""
        if num_blocks > self.pool_avail:
            return None
        self.pool_avail -= num_blocks
        return self.block_bag[self.pool_avail : self.pool_avail + num_blocks].clone()

    def release_memory_blocks(self, blocks: torch.Tensor) -> None:
        """Push ids back. The caller must own them: nothing here checks for a double free."""
        num_blocks = blocks.numel()
        if num_blocks == 0:
            return
        self.block_bag[self.pool_avail : self.pool_avail + num_blocks] = blocks
        self.pool_avail += num_blocks

    def reset(self) -> None:
        self.block_bag = torch.arange(self.pool_size, dtype=torch.int32)
        self.pool_avail = self.pool_size - 1
