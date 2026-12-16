"""The state of dynamic (in-flight) batching (Megatron's ``DynamicInferenceContext``).

One context holds every request being generated, the paged KV cache they
write into, and the layout of the next step's flat token row. The engine
drives it, one step at a time::

    while work:
        while waiting and all(ctx.check_availability(req)):
            ctx.add_request(req)                  # prefill tokens appended to the row
        ctx.initialize_attention_state()          # pad, attention metadata, one H2D copy
        logits = model(*ctx.current_input_and_position_ids(), inference_context=ctx)
        tokens = sample(ctx.last_token_logits(logits))
        ctx.update_requests(still_running, tokens) # finish, pause, resume, evict; next row

**Request slots.** Per-request tensors have ``max_requests`` rows, laid
out ``[paused | active | free]``: rows ``[0, paused_request_count)`` are
paused, ``[paused_request_count, total_request_count)`` active, the rest
free. Within the active range, requests that already decoded come first
and requests prefilled this step after them, so the token row is
``[decode tokens | prefill tokens]`` in slot order.

**The token row.** ``token_to_*`` tensors describe each of the step's
``active_token_count`` tokens: its input id, its position in its request,
its request's slot, and the KV block and offset its K/V is written to. The
row is padded to ``padded_active_token_count``; padding tokens write into
the dummy block.

**CPU and GPU.** All bookkeeping is on the CPU. What the forward reads
(token tensors, the active requests' lengths, the attention metadata) is
laid out in one pinned byte buffer, and ``gpu_view`` mirrors it field for
field, so a step crosses to the GPU in a single copy. Code on the GPU
reads ``ctx.gpu_view.*`` only.

**Pausing.** A decoding request whose last block is full needs a new block
before its next token. If none is free it is paused: it keeps its blocks,
sits out the step, and its sampled token waits in ``paused_tokens``.
Paused requests resume last in, first out as blocks free up. Paused
requests may keep at most ``paused_limit`` blocks across steps (0 by
default); beyond that the newest are evicted, their blocks released, and
the engine queues them to be prefilled again. New requests are admitted
only when nothing is paused.

**The cache.** Each attention layer writes its step's K/V with
``append_key_value_cache`` and attends through ``key_value_cache`` and the
block table (``inference/paged_attention.py``).

Not here yet: sampling metadata (phase 4), CUDA graphs (phase 6), chunked
prefill (phase 7), prefix caching (phase 8).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from inference.base_context import BaseInferenceContext
from inference.config import InferenceConfig
from inference.kv_block_allocator import KVBlockAllocator
from inference.request import DynamicInferenceRequest
from model import parallel_state as mpu
from model.config import TransformerConfig


class ContextOverflowError(Exception):
    """A request does not fit the context.

    ``is_transient`` errors clear as other requests finish; the others never do.
    """

    def __init__(self, request_id: int, message: str, *, is_transient: bool = True):
        super().__init__(f"request {request_id}: {message}")
        self.request_id = request_id
        self.is_transient = is_transient


class RequestOverflowError(ContextOverflowError):
    pass


class TokenOverflowError(ContextOverflowError):
    pass


class BlockOverflowError(ContextOverflowError):
    pass


class MaxSequenceLengthOverflowError(ContextOverflowError):
    def __init__(self, request_id: int, message: str):
        super().__init__(request_id, message, is_transient=False)


class _CoalescedBuffer:
    """Named fields laid out in one byte buffer, every field 8-byte aligned.

    ``layout(buf)`` returns views of the fields onto ``buf``; two buffers with
    the same layout copy field for field in one ``copy_``.
    """

    def __init__(self, fields: list[tuple[str, torch.dtype, tuple[int, ...]]]):
        self.fields = []
        offset = 0
        for name, dtype, shape in fields:
            nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            self.fields.append((name, dtype, shape, offset, nbytes))
            offset += -(-nbytes // 8) * 8
        self.nbytes = offset

    def allocate(self, device: torch.device, pin_memory: bool = False) -> torch.Tensor:
        return torch.zeros(self.nbytes, dtype=torch.uint8, device=device, pin_memory=pin_memory)

    def layout(self, buf: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(
            **{
                name: buf[offset : offset + nbytes].view(dtype).view(shape)
                for name, dtype, shape, offset, nbytes in self.fields
            }
        )


class DynamicInferenceContext(BaseInferenceContext):
    TOKEN_ROUNDER = 64
    REQUEST_ROUNDER = 4
    DEFAULT_MAX_TOKENS = 16384

    def __init__(
        self,
        model_config: TransformerConfig,
        inference_config: InferenceConfig | None = None,
        *,
        kv_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ):
        cfg = inference_config or InferenceConfig()
        if model_config.context_parallel_size > 1:
            raise ValueError("dynamic inference does not split the token row over context parallelism")
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_config = model_config
        self.tp_size = mpu.get_tensor_model_parallel_world_size()
        pp_size = mpu.get_pipeline_model_parallel_world_size()

        # The cache holds this rank's heads for this stage's layers.
        self.block_size_tokens = cfg.block_size_tokens
        self.num_layers = model_config.num_layers_per_stage
        self.num_heads_per_partition = model_config.num_heads // self.tp_size
        self.d_head = model_config.d_head
        self.kv_dtype = kv_dtype
        dtype_bytes = torch.empty((), dtype=kv_dtype).element_size()
        self.block_size_bytes = (
            dtype_bytes * 2 * self.num_layers * self.block_size_tokens
            * self.num_heads_per_partition * self.d_head
        )

        if cfg.num_blocks is not None:
            block_count = cfg.num_blocks
        else:
            block_count = max(2, int(cfg.buffer_size_gb * 1024**3) // self.block_size_bytes)
        if cfg.paused_num_blocks is not None:
            paused_block_count = cfg.paused_num_blocks
        elif cfg.paused_buffer_size_gb is not None:
            paused_block_count = int(cfg.paused_buffer_size_gb * 1024**3) // self.block_size_bytes
        else:
            paused_block_count = 0

        # Stages with fewer layers would fit more blocks. Every stage must
        # pause, resume and evict identically, so they all take the smallest.
        if pp_size > 1:
            counts = torch.tensor([block_count, paused_block_count], dtype=torch.int64, device=self.device)
            torch.distributed.all_reduce(
                counts, op=torch.distributed.ReduceOp.MIN, group=mpu.get_pipeline_model_parallel_group()
            )
            block_count, paused_block_count = (int(c) for c in counts.tolist())

        self.kv_block_allocator = KVBlockAllocator(self, block_count, paused_block_count)

        self.max_sequence_length = cfg.max_sequence_length or model_config.max_seq_len
        if self.max_sequence_length > model_config.max_seq_len:
            raise ValueError(
                f"max_sequence_length ({self.max_sequence_length}) exceeds the model's "
                f"max_seq_len ({model_config.max_seq_len}), the length of its RoPE table"
            )
        self.max_kv_block_count = math.ceil(self.max_sequence_length / self.block_size_tokens)

        if cfg.max_requests is None:
            max_requests = self.kv_block_allocator.total_count
            max_requests = max_requests // self.tp_size * self.tp_size
            max_requests = max_requests // self.REQUEST_ROUNDER * self.REQUEST_ROUNDER
        else:
            max_requests = cfg.max_requests
        if max_requests < 1 or max_requests % self.tp_size != 0:
            raise ValueError(
                f"max_requests ({max_requests}) must be positive and divisible by TP ({self.tp_size})"
            )
        self.max_requests = max_requests
        self.max_tokens = cfg.max_tokens or self.DEFAULT_MAX_TOKENS
        if self.max_tokens < self.max_requests:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) must be >= max_requests ({self.max_requests}): "
                f"every active request decodes one token per step"
            )
        if self.max_tokens % self.tp_size != 0:
            raise ValueError(f"max_tokens ({self.max_tokens}) must be divisible by TP ({self.tp_size})")
        self.max_padded_tokens = self.round_up_tokens(self.max_tokens)

        self.attention_backend = self._resolve_attention_backend(cfg.attention_backend)
        self.materialize_only_last_token_logits = cfg.materialize_only_last_token_logits

        self._allocate_memory_buffer()
        self._allocate_bookkeeping()
        self.reset()

    def _resolve_attention_backend(self, backend: str) -> str:
        why_not_flash = None
        if self.device.type != "cuda":
            why_not_flash = "it runs on CUDA only"
        elif self.kv_dtype not in (torch.bfloat16, torch.float16):
            why_not_flash = f"it takes bf16 or fp16, not {self.kv_dtype}"
        elif self.block_size_tokens % 256 != 0:
            why_not_flash = f"its paged kernels need blocks of a multiple of 256 tokens, not {self.block_size_tokens}"
        else:
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                why_not_flash = "flash_attn is not installed"
        if backend == "auto":
            return "torch" if why_not_flash else "flash"
        if backend == "flash" and why_not_flash:
            raise ValueError(f"attention_backend='flash' cannot run here: {why_not_flash}")
        if backend not in ("flash", "torch"):
            raise ValueError(f"attention_backend must be 'auto', 'flash' or 'torch', got {backend!r}")
        return backend

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def _allocate_memory_buffer(self) -> None:
        # memory_buffer[0 / 1, layer] is a (num_blocks, block_size, heads, d_head)
        # key / value cache, the layout flash-attention's paged kernels take.
        self.memory_buffer = torch.empty(
            (
                2,
                self.num_layers,
                self.kv_block_allocator.pool_size,
                self.block_size_tokens,
                self.num_heads_per_partition,
                self.d_head,
            ),
            dtype=self.kv_dtype,
            device=self.device,
        )
        # The same memory with each layer's blocks flattened to token slots,
        # slot = block * block_size + offset: the K/V write is one index_copy_.
        self._memory_buffer_slots = self.memory_buffer.flatten(2, 3)

    def _allocate_bookkeeping(self) -> None:
        R, B, N = self.max_requests, self.max_kv_block_count, self.max_padded_tokens
        i32 = dict(dtype=torch.int32)

        # Per-request state: CPU only, the source of truth.
        self.request_ids = torch.empty(R, dtype=torch.int64)
        self.request_query_lengths = torch.empty(R, **i32)
        self.request_kv_length_offsets = torch.empty(R, **i32)
        self.request_in_prefill_status_tensor = torch.empty(R, **i32)
        self.request_output_lengths = torch.empty(R, **i32)
        self.request_kv_block_counts = torch.empty(R, **i32)
        self.request_last_kv_block_id = torch.empty(R, **i32)
        self.request_last_kv_block_offset = torch.empty(R, **i32)
        self.request_to_kv_block_ids = torch.empty(R, B, **i32)

        # What the forward reads. int64 fields first, then int32.
        self._layout = _CoalescedBuffer(
            [
                ("token_to_input_ids", torch.int64, (N,)),
                ("token_to_pos_ids", torch.int64, (N,)),
                ("token_to_block_idx", torch.int64, (N,)),
                ("active_request_last_token_idxs", torch.int64, (R,)),
                # int64 like the block index: both index the cache together.
                ("token_to_local_position_within_kv_block", torch.int64, (N,)),
                # block * block_size + offset, built by initialize_attention_state.
                ("token_to_kv_slot", torch.int64, (N,)),
                ("token_to_request_idx", torch.int32, (N,)),
                ("token_to_position_in_request", torch.int32, (N,)),
                # Staged from the active slots: row i is active request i.
                ("request_query_lengths", torch.int32, (R,)),
                ("request_kv_length_offsets", torch.int32, (R,)),
                ("request_in_prefill_status", torch.int32, (R,)),
                ("real_token_count", torch.int32, (1,)),
                ("mha_query_lengths", torch.int32, (R,)),
                ("mha_cu_query_seq_lengths", torch.int32, (R + 1,)),
                ("mha_kv_seq_lengths", torch.int32, (R,)),
                ("mha_cu_kv_seq_lengths", torch.int32, (R + 1,)),
                ("mha_block_table", torch.int32, (R, B)),
            ]
        )
        on_gpu = self.device.type == "cuda"
        self._cpu_buf = self._layout.allocate(torch.device("cpu"), pin_memory=on_gpu)
        self._gpu_buf = self._layout.allocate(self.device)
        self.cpu_view = self._layout.layout(self._cpu_buf)
        self.gpu_view = self._layout.layout(self._gpu_buf)
        self._transfer_done = None

        # The token row is built in place in the pinned buffer.
        self.token_to_input_ids = self.cpu_view.token_to_input_ids
        self.token_to_pos_ids = self.cpu_view.token_to_pos_ids
        self.token_to_block_idx = self.cpu_view.token_to_block_idx
        self.token_to_local_position_within_kv_block = self.cpu_view.token_to_local_position_within_kv_block
        self.token_to_request_idx = self.cpu_view.token_to_request_idx
        self.token_to_position_in_request = self.cpu_view.token_to_position_in_request

    # ------------------------------------------------------------------
    # Counts and rounding
    # ------------------------------------------------------------------

    @classmethod
    def _round_up(cls, value: int, rounder: int, tp_size: int) -> int:
        rounder = math.ceil(rounder / tp_size) * tp_size
        return rounder * math.ceil(value / rounder)

    def round_up_tokens(self, value: int) -> int:
        """Up to a multiple of ``TOKEN_ROUNDER`` that TP divides (sequence parallelism splits the row)."""
        return self._round_up(value, self.TOKEN_ROUNDER, self.tp_size)

    def round_up_requests(self, value: int) -> int:
        return self._round_up(value, self.REQUEST_ROUNDER, self.tp_size)

    def is_dynamic_batching(self) -> bool:
        return True

    @property
    def active_request_count(self) -> int:
        return self.total_request_count - self.paused_request_count

    @property
    def num_decode_requests(self) -> int:
        return self.active_request_count - self.num_prefill_requests

    def is_decode_only(self) -> bool:
        return self.num_prefill_requests == 0

    def active_request_ids(self) -> torch.Tensor:
        """Ids of the active requests, in the order of the step's logits."""
        return self.request_ids[self.paused_request_count : self.total_request_count]

    def paused_request_ids(self) -> torch.Tensor:
        return self.request_ids[: self.paused_request_count]

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset_attention_state(self) -> None:
        self.padded_active_token_count = 0
        self.padded_active_request_count = 0
        self.max_seqlen_q = 0
        self.max_seqlen_k = 0

    def reset(self) -> None:
        """Drop every request and free every block."""
        self._wait_for_transfer()
        self.request_ids.fill_(-1)
        for t in (
            self.request_query_lengths,
            self.request_kv_length_offsets,
            self.request_in_prefill_status_tensor,
            self.request_output_lengths,
            self.request_kv_block_counts,
            self.request_last_kv_block_offset,
        ):
            t.fill_(0)
        self.request_last_kv_block_id.fill_(-1)
        self.request_to_kv_block_ids.fill_(-1)
        self._cpu_buf.zero_()

        self.total_request_count = 0
        self.paused_request_count = 0
        self.active_token_count = 0
        self.num_prefill_requests = 0
        self.paused_tokens = None
        self.reset_attention_state()
        self.kv_block_allocator.reset()

    # ------------------------------------------------------------------
    # Admission
    # ------------------------------------------------------------------

    def _blocks_for(self, token_count: int) -> int:
        return math.ceil(token_count / self.block_size_tokens)

    def check_availability(self, req: DynamicInferenceRequest) -> tuple[bool, bool, bool]:
        """Whether ``req`` fits now: (a request slot, its tokens in this step, KV blocks).

        A slot is free only when nothing is paused, so paused requests resume
        before new ones start.
        """
        prefill_length = req.prefill_tokens.numel()
        request_can_be_added = self.total_request_count < self.max_requests and self.paused_request_count == 0
        tokens_can_be_added = self.active_token_count + prefill_length <= self.max_tokens
        kv_available = self.kv_block_allocator.is_memory_available(self._blocks_for(prefill_length))
        return request_can_be_added, tokens_can_be_added, kv_available

    def add_request(self, req: DynamicInferenceRequest) -> None:
        """Admit ``req`` and append its whole prompt to the step's token row."""
        self._wait_for_transfer()
        tokens = req.prefill_tokens
        prefill_length = tokens.numel()
        rid = req.request_id

        if req.total_length > self.max_sequence_length:
            raise MaxSequenceLengthOverflowError(
                rid, f"prompt plus output ({req.total_length}) exceeds max_sequence_length ({self.max_sequence_length})"
            )
        if self._blocks_for(req.total_length) > self.kv_block_allocator.total_count:
            raise BlockOverflowError(
                rid,
                f"needs {self._blocks_for(req.total_length)} blocks at full length, "
                f"the pool has {self.kv_block_allocator.total_count}",
                is_transient=False,
            )
        if prefill_length > self.max_tokens:
            raise TokenOverflowError(
                rid, f"prefill of {prefill_length} tokens exceeds max_tokens ({self.max_tokens})", is_transient=False
            )
        if self.total_request_count >= self.max_requests:
            raise RequestOverflowError(rid, f"all {self.max_requests} request slots are taken")
        if self.active_token_count + prefill_length > self.max_tokens:
            raise TokenOverflowError(
                rid, f"{prefill_length} tokens do not fit the {self.max_tokens - self.active_token_count} left this step"
            )
        num_blocks = self._blocks_for(prefill_length)
        block_ids = self.kv_block_allocator.allocate_memory_blocks(num_blocks)
        if block_ids is None:
            raise BlockOverflowError(
                rid, f"needs {num_blocks} blocks, {self.kv_block_allocator.pool_avail} are free"
            )

        idx = self.total_request_count
        self.request_ids[idx] = rid
        self.request_query_lengths[idx] = prefill_length
        self.request_in_prefill_status_tensor[idx] = 1
        self.request_output_lengths[idx] = prefill_length + req.remaining_tokens_to_generate
        self.request_kv_length_offsets[idx] = 0
        self.request_kv_block_counts[idx] = num_blocks
        self.request_to_kv_block_ids[idx, :num_blocks] = block_ids
        self.request_last_kv_block_id[idx] = block_ids[-1]
        self.request_last_kv_block_offset[idx] = (prefill_length - 1) % self.block_size_tokens

        t0, t1 = self.active_token_count, self.active_token_count + prefill_length
        positions = torch.arange(prefill_length, dtype=torch.int64)
        self.token_to_input_ids[t0:t1] = tokens
        self.token_to_pos_ids[t0:t1] = positions
        self.token_to_position_in_request[t0:t1] = positions
        self.token_to_request_idx[t0:t1] = idx
        self.token_to_block_idx[t0:t1] = block_ids[positions // self.block_size_tokens]
        self.token_to_local_position_within_kv_block[t0:t1] = positions % self.block_size_tokens

        self.active_token_count = t1
        self.total_request_count += 1
        self.num_prefill_requests += 1

    # ------------------------------------------------------------------
    # The step's attention state
    # ------------------------------------------------------------------

    def initialize_attention_state(self) -> None:
        """Pad the token row, build the attention metadata, and copy it all to the GPU."""
        self._wait_for_transfer()
        n, T = self.active_request_count, self.active_token_count
        if n == 0:
            raise RuntimeError("initialize_attention_state with no active requests")
        if self.is_decode_only():
            padded_tokens = min(self.max_tokens, self.max_requests, self.round_up_tokens(T))
            padded_requests = padded_tokens
        else:
            padded_tokens = self.round_up_tokens(T)
            padded_requests = min(self.max_requests, self.round_up_requests(n))
        self.padded_active_token_count = padded_tokens
        self.padded_active_request_count = padded_requests

        # Padding tokens: id 0 at position 0, written into the dummy block.
        pad = slice(T, padded_tokens)
        self.token_to_input_ids[pad] = 0
        self.token_to_pos_ids[pad] = 0
        self.token_to_position_in_request[pad] = 0
        self.token_to_request_idx[pad] = -1
        self.token_to_block_idx[pad] = self.kv_block_allocator.dummy_block_idx
        self.token_to_local_position_within_kv_block[pad] = 0

        v = self.cpu_view
        torch.add(
            self.token_to_local_position_within_kv_block[:padded_tokens],
            self.token_to_block_idx[:padded_tokens],
            alpha=self.block_size_tokens,
            out=v.token_to_kv_slot[:padded_tokens],
        )

        active = slice(self.paused_request_count, self.total_request_count)
        pad_r = slice(n, padded_requests)
        query_lengths = self.request_query_lengths[active]
        kv_lengths = self.request_kv_length_offsets[active] + query_lengths

        v.request_query_lengths[:n] = query_lengths
        v.request_kv_length_offsets[:n] = self.request_kv_length_offsets[active]
        v.request_in_prefill_status[:n] = self.request_in_prefill_status_tensor[active]
        for t in (v.request_query_lengths, v.request_kv_length_offsets, v.request_in_prefill_status):
            t[pad_r] = 0
        v.real_token_count[0] = T

        # The last token of each request: decode rows come first, one token each.
        torch.cumsum(query_lengths, dim=0, dtype=torch.int64, out=v.active_request_last_token_idxs[:n])
        v.active_request_last_token_idxs[:n] -= 1
        v.active_request_last_token_idxs[pad_r] = 0

        # Padding requests have no queries and no keys.
        v.mha_query_lengths[:n] = query_lengths
        v.mha_query_lengths[pad_r] = 0
        v.mha_cu_query_seq_lengths[0] = 0
        torch.cumsum(query_lengths, dim=0, dtype=torch.int32, out=v.mha_cu_query_seq_lengths[1 : n + 1])
        v.mha_cu_query_seq_lengths[n + 1 : padded_requests + 1] = T
        v.mha_kv_seq_lengths[:n] = kv_lengths
        v.mha_kv_seq_lengths[pad_r] = 0
        v.mha_cu_kv_seq_lengths[0] = 0
        torch.cumsum(kv_lengths, dim=0, dtype=torch.int32, out=v.mha_cu_kv_seq_lengths[1 : n + 1])
        v.mha_cu_kv_seq_lengths[n + 1 : padded_requests + 1] = v.mha_cu_kv_seq_lengths[n]
        # Unused entries point at the dummy block: the kernels read whole rows.
        rows = v.mha_block_table[:n]
        rows.copy_(self.request_to_kv_block_ids[active])
        rows.masked_fill_(rows < 0, self.kv_block_allocator.dummy_block_idx)
        v.mha_block_table[pad_r] = self.kv_block_allocator.dummy_block_idx

        self.max_seqlen_q = int(query_lengths.max())
        if not self.is_decode_only():
            # A prefill step goes to the varlen kernel, which needs max_seqlen_q > 1.
            self.max_seqlen_q = max(2, self.max_seqlen_q)
        self.max_seqlen_k = int(kv_lengths.max())

        self.transfer_bookkeeping_to_gpu()

    def transfer_bookkeeping_to_gpu(self) -> None:
        """One copy of the whole pinned buffer. Asynchronous: the next CPU write waits for it."""
        self._gpu_buf.copy_(self._cpu_buf, non_blocking=True)
        if self.device.type == "cuda":
            self._transfer_done = torch.cuda.Event()
            self._transfer_done.record()

    def _wait_for_transfer(self) -> None:
        # The copy reads the pinned buffer after it is queued, so the buffer
        # must not change until it has run.
        if self._transfer_done is not None:
            self._transfer_done.synchronize()
            self._transfer_done = None

    def current_input_and_position_ids(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The padded token row on the GPU, as ``(1, padded_tokens)`` input and position ids."""
        n = self.padded_active_token_count
        return (
            self.gpu_view.token_to_input_ids[:n].unsqueeze(0),
            self.gpu_view.token_to_pos_ids[:n].unsqueeze(0),
        )

    def last_token_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """``(1, padded_tokens, X)`` to ``(active_requests, X)``: each request's last token.

        ``X`` is the vocabulary for logits, or ``d_model`` for the hidden
        states the model selects before its LM head.
        """
        if logits.dim() != 3 or logits.size(0) != 1 or logits.size(1) != self.padded_active_token_count:
            raise ValueError(
                f"logits {tuple(logits.shape)}: expected (1, {self.padded_active_token_count}, vocab)"
            )
        idxs = self.gpu_view.active_request_last_token_idxs[: self.active_request_count]
        return logits[0].index_select(0, idxs)

    # ------------------------------------------------------------------
    # The KV cache
    # ------------------------------------------------------------------

    def append_key_value_cache(self, layer_number: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Write the step's ``(padded_tokens, heads, d_head)`` keys and values into the cache.

        Every token of the padded row is written, padding into the dummy block.
        ``layer_number`` is the layer's index on this pipeline stage.
        """
        n = self.padded_active_token_count
        slots = self.gpu_view.token_to_kv_slot[:n]
        self._memory_buffer_slots[0, layer_number].index_copy_(0, slots, key[:n])
        self._memory_buffer_slots[1, layer_number].index_copy_(0, slots, value[:n])

    def key_value_cache(self, layer_number: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's ``(blocks, block_size, heads, d_head)`` key and value caches."""
        return self.memory_buffer[0, layer_number], self.memory_buffer[1, layer_number]

    # ------------------------------------------------------------------
    # Moving request slots
    # ------------------------------------------------------------------

    def _request_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.request_ids,
            self.request_query_lengths,
            self.request_kv_length_offsets,
            self.request_in_prefill_status_tensor,
            self.request_output_lengths,
            self.request_kv_block_counts,
            self.request_last_kv_block_id,
            self.request_last_kv_block_offset,
            self.request_to_kv_block_ids,
        )

    def _move_book_keeping_tensors(self, src_idxs, dst_idxs, next_tokens) -> None:
        """Copy slots ``src_idxs`` onto ``dst_idxs``. A permutation of the two is a swap."""
        for t in self._request_tensors():
            t[dst_idxs] = t[src_idxs]
        next_tokens[dst_idxs] = next_tokens[src_idxs]

    def _swap_book_keeping_tensors(self, src_idxs, dst_idxs, next_tokens) -> None:
        both_src = torch.cat((src_idxs, dst_idxs))
        both_dst = torch.cat((dst_idxs, src_idxs))
        self._move_book_keeping_tensors(both_src, both_dst, next_tokens)

    def release_memory_blocks_from_request_indexes(self, request_indexes: torch.Tensor) -> None:
        blocks = self.request_to_kv_block_ids[request_indexes]
        self.kv_block_allocator.release_memory_blocks(blocks[blocks >= 0])
        self.request_to_kv_block_ids[request_indexes] = -1

    # ------------------------------------------------------------------
    # Pause, resume, evict
    # ------------------------------------------------------------------

    def _needs_new_block(self, request_slice: slice) -> torch.Tensor:
        """1 where the last block is full, so the next token needs another (int32)."""
        return (self.request_last_kv_block_offset[request_slice] >= self.block_size_tokens - 1).to(torch.int32)

    def _max_allowed_active(self) -> int:
        return min(self.max_requests, self.max_tokens)

    def resume_paused_requests(
        self, active_request_count: int, newly_paused_request_ids: torch.Tensor | None
    ) -> tuple[int, torch.Tensor | None]:
        """Resume paused requests from the right (last in, first out) while blocks and slots last."""
        resume_count = 0
        P = self.paused_request_count
        if P > 0:
            # Requests resume from the right, so count from the right.
            needs_new_block = self._needs_new_block(slice(0, P)).flip(0)
            allowed = max(0, self._max_allowed_active() - active_request_count)
            candidates = min(P, allowed)
            if candidates > 0:
                cumulative = needs_new_block[:candidates].cumsum(0)
                resume_count = int((cumulative <= self.kv_block_allocator.get_allocatable_count()).sum())

        if resume_count == 0:
            return active_request_count, newly_paused_request_ids

        self.paused_request_count -= resume_count
        active_request_count += resume_count
        resumed = slice(self.paused_request_count, self.paused_request_count + resume_count)
        resumed_ids = self.request_ids[resumed].clone()

        rows = self.paused_request_count + torch.nonzero(self._needs_new_block(resumed)).squeeze(1)
        if rows.numel() > 0:
            block_ids = self.kv_block_allocator.allocate_memory_blocks(rows.numel())
            assert block_ids is not None, "resume counted blocks it could not allocate"
            cols = self.request_kv_block_counts[rows].long()
            self.request_to_kv_block_ids[rows, cols] = block_ids
            self.request_kv_block_counts[rows] += 1
            self.request_last_kv_block_id[rows] = block_ids

        if newly_paused_request_ids is not None:
            newly_paused_request_ids = newly_paused_request_ids[~torch.isin(newly_paused_request_ids, resumed_ids)]
        return active_request_count, newly_paused_request_ids

    def _paused_count_within_block_budget(self) -> int:
        """The longest left prefix of paused requests whose blocks fit ``paused_limit``."""
        budget = self.kv_block_allocator.paused_limit
        if self.paused_request_count == 0 or budget == 0:
            return 0
        cumulative = self.request_kv_block_counts[: self.paused_request_count].cumsum(0)
        return int((cumulative <= budget).sum())

    def evict_overflow_paused_requests(
        self, active_request_count: int, next_tokens: torch.Tensor
    ) -> torch.Tensor | None:
        """Evict the fewest right-most paused requests that let the rest of the overflow resume.

        Paused requests beyond the ``paused_limit`` budget may not stay paused:
        each resumes now or is evicted. Evicting a request releases its blocks,
        which may let the ones to its left resume.
        """
        P = self.paused_request_count
        retained = self._paused_count_within_block_budget()
        overflow = P - retained
        if overflow == 0:
            return None

        allowed = max(0, self._max_allowed_active() - active_request_count)
        overflow_slice = slice(retained, P)
        # Survivors are the left part of the overflow; evictees the right.
        survivor_new_blocks = torch.cat(
            (torch.zeros(1, dtype=torch.int64), self._needs_new_block(overflow_slice).cumsum(0))
        ).tolist()
        evictee_blocks = torch.cat(
            (torch.zeros(1, dtype=torch.int64), self.request_kv_block_counts[overflow_slice].flip(0).cumsum(0))
        ).tolist()
        available = self.kv_block_allocator.get_allocatable_count()

        evict_count = None
        for candidate in range(overflow + 1):
            survivors = overflow - candidate
            if survivors > allowed:
                continue
            if survivor_new_blocks[survivors] <= available + evictee_blocks[candidate]:
                evict_count = candidate
                break
        assert evict_count is not None, "evicting every overflow request must always suffice"
        if evict_count == 0:
            return None

        evict_start = P - evict_count
        evict_idxs = torch.arange(evict_start, P)
        evict_ids = self.request_ids[evict_start:P].clone()
        self.release_memory_blocks_from_request_indexes(evict_idxs)

        # Move the evicted slots past the active ones, moving as few as possible.
        if evict_count < active_request_count:
            src = evict_idxs
            dst = torch.arange(self.total_request_count - evict_count, self.total_request_count)
        else:
            src = torch.arange(evict_start, evict_start + active_request_count)
            dst = torch.arange(P, P + active_request_count)
        self._swap_book_keeping_tensors(src, dst, next_tokens)

        self.paused_request_count -= evict_count
        self.total_request_count -= evict_count
        self.request_to_kv_block_ids[self.total_request_count : self.total_request_count + evict_count] = -1
        return evict_ids

    # ------------------------------------------------------------------
    # After the step
    # ------------------------------------------------------------------

    def update_requests(self, active_requests_mask: torch.Tensor, new_tokens: torch.Tensor) -> dict:
        """Apply a step's results and lay out the next step's decode tokens.

        Args:
            active_requests_mask: one entry per active request, in slot order
                (the order of the step's logits): 1 if it keeps going, 0 if it
                finished.
            new_tokens: the token sampled for each active request, same order.

        Returns:
            ``{"newly_paused_request_ids", "evict_request_ids"}``, each a
            tensor or None. The engine queues evicted requests to be
            prefilled again, ahead of new ones.
        """
        self._wait_for_transfer()
        active_requests_mask = active_requests_mask.cpu().to(torch.int32)
        new_tokens = new_tokens.cpu().to(torch.int64)
        n = self.active_request_count
        if active_requests_mask.numel() != n or new_tokens.numel() != n:
            raise ValueError(
                f"expected {n} mask entries and tokens, got {active_requests_mask.numel()} and {new_tokens.numel()}"
            )

        # 1. Every request that prefilled this step now decodes.
        self.num_prefill_requests = 0
        self.request_in_prefill_status_tensor[self.paused_request_count : self.total_request_count] = 0

        active_request_count = int(active_requests_mask.sum())
        finished_request_count = n - active_request_count
        self.reset_attention_state()
        P = self.paused_request_count
        self.total_request_count = P + active_request_count

        # 2. Nothing left: release everything.
        if self.total_request_count == 0:
            if finished_request_count > 0:
                finished_idxs = torch.nonzero(active_requests_mask == 0).squeeze(1) + P
                self.release_memory_blocks_from_request_indexes(finished_idxs)
            self.request_to_kv_block_ids.fill_(-1)
            self.active_token_count = 0
            self.paused_tokens = None
            return {"newly_paused_request_ids": None, "evict_request_ids": None}

        # 3. Slot-indexed tokens: the paused requests' pending ones, then this step's.
        if P > 0:
            assert self.paused_tokens is not None and self.paused_tokens.numel() == P
            next_tokens = torch.cat((self.paused_tokens, new_tokens))
        else:
            next_tokens = new_tokens.clone()

        # 4. Release finished requests and fill their slots with active ones from the right.
        if finished_request_count > 0:
            finished_idxs = torch.nonzero(active_requests_mask == 0).squeeze(1) + P
            self.release_memory_blocks_from_request_indexes(finished_idxs)
            if active_request_count > 0:
                holes_on_left = torch.nonzero(active_requests_mask[:active_request_count] == 0).squeeze(1) + P
                actives_on_right = (
                    torch.nonzero(active_requests_mask[active_request_count:]).squeeze(1) + active_request_count + P
                )
                self._move_book_keeping_tensors(actives_on_right, holes_on_left, next_tokens)
                self.request_to_kv_block_ids[actives_on_right] = -1

        # 5. Pause the active requests whose last block is full, moving them left.
        newly_paused_request_ids = None
        if active_request_count > 0:
            active = slice(P, P + active_request_count)
            needs = self._needs_new_block(active)
            k = int(needs.sum())
            if 0 < k < active_request_count:
                stay_on_left = torch.nonzero(needs[:k] == 0).squeeze(1) + P
                pause_on_right = torch.nonzero(needs[k:]).squeeze(1) + k + P
                self._swap_book_keeping_tensors(pause_on_right, stay_on_left, next_tokens)
            if k > 0:
                newly_paused_request_ids = self.request_ids[P : P + k].clone()
            self.paused_request_count += k
            active_request_count -= k

        # 6. Resume what fits; evict paused requests over the budget; resume again.
        active_request_count, newly_paused_request_ids = self.resume_paused_requests(
            active_request_count, newly_paused_request_ids
        )
        evict_request_ids = self.evict_overflow_paused_requests(active_request_count, next_tokens)
        if evict_request_ids is not None and newly_paused_request_ids is not None:
            newly_paused_request_ids = newly_paused_request_ids[~torch.isin(newly_paused_request_ids, evict_request_ids)]
        active_request_count, newly_paused_request_ids = self.resume_paused_requests(
            active_request_count, newly_paused_request_ids
        )
        assert active_request_count > 0 or self.total_request_count == 0, (
            f"no active request with {self.paused_request_count} paused: paused_limit must leave a block free"
        )
        assert self.total_request_count == self.paused_request_count + active_request_count

        # 7. Advance the active requests by the tokens they ran; each decodes one next.
        P = self.paused_request_count
        active = slice(P, self.total_request_count)
        self.paused_tokens = next_tokens[:P].clone() if P > 0 else None
        self.request_kv_length_offsets[active] += self.request_query_lengths[active]
        self.request_query_lengths[active] = 1
        self.request_last_kv_block_offset[active] = (
            self.request_last_kv_block_offset[active] + 1
        ) % self.block_size_tokens

        # 8. The next token row: one decode token per active request.
        T = active_request_count
        self.active_token_count = T
        positions = self.request_kv_length_offsets[active]
        self.token_to_input_ids[:T] = next_tokens[active]
        self.token_to_pos_ids[:T] = positions
        self.token_to_position_in_request[:T] = positions
        self.token_to_request_idx[:T] = torch.arange(P, self.total_request_count, dtype=torch.int32)
        self.token_to_block_idx[:T] = self.request_last_kv_block_id[active]
        self.token_to_local_position_within_kv_block[:T] = positions % self.block_size_tokens

        return {"newly_paused_request_ids": newly_paused_request_ids, "evict_request_ids": evict_request_ids}
