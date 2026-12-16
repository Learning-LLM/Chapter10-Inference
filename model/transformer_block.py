"""A single pre-norm transformer block with TP, optional SP, and optional MoE."""

from __future__ import annotations

import torch
import torch.nn as nn

from inference.base_context import BaseInferenceContext

from .attention import MultiHeadAttention
from .config import TransformerConfig
from .mlp import MLP
from .moe import MoELayer
from .nvtx import nvtx_range
from .packed_seq_params import PackedSeqParams
from .tp_layers import SequenceParallelLayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig, *, is_moe: bool = False, layer_number: int = 0) -> None:
        """``layer_number``: the block's index on this pipeline stage."""
        super().__init__()
        self.norm1 = SequenceParallelLayerNorm(config.d_model)
        self.attn = MultiHeadAttention(
            config.d_model,
            config.num_heads,
            dropout=config.dropout,
            context_parallel_size=config.context_parallel_size,
            cp_comm_type=config.cp_comm_type,
            attention_backend=config.attention_backend,
            layer_number=layer_number,
        )
        self.norm2 = SequenceParallelLayerNorm(config.d_model)
        # The MoE layer is a drop-in replacement for the dense MLP: same input
        # and output shape, so only the feed-forward sublayer changes.
        self.mlp = MoELayer(config) if is_moe else MLP(config.d_model, config.d_ff, dropout=config.dropout)
        self._mlp_nvtx_name = "moe-layer" if is_moe else "mlp"
        self.is_moe = is_moe

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        padding_mask: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
    ) -> torch.Tensor:
        """``padding_mask``: the padding of a packed batch, for the MoE router (see :class:`MoELayer`)."""
        with nvtx_range("attention"):
            x = x + self.attn(
                self.norm1(x), cos=cos, sin=sin, attn_mask=attn_mask,
                packed_seq_params=packed_seq_params, inference_context=inference_context,
            )
        with nvtx_range(self._mlp_nvtx_name):
            if self.is_moe:
                x = x + self.mlp(self.norm2(x), padding_mask)
            else:
                x = x + self.mlp(self.norm2(x))
        return x
