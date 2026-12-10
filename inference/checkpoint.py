"""Load a training checkpoint for inference, in any parallel layout.

The trainer writes one file per ``(pp, tp, ep)`` shard,
``{prefix}_pp{p}_tp{t}[_ep{e}].pt`` (``train/trainer.py``). Since phase 1 of
chapter 10 every shard also holds the model config and the run's metadata
(tokenizer, unpadded vocabulary size, EOS id, packed-sequences flag), so::

    model, info = load_model("checkpoints/final")

rebuilds the model with no flags, in whatever TP / PP layout the process
group was initialized with, which need not be the layout it was trained in.
For every parameter of the target model the loader finds

* the **source pipeline stage** holding its layer, and the layer's index
  there (``blocks.{i}`` is stage-local);
* the **source expert-parallel rank** holding each of its experts, and the
  expert's local index there (``local_experts.{i}``, or row ``i`` of the
  grouped weights);
* the **tensor-parallel split**, from the module type:
  :class:`~model.tp_layers.ColumnParallelLinear` splits weight and bias along
  dim 0, :class:`~model.tp_layers.RowParallelLinear` its weight along dim 1,
  :class:`~model.moe.experts.GroupedExperts` the stacked fc1 along dim 1 and
  fc2's weight along dim 2. Everything else is replicated.

and assembles it: the source TP shards concatenated into the full tensor,
zero rows added if this layout pads the vocabulary further than the source
did, and this rank's slice cut out. Which other rows are padding, the
logits never use: ``info.vocab_size`` is the tokenizer's.

Inference is dropless and never context-parallel: a checkpoint trained with
a capacity factor loads without it, and CP is not a load layout.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from model import parallel_state as mpu
from model.config import TransformerConfig, padded_vocab_size
from model.moe.experts import Experts, GroupedExperts
from model.tp_layers import ColumnParallelLinear, RowParallelLinear
from model.transformer import Transformer

_SHARD_RE = re.compile(r"_pp(\d+)_tp(\d+)(?:_ep(\d+))?\.pt$")
_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.*)$")
_SEQUENTIAL_EXPERT_RE = re.compile(r"^(.*\.experts\.local_experts\.)(\d+)(\..*)$")
_GROUPED_EXPERT_RE = re.compile(r"^.*\.experts\.(fc1_weight|fc1_bias|fc2_weight|fc2_bias)$")


@dataclass
class CheckpointInfo:
    """What a checkpoint says about itself, read from its first shard."""

    prefix: str
    step: int
    tp_size: int
    pp_size: int
    ep_size: int
    # The saved TransformerConfig as a dict; None for checkpoints older than
    # chapter 10, which need the config given explicitly.
    config: dict | None
    metadata: dict = field(default_factory=dict)
    format_version: int = 0
    shards: dict[tuple[int, int, int], Path] = field(default_factory=dict)

    @property
    def vocab_size(self) -> int | None:
        """The tokenizer's vocabulary: logits at and above it are padding."""
        return self.metadata.get("vocab_size")


def _find_shards(prefix: str | Path) -> dict[tuple[int, int, int], Path]:
    prefix = Path(prefix)
    shards = {}
    for path in prefix.parent.glob(f"{prefix.name}_pp*_tp*.pt"):
        match = _SHARD_RE.search(path.name)
        if match and path.name[: match.start()] == prefix.name:
            pp, tp, ep = (int(g) if g is not None else 0 for g in match.groups())
            shards[(pp, tp, ep)] = path
    if not shards:
        raise FileNotFoundError(f"no checkpoint shards {prefix}_pp*_tp*.pt")
    return shards


def _load_shard(path: Path) -> dict:
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def read_checkpoint_info(prefix: str | Path) -> CheckpointInfo:
    shards = _find_shards(prefix)
    first = _load_shard(shards[min(shards)])
    info = CheckpointInfo(
        prefix=str(prefix),
        step=first["step"],
        tp_size=first["tp_size"],
        pp_size=first["pp_size"],
        ep_size=first.get("ep_size", 1),
        config=first.get("config"),
        metadata=first.get("metadata", {}),
        format_version=first.get("format_version", 0),
        shards=shards,
    )
    expected = {
        (p, t, e) for p in range(info.pp_size) for t in range(info.tp_size) for e in range(info.ep_size)
    }
    if set(shards) != expected:
        missing = sorted(expected - set(shards))
        raise FileNotFoundError(f"checkpoint {prefix} is missing shards (pp, tp, ep) = {missing}")
    return info


def inference_config(
    info: CheckpointInfo,
    *,
    config: TransformerConfig | None = None,
    sequence_parallel: bool | None = None,
    max_seq_len: int | None = None,
    attention_backend: str | None = None,
    make_vocab_size_divisible_by: int = 128,
) -> TransformerConfig:
    """The saved config, set to this process's layout and for inference.

    ``config`` replaces the saved one (and is required for checkpoints that
    carry none); its parallel sizes are ignored either way. ``max_seq_len``
    only sizes the RoPE tables, which are not saved, so it can exceed the
    training length. The vocabulary is padded to a multiple of
    ``make_vocab_size_divisible_by`` x TP: the loader fills the new rows
    with zeros, and their logits must be dropped before sampling.
    """
    if config is not None:
        values = dataclasses.asdict(config)
    elif info.config is not None:
        values = dict(info.config)
    else:
        raise ValueError(
            f"{info.prefix} was saved before checkpoints carried their config: pass config="
        )
    known = {f.name for f in dataclasses.fields(TransformerConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"checkpoint config has fields this code does not know: {sorted(unknown)}")
    if mpu.model_parallel_is_initialized() and mpu.get_context_parallel_world_size() > 1:
        raise NotImplementedError("inference does not support context parallelism")

    tp = mpu.get_tensor_model_parallel_world_size()
    values.update(
        vocab_size=padded_vocab_size(values["vocab_size"], tp, make_vocab_size_divisible_by),
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=mpu.get_pipeline_model_parallel_world_size(),
        expert_model_parallel_size=mpu.get_expert_model_parallel_world_size(),
        context_parallel_size=1,
        sequence_parallel=mpu.sequence_parallel_is_enabled() if sequence_parallel is None else sequence_parallel,
        dropout=0.0,
        # Dropless: with a capacity factor a token's experts would depend on
        # what else shares the step.
        moe_expert_capacity_factor=None,
        moe_pad_expert_input_to_capacity=False,
        # Inference shapes change every step; compiled routing would recompile.
        moe_compile_routing=False,
    )
    if max_seq_len is not None:
        values["max_seq_len"] = max_seq_len
    if attention_backend is not None:
        values["attention_backend"] = attention_backend
    return TransformerConfig(**values)


def _tp_split_dims(model: nn.Module) -> dict[str, int]:
    """``state_dict`` key -> the dim it is split along across TP (absent: replicated)."""
    dims = {}
    for name, module in model.named_modules():
        prefix = f"{name}." if name else ""
        if isinstance(module, ColumnParallelLinear):
            dims[prefix + "weight"] = 0
            if module.bias is not None:
                dims[prefix + "bias"] = 0
        elif isinstance(module, RowParallelLinear):
            dims[prefix + "weight"] = 1
        elif isinstance(module, GroupedExperts):
            dims.update({prefix + "fc1_weight": 1, prefix + "fc1_bias": 1, prefix + "fc2_weight": 2})
    return dims


def _local_expert_start(model: nn.Module) -> int:
    experts = next((m for m in model.modules() if isinstance(m, (Experts, GroupedExperts))), None)
    return 0 if experts is None else experts.local_expert_indices.start


class _ShardReader:
    """Source tensors by name, from lazily opened (memory-mapped) shards."""

    def __init__(self, info: CheckpointInfo, num_layers: int, num_experts: int | None) -> None:
        self.info = info
        self.layers_per_stage = num_layers // info.pp_size
        self.experts_per_rank = None if num_experts is None else num_experts // info.ep_size
        self._open: dict[tuple[int, int, int], dict] = {}

    def _state(self, pp: int, tp: int, ep: int) -> dict:
        key = (pp, tp, ep)
        if key not in self._open:
            self._open[key] = _load_shard(self.info.shards[key])["model"]
        return self._open[key]

    def source_stage(self, global_key: str) -> tuple[int, str]:
        """The source stage of a key named by its *global* layer index, and its name there."""
        match = _BLOCK_RE.match(global_key)
        if match is None:
            if global_key.startswith("token_embedding."):
                return 0, global_key
            return self.info.pp_size - 1, global_key
        layer, rest = int(match.group(1)), match.group(2)
        return layer // self.layers_per_stage, f"blocks.{layer % self.layers_per_stage}.{rest}"

    def expert_source(self, global_expert: int) -> tuple[int, int]:
        return global_expert // self.experts_per_rank, global_expert % self.experts_per_rank

    def tp_shards(self, pp: int, ep: int, key: str) -> list[torch.Tensor]:
        try:
            return [self._state(pp, tp, ep)[key] for tp in range(self.info.tp_size)]
        except KeyError:
            raise KeyError(f"{key} not in shard pp{pp} ep{ep} of {self.info.prefix}") from None


def _assemble(shards: list[torch.Tensor], split_dim: int | None, target: torch.Tensor,
              tp_rank: int, tp_size: int, key: str) -> torch.Tensor:
    """The full tensor from the source TP shards, then this rank's slice of it."""
    full = shards[0] if split_dim is None else torch.cat(shards, dim=split_dim)
    dim = 0 if split_dim is None else split_dim
    want = target.shape[dim] * (1 if split_dim is None else tp_size)
    have = full.shape[dim]
    if have < want and key.endswith(("token_embedding.weight", "lm_head.weight")):
        # This layout pads the vocabulary further than the source did.
        pad_shape = list(full.shape)
        pad_shape[dim] = want - have
        full = torch.cat([full, full.new_zeros(pad_shape)], dim=dim)
    if split_dim is not None:
        full = full.chunk(tp_size, dim=split_dim)[tp_rank]
    if full.shape != target.shape:
        raise ValueError(f"{key}: checkpoint gives {tuple(full.shape)}, the model wants {tuple(target.shape)}")
    return full


def load_state_into(model: Transformer, info: CheckpointInfo) -> None:
    """Fill ``model`` (any TP / PP / EP layout) from ``info``'s shards."""
    config = model.config
    reader = _ShardReader(info, config.num_layers, config.num_moe_experts)
    split_dims = _tp_split_dims(model)
    tp_rank = mpu.get_tensor_model_parallel_rank()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    expert_start = _local_expert_start(model)
    target_state = model.state_dict()

    loaded = {}
    for key, target in target_state.items():
        split_dim = split_dims.get(key)
        match = _BLOCK_RE.match(key)
        global_key = key if match is None else f"blocks.{model.layer_offset + int(match.group(1))}.{match.group(2)}"
        pp, source_key = reader.source_stage(global_key)

        sequential = _SEQUENTIAL_EXPERT_RE.match(source_key)
        if sequential:
            ep, local = reader.expert_source(expert_start + int(sequential.group(2)))
            source_key = f"{sequential.group(1)}{local}{sequential.group(3)}"
            shards = reader.tp_shards(pp, ep, source_key)
        elif _GROUPED_EXPERT_RE.match(source_key):
            # Row e of the stacked weights is local expert e: gather each of
            # this rank's experts from the source rank that holds it.
            rows = []
            for e in range(target.shape[0]):
                ep, local = reader.expert_source(expert_start + e)
                rows.append([s[local] for s in reader.tp_shards(pp, ep, source_key)])
            shards = [torch.stack([row[t] for row in rows]) for t in range(info.tp_size)]
        else:
            shards = reader.tp_shards(pp, 0, source_key)
        loaded[key] = _assemble(shards, split_dim, target, tp_rank, tp_size, key)

    model.load_state_dict(loaded, strict=True)


def load_model(
    prefix: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    config: TransformerConfig | None = None,
    sequence_parallel: bool | None = None,
    max_seq_len: int | None = None,
    attention_backend: str | None = None,
    make_vocab_size_divisible_by: int = 128,
) -> tuple[Transformer, CheckpointInfo]:
    """Rebuild a trained model from its checkpoint, cast to ``dtype``, in eval mode.

    The layout is this process's: initialize the parallel groups first (or not
    at all for one GPU). ``prefix`` is the shard name without the
    ``_pp{p}_tp{t}`` suffix, e.g. ``checkpoints/final``.
    """
    info = read_checkpoint_info(prefix)
    model_config = inference_config(
        info, config=config, sequence_parallel=sequence_parallel,
        max_seq_len=max_seq_len, attention_backend=attention_backend,
        make_vocab_size_divisible_by=make_vocab_size_divisible_by,
    )
    model = Transformer(model_config)
    load_state_into(model, info)
    return model.to(device=device, dtype=dtype).eval(), info
