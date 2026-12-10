"""Check that a checkpoint loads in any layout and gives the same logits.

Two steps. First, in the layout the checkpoint was trained in, load it and
save the logits of a fixed batch as the reference: there the loader only
renames nothing and copies every shard as it is, which is exactly the
training model. Then, in any other layout, load it again and compare:

    torchrun --nproc-per-node 4 -m tools.check_checkpoint ckpt/final \\
        --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --save-reference ref.pt
    python -m tools.check_checkpoint ckpt/final --reference ref.pt
    torchrun --nproc-per-node 4 -m tools.check_checkpoint ckpt/final \\
        --tensor-model-parallel-size 4 --sequence-parallel --reference ref.pt

The model is loaded with no model flags: the config comes from the
checkpoint. fp32 must match the reference to a relative max-element error
of 2e-5; bf16 is reported against it. ``--break`` corrupts the re-sharding
(a negative control) and must fail.
"""

from __future__ import annotations

import argparse
import os
import sys

# NGC containers set this to 1, which runs fp32 matmuls in TF32 (errors ~1e-4)
# whatever torch.backends says. It must be off before torch initializes cuBLAS.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch  # noqa: E402

from inference import checkpoint as ckpt
from model import parallel_state as mpu
from model.pipeline_parallel import recv_forward, send_forward
from model.transformer import Transformer
from train.distributed import cleanup, setup

FP32_TOLERANCE = 2e-5


def forward_logits(model: Transformer, input_ids: torch.Tensor) -> torch.Tensor | None:
    """One forward through every pipeline stage; the logits on the last stage."""
    batch, seq_len = input_ids.shape
    if model.config.sequence_parallel_enabled:
        seq_len //= mpu.get_tensor_model_parallel_world_size()
    shape = (batch, seq_len, model.config.d_model)
    dtype = next(model.parameters()).dtype
    model.set_input_tensor(recv_forward(shape, dtype, input_ids.device))
    out = model(input_ids)
    send_forward(out, shape, dtype, input_ids.device)
    return out if mpu.is_pipeline_last_stage() else None


def load(prefix: str, dtype: torch.dtype, device: torch.device, broken: str | None) -> tuple[Transformer, ckpt.CheckpointInfo]:
    info = ckpt.read_checkpoint_info(prefix)
    model = Transformer(ckpt.inference_config(info))
    if broken == "pp-offset":
        offset, model.layer_offset = model.layer_offset, 0
        ckpt.load_state_into(model, info)
        model.layer_offset = offset
    elif broken == "tp-order":
        assemble = ckpt._assemble
        ckpt._assemble = lambda shards, *a: assemble(shards[::-1], *a)
        try:
            ckpt.load_state_into(model, info)
        finally:
            ckpt._assemble = assemble
    else:
        ckpt.load_state_into(model, info)
    return model.to(device=device, dtype=dtype).eval(), info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefix", help="checkpoint shard prefix, e.g. checkpoints/final")
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-model-parallel-size", type=int, default=1)
    parser.add_argument("--expert-model-parallel-size", type=int, default=1,
                        help="only to compute the reference of a checkpoint trained with EP")
    parser.add_argument("--sequence-parallel", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save-reference", metavar="PATH")
    group.add_argument("--reference", metavar="PATH")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--break", dest="broken", choices=["tp-order", "pp-offset"])
    args = parser.parse_args()

    device = setup(
        tensor_model_parallel_size=args.tensor_model_parallel_size,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        expert_model_parallel_size=args.expert_model_parallel_size,
        sequence_parallel=args.sequence_parallel,
    )
    failed = False
    try:
        info = ckpt.read_checkpoint_info(args.prefix)
        vocab = info.vocab_size or info.config["vocab_size"]
        gen = torch.Generator().manual_seed(0)
        input_ids = torch.randint(0, vocab, (args.batch, args.seq_len), generator=gen).to(device)
        reports = (
            mpu.get_tensor_model_parallel_rank() == 0
            and mpu.is_pipeline_last_stage()
            and mpu.get_data_parallel_rank() == 0
        )
        layout = (
            f"TP {args.tensor_model_parallel_size}{' + SP' if args.sequence_parallel else ''} "
            f"× PP {args.pipeline_model_parallel_size}"
            + (f" × EP {args.expert_model_parallel_size}" if args.expert_model_parallel_size > 1 else "")
        )

        results = {}
        for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            model, info = load(args.prefix, dtype, device, args.broken)
            with torch.no_grad():
                logits = forward_logits(model, input_ids)
            if logits is not None:
                results[name] = logits[..., :vocab].float().cpu()
            del model

        if reports:
            if args.save_reference:
                torch.save(results, args.save_reference)
                print(
                    f"[saved] {layout}: reference logits of {args.prefix} "
                    f"(trained at TP {info.tp_size} × PP {info.pp_size} × EP {info.ep_size}, "
                    f"step {info.step}) -> {args.save_reference}",
                    flush=True,
                )
            else:
                reference = torch.load(args.reference)
                scale = reference["fp32"].abs().max()
                err32 = ((results["fp32"] - reference["fp32"]).abs().max() / scale).item()
                err16 = ((results["bf16"] - reference["fp32"]).abs().max() / scale).item()
                ref16 = ((reference["bf16"] - reference["fp32"]).abs().max() / scale).item()
                failed = not err32 <= FP32_TOLERANCE
                status = "FAIL" if failed else "ok"
                print(
                    f"[{status}] {layout}: fp32 error {err32:.1e} (tolerance {FP32_TOLERANCE:.0e}); "
                    f"bf16 error {err16:.1e}, {err16 / ref16:.2f}x the trained layout's"
                    + (f"  [--break {args.broken}]" if args.broken else ""),
                    flush=True,
                )
        if torch.distributed.is_initialized():
            flag = torch.tensor([float(failed)], device=device)
            torch.distributed.all_reduce(flag)
            failed = flag.item() > 0
    finally:
        cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
