"""Check generation through the paged KV cache against the model without one.

The reference is the forward ``Transformer.generate()`` runs: the whole
sequence, no cache. Run once over a request's prompt and generated tokens,
its logits at the last prompt position and after are what ``generate()``
would have sampled each new token from.

1. **fp32, the PyTorch backend, small blocks.** Greedy generation through
   the cache must pick the reference's argmax at every position, with
   logits equal to a relative max error of ``FP32_TOLERANCE``. Over:
   one request; a mixed batch with fewer slots than requests, so later
   requests join decoding ones (mixed steps); the same batch in a pool
   small enough to pause and evict, with and without a paused budget;
   blocks of one token; and the full-logits path.
2. **bf16 at block size 256.** flash-attention and the PyTorch backend on
   the same workload, teacher-forced with the fp32 tokens: each one's error
   against the fp32 reference, next to the cache-free bf16 forward's error,
   and the two backends against each other.
3. **Negative controls**, which must fail: positions not reset per
   request, a top-left causal mask, the K/V write skipped, the block table
   off by one, padding written into a real block.

    python -m tools.check_paged_attention [--checkpoint checkpoints/small_packed/final]
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys

# NGC containers set this to 1, which runs fp32 matmuls in TF32 (errors ~1e-4)
# whatever torch.backends says. It must be off before torch initializes cuBLAS.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch  # noqa: E402

from inference import paged_attention  # noqa: E402
from inference.checkpoint import load_model  # noqa: E402
from inference.config import InferenceConfig  # noqa: E402
from inference.dynamic_context import DynamicInferenceContext  # noqa: E402
from inference.paged_generate import paged_generate  # noqa: E402

FP32_TOLERANCE = 2e-5
CONTROL_THRESHOLD = 1e-2


@dataclasses.dataclass
class Case:
    name: str
    prompt_lengths: list[int]
    new_tokens: list[int]
    config: InferenceConfig


MIXED_PROMPTS = [1, 5, 16, 17, 100, 200, 333]
MIXED_NEW = [40, 1, 25, 60, 30, 50, 20]
# Short prompts, long outputs: requests are admitted, then outgrow the pool.
GROWING_PROMPTS = [12, 25, 3, 40, 7, 60, 33]
GROWING_NEW = [90, 70, 100, 60, 85, 50, 75]
# Two 256-token blocks each at full length; three blocks for four slots.
LONG_PROMPTS = [200, 230, 150, 250, 180]
LONG_NEW = [150, 120, 200, 100, 160]


def fp32_cases() -> list[Case]:
    return [
        Case("one request", [37], [60], InferenceConfig(block_size_tokens=16, num_blocks=64, max_requests=4, max_tokens=512)),
        Case("mixed batch, 4 slots", MIXED_PROMPTS, MIXED_NEW,
             InferenceConfig(block_size_tokens=16, num_blocks=256, max_requests=4, max_tokens=512)),
        Case("tight pool", GROWING_PROMPTS, GROWING_NEW,
             InferenceConfig(block_size_tokens=8, num_blocks=30, max_requests=4, max_tokens=512)),
        Case("tight pool, paused budget", GROWING_PROMPTS, GROWING_NEW,
             InferenceConfig(block_size_tokens=8, num_blocks=30, paused_num_blocks=8, max_requests=4, max_tokens=512)),
        Case("long requests", LONG_PROMPTS, LONG_NEW,
             InferenceConfig(block_size_tokens=16, num_blocks=256, max_requests=4, max_tokens=1024)),
        Case("blocks of 1 token", [3, 30, 70, 9], [20, 40, 10, 33],
             InferenceConfig(block_size_tokens=1, num_blocks=120, max_requests=4, max_tokens=512)),
        Case("full logits", MIXED_PROMPTS, MIXED_NEW,
             InferenceConfig(block_size_tokens=16, num_blocks=256, max_requests=4, max_tokens=512,
                             materialize_only_last_token_logits=False)),
    ]


def make_prompts(lengths: list[int], vocab: int) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    return [torch.randint(0, vocab, (n,), generator=gen) for n in lengths]


@torch.no_grad()
def reference_logits(model, prompts, tokens, vocab) -> list[torch.Tensor]:
    """The cache-free forward's logits at each position a token was generated from."""
    out = []
    for prompt, toks in zip(prompts, tokens):
        seq = torch.cat((prompt, torch.tensor(toks[:-1], dtype=torch.long))).cuda()
        logits = model(seq[None])[0, prompt.numel() - 1 :, :vocab]
        out.append(logits.float())
    return out


def rel_error(got: list[torch.Tensor], ref: list[torch.Tensor]) -> float:
    num = max((g - r).abs().max().item() for g, r in zip(got, ref))
    return num / max(r.abs().max().item() for r in ref)


def make_context(model, config: InferenceConfig, backend: str) -> DynamicInferenceContext:
    dtype = next(model.parameters()).dtype
    config = dataclasses.replace(config, attention_backend=backend)
    return DynamicInferenceContext(model.config, config, kv_dtype=dtype, device="cuda")


def run_fp32(model, vocab) -> tuple[bool, dict[str, list[list[int]]]]:
    print("== fp32, PyTorch backend: greedy generation through the cache vs the cache-free forward ==")
    print(f"| Case | Block | Blocks | Steps | Decode-only | Kept paused | Evictions | Tokens | Relative max logit error |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    ok, tokens_by_case = True, {}
    for case in fp32_cases():
        prompts = make_prompts(case.prompt_lengths, vocab)
        ctx = make_context(model, case.config, "torch")
        res = paged_generate(model, ctx, prompts, case.new_tokens, vocab_size=vocab, collect_logits=True)
        ref = reference_logits(model, prompts, res.tokens, vocab)
        err = rel_error(res.logits, ref)
        argmax_ok = all(torch.equal(r.argmax(-1).cpu(), torch.tensor(t)) for r, t in zip(ref, res.tokens))
        passed = argmax_ok and err <= FP32_TOLERANCE and all(len(t) == n for t, n in zip(res.tokens, case.new_tokens))
        ok &= passed
        tokens_by_case[case.name] = res.tokens
        print(
            f"| {case.name} | {case.config.block_size_tokens} | {ctx.kv_block_allocator.total_count} | {res.steps} "
            f"| {res.decode_only_steps} | {res.kept_paused} | {res.evictions} "
            f"| {'same' if argmax_ok else 'DIFFERENT'} | {err:.1e}{'' if passed else '  FAIL'} |"
        )
        del ctx
    return ok, tokens_by_case


def run_bf16(prefix: str, ref_model, vocab, tokens_by_case) -> bool:
    print("\n== bf16, block size 256, teacher-forced with the fp32 tokens: relative max logit error vs fp32 ==")
    model, _ = load_model(prefix, dtype=torch.bfloat16)
    workloads = [
        ("mixed batch, 4 slots", MIXED_PROMPTS, MIXED_NEW, tokens_by_case["mixed batch, 4 slots"],
         InferenceConfig(block_size_tokens=256, num_blocks=32, max_requests=4, max_tokens=512)),
        ("long requests, 3 blocks", LONG_PROMPTS, LONG_NEW, tokens_by_case["long requests"],
         InferenceConfig(block_size_tokens=256, num_blocks=4, max_requests=4, max_tokens=1024)),
    ]
    print("| Workload | Steps (decode-only) | Evictions | Cache-free bf16 | Paged, flash | Paged, PyTorch | Flash vs PyTorch |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    ok = True
    for name, prompt_lengths, new_tokens, tokens, config in workloads:
        prompts = make_prompts(prompt_lengths, vocab)
        ref = reference_logits(ref_model, prompts, tokens, vocab)
        runs = {}
        for backend in ("flash", "torch"):
            ctx = make_context(model, config, backend)
            runs[backend] = paged_generate(
                model, ctx, prompts, new_tokens, vocab_size=vocab, forced_tokens=tokens, collect_logits=True
            )
            del ctx
        no_cache = reference_logits(model, prompts, tokens, vocab)
        flash, torch_ = runs["flash"], runs["torch"]
        finite = all(bool(torch.isfinite(t).all()) for r in (flash, torch_) for t in r.logits)
        bound = 4 * rel_error(no_cache, ref)
        passed = finite and rel_error(flash.logits, ref) <= bound and rel_error(torch_.logits, ref) <= bound
        ok &= passed
        print(
            f"| {name} | {flash.steps} ({flash.decode_only_steps}) | {flash.evictions} | {rel_error(no_cache, ref):.1e} "
            f"| {rel_error(flash.logits, ref):.1e} | {rel_error(torch_.logits, ref):.1e} "
            f"| {rel_error(flash.logits, torch_.logits):.1e}{'' if passed else '  FAIL'} |"
        )
    print("Pass: every logit finite, and both paged errors within 4x the cache-free bf16 error.")
    del model
    return ok


def run_controls(model, vocab, tokens) -> bool:
    print("\n== negative controls (fp32, mixed batch, teacher-forced): each must fail ==")
    case = fp32_cases()[1]
    prompts = make_prompts(case.prompt_lengths, vocab)
    ref = reference_logits(model, prompts, tokens, vocab)

    def positions_not_reset(ctx):
        original = ctx.current_input_and_position_ids

        def patched():
            ids, pos = original()
            return ids, torch.arange(pos.shape[1], device=pos.device)[None]

        ctx.current_input_and_position_ids = patched

    def top_left_mask(ctx):
        paged_attention.causal_mask = lambda q, k, device: (
            torch.arange(k, device=device)[None, :] <= torch.arange(q, device=device)[:, None]
        )

    def kv_write_skipped(ctx):
        ctx.memory_buffer.zero_()
        ctx.append_key_value_cache = lambda layer, key, value: None

    def block_table_off_by_one(ctx):
        original = ctx.initialize_attention_state

        def patched():
            original()
            table = ctx.gpu_view.mha_block_table
            table.copy_((table + 1) % ctx.kv_block_allocator.pool_size)

        ctx.initialize_attention_state = patched

    def padding_in_real_block(ctx):
        original = ctx.initialize_attention_state

        def patched():
            original()
            real = int(ctx.cpu_view.mha_block_table[0, 0])
            pad = slice(ctx.active_token_count, ctx.padded_active_token_count)
            ctx.gpu_view.token_to_kv_slot[pad] = real * ctx.block_size_tokens

        ctx.initialize_attention_state = patched

    ok = True
    original_mask = paged_attention.causal_mask
    print("| Planted bug | Relative max logit error | Caught |")
    print("| --- | --- | --- |")
    for name, plant in [
        ("positions not reset per request", positions_not_reset),
        ("top-left causal mask", top_left_mask),
        ("K/V write skipped", kv_write_skipped),
        ("block table off by one", block_table_off_by_one),
        ("padding written into a real block", padding_in_real_block),
    ]:
        ctx = make_context(model, case.config, "torch")
        plant(ctx)
        try:
            res = paged_generate(model, ctx, prompts, case.new_tokens, vocab_size=vocab, forced_tokens=tokens, collect_logits=True)
            err = rel_error([torch.nan_to_num(t, nan=1e9) for t in res.logits], ref)
        finally:
            paged_attention.causal_mask = original_mask
        caught = err > CONTROL_THRESHOLD
        ok &= caught
        print(f"| {name} | {err:.1e} | {'yes' if caught else 'NO'} |")
        del ctx
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default="checkpoints/small_packed/final")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model, info = load_model(args.checkpoint, dtype=torch.float32)
    vocab = info.vocab_size
    print(f"{args.checkpoint}: {model.config.num_layers} layers, d_model {model.config.d_model}, "
          f"{model.config.num_heads} heads, vocabulary {vocab} (padded to {model.config.vocab_size})\n")

    ok, tokens = run_fp32(model, vocab)
    ok &= run_bf16(args.checkpoint, model, vocab, tokens)
    ok &= run_controls(model, vocab, tokens["mixed batch, 4 slots"])
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
