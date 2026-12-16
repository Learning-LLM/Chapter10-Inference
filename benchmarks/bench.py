"""Inference benchmark: the same scenarios, model and metrics for every phase.

    python -m benchmarks.bench --label baseline --engine baseline
    python -m benchmarks.bench --label baseline --scenarios decode_b8 --repeats 1

Every request of a scenario arrives at t = 0. The engine runs them all, and
each generated token gets a GPU timestamp: a CUDA event recorded when the
forward that follows it is launched (or at the end), so nothing waits on the
GPU while the scenario runs. From the timestamps, per request:

* **TTFT**, time to first token: from the start of the scenario to the
  request's first generated token. It includes queueing behind earlier
  requests, so it is the latency a user would see.
* **TPOT**, time per output token: ``(last − first) / (output_len − 1)``.
* **E2E**, end-to-end latency: from the start to the request's last token.

and per scenario the makespan, output tokens per second, and total (prompt +
output) tokens per second over the makespan. The weights are random, so the
outputs are meaningless; generation ignores EOS and always produces exactly
the requested number of tokens.

Results go to ``benchmarks/results/<label>.json``. With ``--profile`` the
measured run is bracketed by ``cudaProfilerStart/Stop`` for
``benchmarks/profile.sh``, and nothing is saved.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from model.config import TransformerConfig, padded_vocab_size
from model.nvtx import nvtx_range
from model.transformer import Transformer

from .workloads import SCENARIOS, Scenario

RESULTS_DIR = Path(__file__).parent / "results"
GPT2_VOCAB = 50257

MODEL_PRESETS: dict[str, dict] = {
    # The chapter's training model: tiny, so every step is launch-bound.
    "small": dict(d_model=256, num_heads=8, num_layers=4, d_ff=1024),
    # ~350M parameters (GPT-2 medium shape).
    "medium": dict(d_model=1024, num_heads=16, num_layers=24, d_ff=4096),
    # ~1.3B parameters.
    "large": dict(d_model=2048, num_heads=16, num_layers=24, d_ff=8192),
}


@dataclass
class RequestTiming:
    prompt_length: int
    output_length: int
    # Seconds from the start of the scenario.
    token_times: list[float]

    @property
    def ttft(self) -> float:
        return self.token_times[0]

    @property
    def e2e(self) -> float:
        return self.token_times[-1]

    @property
    def tpot(self) -> float | None:
        if len(self.token_times) < 2:
            return None
        return (self.token_times[-1] - self.token_times[0]) / (len(self.token_times) - 1)


class EventClock:
    """CUDA events on the current stream, read back only after the run."""

    def __init__(self) -> None:
        self.start = self.record()

    @staticmethod
    def record() -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def seconds(self, event: torch.cuda.Event) -> float:
        return self.start.elapsed_time(event) / 1e3


# --------------------------------------------------------------------------- #
# Engines. Each runs a whole scenario and returns one RequestTiming per
# request, in the scenario's order.
# --------------------------------------------------------------------------- #


def run_baseline(model: Transformer, scenario: Scenario, prompts: list[torch.Tensor]) -> list[RequestTiming]:
    """Static batching over the existing ``Transformer.generate()``.

    ``generate()`` recomputes the whole sequence for every new token (no KV
    cache) and takes one ``(B, S)`` batch with no padding mask. Requests are
    grouped ``static_batch_size`` at a time in arrival order; a group's
    prompts are left-padded to its longest with random tokens, and the group
    generates its longest output length. A padded batcher with a mask would
    do the same work (and lose the fused causal kernel), so the timings are,
    if anything, optimistic. Padded rows' outputs are garbage, which does not
    matter with random weights.

    ``generate()`` calls ``self.forward`` directly, so the per-step event is
    recorded by wrapping ``model.forward`` on the instance.
    """
    device = next(model.parameters()).device
    step_events: list[torch.cuda.Event] = []
    original_forward = model.forward

    def timed_forward(input_ids, *args, **kwargs):
        step_events.append(EventClock.record())
        with nvtx_range(f"forward {len(step_events) - 1} tokens={input_ids.numel()}"):
            return original_forward(input_ids, *args, **kwargs)

    model.forward = timed_forward
    try:
        clock = EventClock()
        pending: list[tuple[list[int], list[torch.cuda.Event]]] = []
        bs = scenario.static_batch_size
        for start in range(0, scenario.num_requests, bs):
            indices = list(range(start, min(start + bs, scenario.num_requests)))
            longest = max(scenario.prompt_lengths[i] for i in indices)
            new_tokens = max(scenario.output_lengths[i] for i in indices)
            rows = []
            for i in indices:
                p = prompts[i]
                pad = torch.randint(0, GPT2_VOCAB, (longest - len(p),), generator=torch.Generator().manual_seed(i))
                rows.append(torch.cat([pad, p]))
            input_ids = torch.stack(rows).to(device, non_blocking=True)
            step_events.clear()
            with nvtx_range(f"static batch {start // bs} B={len(indices)} P={longest} O={new_tokens}"):
                model.generate(input_ids, max_new_tokens=new_tokens, temperature=1.0, vocab_size=GPT2_VOCAB)
            # Token k is ready when forward k + 1 is launched, the last at the end.
            pending.append((indices, step_events[1:] + [EventClock.record()]))
        torch.cuda.synchronize()
    finally:
        del model.forward

    timings: list[RequestTiming | None] = [None] * scenario.num_requests
    for indices, token_events in pending:
        times = [clock.seconds(e) for e in token_events]
        for i in indices:
            timings[i] = RequestTiming(scenario.prompt_lengths[i], scenario.output_lengths[i],
                                       times[: scenario.output_lengths[i]])
    return timings  # type: ignore[return-value]


PAGED_BLOCK_SIZE = 256


def _paged_context(model: Transformer, scenario: Scenario, only_last_token_logits: bool):
    """A context with blocks for the scenario's largest static batch at full length, kept on the model.

    Built in the warmup run, so the cache allocation is never timed.
    """
    from inference.config import InferenceConfig
    from inference.dynamic_context import DynamicInferenceContext

    bs = scenario.static_batch_size
    blocks = max(
        sum(-(-(scenario.prompt_lengths[i] + scenario.output_lengths[i]) // PAGED_BLOCK_SIZE)
            for i in range(start, min(start + bs, scenario.num_requests)))
        for start in range(0, scenario.num_requests, bs)
    )
    key = (blocks, only_last_token_logits)
    cache = model.__dict__.setdefault("_paged_contexts", {})
    if key not in cache:
        cache.clear()
        torch.cuda.empty_cache()
        config = InferenceConfig(
            block_size_tokens=PAGED_BLOCK_SIZE,
            num_blocks=blocks + 1,
            max_requests=max(4, -(-bs // 4) * 4),
            materialize_only_last_token_logits=only_last_token_logits,
        )
        cache[key] = DynamicInferenceContext(model.config, config, kv_dtype=next(model.parameters()).dtype)
    return cache[key]


def run_paged_static(model: Transformer, scenario: Scenario, prompts: list[torch.Tensor],
                     only_last_token_logits: bool = True) -> list[RequestTiming]:
    """Static batches, as the baseline groups them, through the paged KV cache (phase 3).

    Each group is prefilled in one step, then decodes one token per request
    per step, reading earlier tokens' K/V from the cache. A request leaves
    the batch when it has its tokens, but nothing joins until the group is
    done. Greedy, through ``inference.paged_generate``.
    """
    from inference.paged_generate import paged_generate

    ctx = _paged_context(model, scenario, only_last_token_logits)
    clock = EventClock()
    token_events: list[list[torch.cuda.Event]] = [[] for _ in range(scenario.num_requests)]
    bs = scenario.static_batch_size
    for start in range(0, scenario.num_requests, bs):
        indices = list(range(start, min(start + bs, scenario.num_requests)))

        def on_tokens(ids: list[int]) -> None:
            event = EventClock.record()
            for i in ids:
                token_events[indices[i]].append(event)

        with nvtx_range(f"static batch {start // bs} B={len(indices)}"):
            paged_generate(model, ctx, [prompts[i] for i in indices],
                           [scenario.output_lengths[i] for i in indices],
                           vocab_size=GPT2_VOCAB, on_tokens=on_tokens)
    torch.cuda.synchronize()
    return [
        RequestTiming(scenario.prompt_lengths[i], scenario.output_lengths[i],
                      [clock.seconds(e) for e in token_events[i]])
        for i in range(scenario.num_requests)
    ]


def run_paged_static_full_logits(model, scenario, prompts) -> list[RequestTiming]:
    """``paged_static`` with the LM head over every token of the step, not just the last ones."""
    return run_paged_static(model, scenario, prompts, only_last_token_logits=False)


ENGINES: dict[str, Callable[[Transformer, Scenario, list[torch.Tensor]], list[RequestTiming]]] = {
    "baseline": run_baseline,
    "paged_static": run_paged_static,
    "paged_static_full_logits": run_paged_static_full_logits,
}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def _percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = q * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(timings: list[RequestTiming], wall_seconds: float) -> dict:
    makespan = max(t.e2e for t in timings)
    out_tokens = sum(t.output_length for t in timings)
    prompt_tokens = sum(t.prompt_length for t in timings)
    ttft = [t.ttft for t in timings]
    e2e = [t.e2e for t in timings]
    tpot = [t.tpot for t in timings if t.tpot is not None]
    ms = 1e3
    summary = {
        "makespan_s": makespan,
        "wall_s": wall_seconds,
        "output_tok_per_s": out_tokens / makespan,
        "total_tok_per_s": (out_tokens + prompt_tokens) / makespan,
        "ttft_ms_mean": statistics.mean(ttft) * ms,
        "ttft_ms_p50": _percentile(ttft, 0.5) * ms,
        "ttft_ms_p90": _percentile(ttft, 0.9) * ms,
        "e2e_ms_mean": statistics.mean(e2e) * ms,
        "e2e_ms_p90": _percentile(e2e, 0.9) * ms,
    }
    if tpot:
        summary.update(
            tpot_ms_mean=statistics.mean(tpot) * ms,
            tpot_ms_p50=_percentile(tpot, 0.5) * ms,
            tpot_ms_p90=_percentile(tpot, 0.9) * ms,
        )
    if all(t.output_length == 1 for t in timings):
        # Prefill scenarios: prompt tokens processed per second until the last first token.
        summary["prefill_tok_per_s"] = prompt_tokens / max(ttft)
    return summary


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def build_model(preset: str, dtype: torch.dtype, attention_backend: str, max_seq_len: int,
                vocab_divisible_by: int = 1) -> Transformer:
    config = TransformerConfig(
        vocab_size=padded_vocab_size(GPT2_VOCAB, 1, vocab_divisible_by),
        max_seq_len=max_seq_len,
        dropout=0.0,
        attention_backend=attention_backend,
        **MODEL_PRESETS[preset],
    )
    torch.manual_seed(0)
    model = Transformer(config)
    return model.to(device="cuda", dtype=dtype).eval()


def _environment() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                    text=True, cwd=Path(__file__).parent).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", False
    try:
        import flash_attn
        fa = flash_attn.__version__
    except ImportError:
        fa = None
    return {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "flash_attn": fa,
        "git_commit": commit + ("-dirty" if dirty else ""),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_scenario(engine, model, scenario: Scenario, repeats: int, profile: bool) -> dict:
    prompts = scenario.prompts(GPT2_VOCAB)

    # Warmup: the same shapes, so kernel selection and the allocator are settled.
    engine(model, scenario, prompts)

    runs = []
    for r in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if profile and r == 0:
            torch.cuda.profiler.start()
        t0 = time.perf_counter()
        with nvtx_range(f"scenario {scenario.name}"):
            timings = engine(model, scenario, prompts)
        wall = time.perf_counter() - t0
        if profile and r == 0:
            torch.cuda.profiler.stop()
        summary = summarize(timings, wall)
        summary["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
        runs.append(summary)

    # Report the run with the median makespan, and keep every run.
    median = sorted(runs, key=lambda s: s["makespan_s"])[len(runs) // 2]
    return {"description": scenario.description, "num_requests": scenario.num_requests,
            "summary": median, "runs": runs}


def format_table(results: dict) -> str:
    lines = [
        "| Scenario | Makespan (s) | Output tok/s | Total tok/s | TTFT mean (ms) | TPOT mean (ms) | E2E p90 (ms) | Peak mem (GB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        s = r["summary"]
        tpot = f"{s['tpot_ms_mean']:.2f}" if "tpot_ms_mean" in s else "–"
        lines.append(
            f"| `{name}` | {s['makespan_s']:.3f} | {s['output_tok_per_s']:,.0f} | {s['total_tok_per_s']:,.0f} "
            f"| {s['ttft_ms_mean']:.1f} | {tpot} | {s['e2e_ms_p90']:.1f} | {s['peak_memory_gb']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="results/<label>.json, e.g. baseline, phase3")
    parser.add_argument("--engine", default="baseline", choices=sorted(ENGINES))
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--model", default="medium", choices=sorted(MODEL_PRESETS))
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--attention-backend", default="sdpa", choices=["math", "sdpa"])
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--make-vocab-size-divisible-by", type=int, default=128,
                        help="pad the vocabulary as inference does (phase 1.1); 1 is the unpadded baseline")
    parser.add_argument("--profile", action="store_true",
                        help="bracket the first measured run with cudaProfilerStart/Stop (for nsys); do not save")
    args = parser.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    model = build_model(args.model, dtype, args.attention_backend, args.max_seq_len,
                        args.make_vocab_size_divisible_by)
    for name in args.scenarios:
        if SCENARIOS[name].max_total_length > args.max_seq_len:
            raise ValueError(f"{name} needs max_seq_len >= {SCENARIOS[name].max_total_length}")

    engine = ENGINES[args.engine]
    results = {}
    for name in args.scenarios:
        results[name] = run_scenario(engine, model, SCENARIOS[name], args.repeats, args.profile)
        s = results[name]["summary"]
        print(f"{name:18s} makespan {s['makespan_s']:.3f}s  out {s['output_tok_per_s']:,.0f} tok/s  "
              f"TTFT {s['ttft_ms_mean']:.1f} ms  TPOT {s.get('tpot_ms_mean', float('nan')):.2f} ms", flush=True)

    print()
    print(format_table(results))
    if args.profile:
        return
    record = {
        "label": args.label,
        "engine": args.engine,
        "model": {"preset": args.model, **MODEL_PRESETS[args.model],
                  "parameters": model.num_parameters(), "dtype": args.dtype,
                  "attention_backend": args.attention_backend, "max_seq_len": args.max_seq_len,
                  "vocab_size": model.config.vocab_size},
        "environment": _environment(),
        "results": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{args.label}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
