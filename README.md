# Chapter 10 — Inference

Up to chapter 9 this codebase only trains. The one way to run a trained
model is `Transformer.generate()`, a dozen lines that feed the whole
sequence through the model for every new token:

```python
for _ in range(max_new_tokens):
    logits = self.forward(input_ids)[:, -1, :]      # every position, every step
    next_token = torch.multinomial(softmax(logits / temperature), 1)
    input_ids = torch.cat([input_ids, next_token], dim=1)
```

It is correct, but it does no caching. The keys and values of every earlier
token are recomputed at every step, so generating `O` tokens after a
`P`-token prompt costs `O` forwards of up to `P + O` tokens, and the logits
are computed for every position when only the last one is needed. It also
takes a single `(B, S)` batch with no padding mask: every request must have
the same prompt length, and the batch runs until its longest request
finishes.

This chapter adds **inference that serves many requests at once, modeled on
Megatron-LM's dynamic inference engine** (`megatron/core/inference`):

* a **paged KV cache**: fixed-size blocks handed out from a pool, so every
  token's keys and values are computed once and memory follows each
  request's actual length;
* **in-flight (continuous) batching**: every step is one flat row of tokens
  that mixes the decode tokens of running requests with the prompt tokens of
  new ones. Requests join as soon as there is room and leave as soon as they
  finish;
* the scheduling that comes with it: admission under token, request and
  memory budgets, pausing requests that run out of KV blocks, and resuming
  or evicting them;
* tensor, sequence, pipeline and data parallelism, and MoE;
* **decode-only CUDA graphs**, **chunked prefill** and **prefix caching**.

Every phase is measured with one benchmark and an Nsight Systems trace
against the baseline below, so each change shows up as a number.

## Contents

- [The phases](#the-phases)
- [How Megatron does it](#how-megatron-does-it)
  - [The pieces](#the-pieces)
  - [One step](#one-step)
  - [The KV cache and the block allocator](#the-kv-cache-and-the-block-allocator)
  - [Request slots and per-token metadata](#request-slots-and-per-token-metadata)
  - [Attention against the cache](#attention-against-the-cache)
  - [Pausing, resuming and evicting](#pausing-resuming-and-evicting)
  - [Parallelism](#parallelism)
  - [CUDA graphs, chunked prefill and prefix caching](#cuda-graphs-chunked-prefill-and-prefix-caching)
- [Same as Megatron, and different](#same-as-megatron-and-different)
- [Decisions for this chapter](#decisions-for-this-chapter)
- [Benchmarking](#benchmarking)
  - [What is measured](#what-is-measured)
  - [Scenarios](#scenarios)
  - [Running it](#running-it)
  - [Traces](#traces)
- [Baseline: `Transformer.generate()`](#baseline-transformergenerate)
  - [Numbers](#numbers)
  - [Where the time goes](#where-the-time-goes)
  - [What the phases should change](#what-the-phases-should-change)
- [Performance by phase](#performance-by-phase)
- [Phase 0 — Kernel feasibility](#phase-0--kernel-feasibility)
- [Phase 1 — Checkpoints and model loading](#phase-1--checkpoints-and-model-loading)
- [Phase 1.1 — Padding the vocabulary](#phase-11--padding-the-vocabulary)
- [Phase 2 — The block allocator and the dynamic context](#phase-2--the-block-allocator-and-the-dynamic-context)
- [Phase 3 — Paged attention](#phase-3--paged-attention)
- [Phase 4 — The engine: in-flight batching](#phase-4--the-engine-in-flight-batching)
- [Phase 5 — Parallelism](#phase-5--parallelism)
- [Phase 6 — Decode CUDA graphs](#phase-6--decode-cuda-graphs)
- [Phase 7 — Chunked prefill](#phase-7--chunked-prefill)
- [Phase 8 — Prefix caching](#phase-8--prefix-caching)
- [Phase 9 — Benchmarks and documentation](#phase-9--benchmarks-and-documentation)
- [Background: chapter 9](#background-chapter-9)

---

## The phases

Each phase ends in something testable and in a benchmark run. Its section
is written in full once the phase is done; until then it says what the
phase will do, how it will be checked, and which numbers it should move.

| Phase | What it adds | Should move | Status |
| --- | --- | --- | --- |
| [Baseline](#baseline-transformergenerate) | The benchmark, the scenarios, nsys traces of `generate()` | | ✅ done |
| [0](#phase-0--kernel-feasibility) | A probe of flash-attention's paged-KV kernels: block sizes, mask alignment, scattered block tables | | ✅ done |
| [1](#phase-1--checkpoints-and-model-loading) | Checkpoints that carry their config; a loader that rebuilds and casts the model; an `inference_context` argument through the model | nothing (checked) | ✅ done |
| [1.1](#phase-11--padding-the-vocabulary) | The vocabulary padded to a multiple of 128 at inference, so the LM head gets Hopper GEMM kernels | everything with a batch: ~1.36× | ✅ done |
| [2](#phase-2--the-block-allocator-and-the-dynamic-context) | The KV block allocator and the dynamic context's bookkeeping: request slots, per-token metadata, pause / resume / evict | nothing (CPU only; ~175 µs of host time per step) | ✅ done |
| [3](#phase-3--paged-attention) | Paged attention: write K/V into the cache, attend with flash-attention or a PyTorch reference; last-token logits | decode TPOT at batch 32: 0.19×; throughput up to 5× | ✅ done |
| [4](#phase-4--the-engine-in-flight-batching) | The engine and the text-generation controller: scheduling, sampling, termination; a generation CLI | mixed-length makespan, TTFT | planned |
| [5](#phase-5--parallelism) | TP, SP, PP and DP replicas; MoE at EP = 1 | multi-GPU throughput | planned |
| [6](#phase-6--decode-cuda-graphs) | CUDA graphs for decode-only steps | decode TPOT | planned |
| [7](#phase-7--chunked-prefill) | Prompts longer than a step's token budget, split across steps | step-time tails, admission | planned |
| [8](#phase-8--prefix-caching) | KV blocks shared between requests with the same prefix | shared-prefix TTFT, memory | planned |
| [9](#phase-9--benchmarks-and-documentation) | The final comparison across phases, model sizes and layouts; a final pass over this README | | planned |

Expert parallelism above 1 is a later phase, after phase 9. It needs every
rank of an EP group to step together, with dummy forwards on ranks that
have nothing to run (see [Parallelism](#parallelism)).

---

## How Megatron does it

Megatron has two inference paths. The **static** one batches requests of
one shape, like `generate()` with a KV cache. The **dynamic** one is a
serving engine with in-flight batching, and is what this chapter follows.
The paths below are under `megatron/core/inference/` unless noted.

### The pieces

| Piece | What it does | Where |
| --- | --- | --- |
| `DynamicInferenceEngine` | Holds the queue of waiting requests and runs the loop: schedule, step, collect finished requests. Captures the CUDA graphs at startup | `engines/dynamic_engine.py` |
| `TextGenerationController` | One step: build the inputs, run the forward, sample, detect termination, update the context | `text_generation_controllers/text_generation_controller.py` |
| `DynamicInferenceContext` | The KV cache and all per-request and per-token state: who is active, how long each request is, where its tokens live in the cache | `contexts/dynamic_context.py` |
| `KVBlockAllocator` | The pool of KV blocks: allocate, release, and with prefix caching reference counts, hashes and eviction | `contexts/kv_block_allocator.py` |
| `MHAMetadata` | The attention metadata of one step: query and key boundaries, the block table, maximum lengths | `contexts/attention_context/mha_metadata.py` |
| `InferenceBatchDimensions` | A step's shape: token count, prefill and decode request counts. CUDA graphs are keyed on it | `batch_dimensions_utils.py` |
| `DynamicInferenceRequest`, `SamplingParams` | A request: its prompt, generated tokens, status, sampling parameters (temperature, top-k, top-p, maximum length, termination id) | `inference_request.py`, `sampling_params.py` |
| Attention | Appends the step's K/V to the cache, then attends against it with flash-attention's paged kernels | `transformer/attention.py` (`flash_decode_and_prefill`) |
| Sampling | Temperature, top-k, top-p, then a Gumbel-max draw | `sampling/torch_sampling.py` |

### One step

Every step runs the whole model once over a **flat token row**,
`[decode tokens | prefill tokens]`: one token for each request that is
generating, then the prompt tokens of each request being prefilled. The
row's length is padded to a multiple of 64, and of the TP size under
sequence parallelism.

1. **Schedule** (`schedule_waiting_requests`). Requests leave the waiting
   queue first in, first out, while the step's token budget
   (`max_tokens`), the request budget (`max_requests`) and the free KV
   blocks allow. With chunked prefill, the last admitted request may get
   only part of its prompt.
2. **Build the metadata** (`initialize_attention_state`): each token's
   request, position and cache slot; each request's query and key lengths
   and their cumulative sums; the block table. Built on the CPU and copied
   to the GPU in one transfer.
3. **Forward.** RoPE rotates each token by its own position. Every
   attention layer first **writes** the step's keys and values into their
   cache slots, then **reads** each request's whole history through its
   block table.
4. **Logits** for the last token of each request only
   (`materialize_only_last_token_logits`). Under SP the hidden states are
   gathered over TP first.
5. **Sample** a token for each request.
6. **Terminate** requests that produced the termination id or reached
   their maximum length.
7. **Update** (`update_requests`): release the blocks of finished
   requests and compact the slots; prefilled requests become decoding
   ones; requests that need a new block get one, or are paused if there is
   none.

### The KV cache and the block allocator

The cache is one tensor per rank, allocated at startup:

```
memory_buffer: (2, num_layers, num_blocks, block_size, num_heads / tp, d_head)
                ^ K and V
```

`num_blocks` comes from a memory budget (`buffer_size_gb`). Under
pipeline parallelism every stage computes its own and they take the
minimum, so a block id means the same slot on every stage. The last block
is a **dummy**: the padding tokens of a step write their K/V there, so
padding never lands in a real request's block.

`KVBlockAllocator` is a stack of free block ids on the CPU. A request
holds a list of blocks; when its last block fills, it takes another. With
prefix caching, blocks also carry a reference count and the hash of the
tokens they hold (below).

### Request slots and per-token metadata

The context keeps fixed-size tensors indexed by **request slot**, laid
out as `[paused | active | free]`:

| Per request | Meaning |
| --- | --- |
| `request_query_lengths` | Tokens this request contributes to this step (1 when decoding) |
| `request_kv_length_offsets` | Tokens already in the cache |
| `request_to_kv_block_ids` | The block table row |
| `request_kv_block_counts`, `request_last_kv_block_id`, `request_last_kv_block_offset` | Where its next token goes |
| `request_output_lengths` | Prompt plus maximum output length |

and tensors indexed by **token position in the step's row**:
`token_to_input_ids`, `token_to_pos_ids`, `token_to_request_idx`,
`token_to_block_idx`, `token_to_local_position_within_kv_block`. Finished
requests are removed by moving the remaining slots together, so the active
requests always form one contiguous range.

### Attention against the cache

Each attention layer, after RoPE:

```
memory_buffer[0, layer, token_to_block_idx, token_to_local_position] = key
memory_buffer[1, layer, token_to_block_idx, token_to_local_position] = value
```

then attention over the cache, with the block table telling the kernel
where each request's keys are:

* **mixed or prefill steps:** `flash_attn_varlen_func(q, k_cache, v_cache,
  cu_seqlens_q, cu_seqlens_k, block_table=…, causal=True)`;
* **decode-only steps:** `flash_attn_with_kvcache(q, k_cache, v_cache,
  cache_seqlens, block_table=…)`.

A request continuing a chunked prefill, or decoding, has keys in the cache
from before this step. Its queries are the **last** `q_len` of its
`kv_len` keys, so the causal mask must be aligned to the bottom right:
query `i` sees keys `0 … kv_len − q_len + i`. Flash-attention aligns that
way; [phase 0](#phase-0--kernel-feasibility) checked it.

### Pausing, resuming and evicting

The cache can run out of blocks while requests are generating. A request
that needs a new block when none is free is **paused**: it keeps its
blocks but sits out the next steps. Paused requests are **resumed** last
in, first out when blocks free up. Paused requests may keep only a
budget of blocks across steps (none by default). Beyond it the newest
are **evicted**: their blocks are released, and they go back to the
front of the waiting queue to be prefilled again from their prompt plus
what they have generated. [Phase 2](#phase-2--the-block-allocator-and-the-dynamic-context)
spells out the exact rules.

### Parallelism

What Megatron's dynamic inference supports, from its code and its test
configurations:

| Parallelism | Supported | How |
| --- | --- | --- |
| TP | yes, tested up to 8 | The cache holds each rank's heads. Every rank runs the same CPU bookkeeping and samples the same tokens |
| SP | yes | The padded token row is split over TP. The hidden states are gathered before the last-token logits |
| PP | yes, tested up to 8 | One forward per step through the stages, then the logits are broadcast from the last. The block count is the minimum over the stages. Interleaved stages are refused |
| DP | yes | One engine per DP rank. A ZMQ coordinator routes requests, by load or by longest shared prefix |
| EP | yes, tested at 4 and 8 | Expert TP may differ from TP. A rank with nothing to run does a dummy forward so the expert all-to-alls still match, and the ranks of an EP group agree on when to step |
| CP | no | Nothing splits the token row or the cache over CP |

### CUDA graphs, chunked prefill and prefix caching

* **CUDA graphs** are captured at startup for a list of
  `InferenceBatchDimensions`. A step is padded up to the nearest captured
  shape, and every input lives at a fixed GPU address.
* **Chunked prefill** gives a prompt longer than the step's token budget
  to the step in pieces. The partly prefilled request stays the last
  active slot until its prompt is done.
* **Prefix caching** hashes each full block of prompt tokens, chained with
  the hash of the block before it. A new request whose leading blocks
  match blocks already in the cache reuses them, with a reference count,
  and prefills only the rest. Unreferenced blocks stay cached until memory
  is needed, then are evicted, least recently used first.

---

## Same as Megatron, and different

**The same:** the paged cache with its dummy block, the CPU block
allocator, request slots and per-token metadata, the flat
`[decode | prefill]` token row padded to a multiple of 64, write-before-read
attention on flash-attention's paged kernels, last-token logits, the
pause, resume and evict policy, first-in-first-out admission, the
parallelism layouts above (without EP > 1 for now), CUDA graphs keyed on
the step's shape, chunked prefill, and block-hash prefix caching. The
classes keep Megatron's names where they do the same job.

**Different:**

* **A PyTorch reference attention** next to flash-attention: it gathers
  each request's keys through its block table and runs ordinary masked
  attention. It accepts any block size, so the tests can use tiny blocks
  that fill and run out quickly. Flash-attention needs a multiple of 256
  ([phase 0](#phase-0--kernel-feasibility)).
* **Batch-first.** The model's activations are `(B, S, D)`; the dynamic
  path runs the flat row as `(1, T, D)`, and SP splits dimension 1 as in
  training.
* **No server or coordinator.** Requests come from a Python API and a
  command-line tool. DP replicas each take a fixed share of the requests
  instead of being routed by a coordinator.
* **Sampling in PyTorch only**, no FlashInfer.
* **Not in scope:** speculative decoding and multi-token prediction,
  hybrid (Mamba) models, sliding-window attention, FP8 KV caches, log
  probabilities, streaming.

## Decisions for this chapter

* **Both attention backends**: flash-attention 2.7.4's paged kernels, as
  Megatron's FA2 path, and the PyTorch reference.
* **bf16 weights.** The model is cast to bf16 for inference, as Megatron
  does. fp32 stays available for the exactness checks.
* **Checkpoints carry their config.** The trainer also saves the model
  config, the tokenizer name and the packed-sequences flag, so a
  checkpoint can be loaded with no flags.
* **Parallelism:** TP, SP, PP and DP replicas; MoE at EP = 1. CP and
  interleaved pipeline stages are refused, as in Megatron. EP > 1 is a
  later phase.
* **MoE must be dropless** at inference: a capacity factor would drop
  tokens depending on what else is in the step, so a request's output
  would depend on its neighbours.
* **Extras:** decode-only CUDA graphs, chunked prefill, prefix caching.

---

## Benchmarking

[`benchmarks/bench.py`](benchmarks/bench.py) runs a fixed set of scenarios
through an inference engine and records the timings. Every phase runs the
same scenarios on the same model, so the numbers compare directly.

### What is measured

* **The model** is random-weight, cast to bf16, with `sdpa` attention.
  The weights do not matter for speed, and generation ignores EOS, so
  every engine produces exactly the requested number of tokens and does
  the same work. Three sizes, `--model`:

  | Preset | `d_model` | Layers | Heads | `d_ff` | Parameters |
  | --- | --- | --- | --- | --- | --- |
  | `small` | 256 | 4 | 8 | 1024 | 29M (the chapter's training model) |
  | `medium` (default) | 1024 | 24 | 16 | 4096 | 405M |
  | `large` | 2048 | 24 | 16 | 8192 | ~1.3B |

  The vocabulary is GPT-2's 50,257 tokens.

* **Offline serving.** Every request of a scenario arrives at time 0.
* **Timestamps on the GPU.** Every generated token gets a CUDA event,
  recorded when the forward that follows it is launched (or at the end).
  Nothing waits on the GPU until the scenario is over, so the timing adds
  no synchronization.

Per request:

| Metric | Definition |
| --- | --- |
| **TTFT**, time to first token | From the start of the scenario to the request's first generated token. For prefill-only scenarios this is the prefill time. It includes queueing behind other requests |
| **TPOT**, time per output token | `(last token time  − first token time ) / (output length − 1)`: the decode speed a request sees |
| **E2E** | From the start to the request's last token |

Per scenario: the **makespan** (until the last token of the last
request), **output tokens/s** and **total tokens/s** (prompt and output)
over the makespan, prefill tokens/s for prefill-only scenarios, and **peak
memory** (`torch.cuda.max_memory_allocated`). Means, medians and p90s are
over requests.

Every scenario runs once to warm up, then three times. The run with the
median makespan is reported, and all three are kept in the JSON.

### Scenarios

[`benchmarks/workloads.py`](benchmarks/workloads.py). Prompts are random
token ids from a seeded generator, the same in every run.

| Scenario | Requests | Prompt | Output | Isolates |
| --- | --- | --- | --- | --- |
| `prefill_p128`, `_p512`, `_p1024`, `_p2048` | 1 | 128 … 2048 | 1 | Prefill latency against prompt length |
| `prefill_b8_p1024` | 8 | 1024 | 1 | Batched prefill throughput |
| `decode_b1`, `_b8`, `_b32` | 1, 8, 32 | 512 | 128 | Decode speed against batch size |
| `variable` | 64 | U[64, 1024] | U[32, 256] | Mixed lengths: what in-flight batching is for |
| `shared_prefix` | 64 | 512 shared + U[64, 256] own | U[32, 128] | What prefix caching is for |

The baseline can only run one fixed batch to completion, so in the last
two scenarios it takes the requests 16 at a time, in arrival order.
Engines with in-flight batching ignore that grouping.

### Running it

```bash
# All scenarios, the default medium model; writes benchmarks/results/<label>.json.
# The baseline is unpadded; from phase 1.1 the vocabulary is padded to 128 by default.
python -m benchmarks.bench --label baseline --engine baseline --make-vocab-size-divisible-by 1
python -m benchmarks.bench --label baseline_small --model small --make-vocab-size-divisible-by 1
python -m benchmarks.bench --label phase1_1

# Some scenarios only
python -m benchmarks.bench --label scratch --scenarios decode_b8 variable --repeats 1

# Compare phases: one table per metric, with ratios to the first label
python -m benchmarks.compare baseline phase3 phase4
```

On the cluster, inside the PyTorch container:

```bash
S=/lustre/fsw/portfolios/coreai/users/shanmugamr/agents-space/manual
srun --jobid <job> --overlap -N1 -n1 --container-image $S/images/pytorch-26.04.sqsh \
    --container-mounts "$S:$S" bash -c "cd $S/repos/Chapter10-Inference && python -m benchmarks.bench --label baseline"
```

Each phase adds an engine to `benchmarks.bench --engine`: `baseline` is
`generate()`; phase 3 adds a static batch on the paged cache, and phase 4
the dynamic engine.

### Traces

```bash
benchmarks/profile.sh baseline decode_b8        # <label> <scenario> [bench args]
```

runs one warmup and one captured run under `nsys profile`, and writes to
`benchmarks/traces/`:

* `<label>_<scenario>.nsys-rep`, to open in the Nsight Systems GUI. Each
  forward is an NVTX range (`forward k tokens=N` for the baseline), inside
  `static batch …` and `scenario …` ranges, with the model's own ranges
  (`layer i`, `attention`, `mlp`, …) under it;
* `<label>_<scenario>_stats.txt`: nsys's NVTX, kernel and CUDA API
  summaries;
* `<label>_<scenario>_summary.md`, from
  [`benchmarks/trace_summary.py`](benchmarks/trace_summary.py): how busy
  the GPU was, kernels and host time per step, and the kernels that take
  the most GPU time.

**GPU busy** is the union of all kernel intervals over the span from the
first kernel to the last. The rest of the span the GPU was idle, waiting
for the host to launch work. The `.nsys-rep` and `.sqlite` files are
git-ignored; the summaries are kept.

---

## Baseline: `Transformer.generate()`

The baseline engine runs the existing `generate()`, unchanged. Requests
are grouped by the scenario's static batch size; a group's prompts are
left-padded to its longest prompt and it generates its longest output
length. A padded batcher with a mask would do the same work, and the mask
would cost the fused causal kernel, so the baseline is if anything
optimistic. One H100 80GB, torch 2.12 (NGC 26.04), bf16.

### Numbers

**`medium` (405M), prefill:**

| Scenario | TTFT (ms) | Prefill tokens/s | Peak memory (GB) |
| --- | --- | --- | --- |
| `prefill_p128` | 8.5 | 15.1k | 0.80 |
| `prefill_p512` | 8.7 | 59.3k | 0.84 |
| `prefill_p1024` | 9.4 | 110k | 0.88 |
| `prefill_p2048` | 10.4 | 198k | 0.98 |
| `prefill_b8_p1024` | 28.8 | 285k | 1.57 |

**`medium`, decode** (512-token prompts, 128 output tokens):

| Scenario | TTFT (ms) | TPOT (ms) | Output tokens/s | E2E (s) | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- |
| `decode_b1` | 8.8 | 7.47 | 134 | 0.96 | 0.85 |
| `decode_b8` | 15.7 | 16.30 | 491 | 2.09 | 1.28 |
| `decode_b32` | 54.7 | 60.56 | 529 | 7.75 | 2.75 |

**`medium`, mixed lengths:**

| Scenario | Makespan (s) | Output tokens/s | TTFT mean / p90 (s) | TPOT mean (ms) | E2E p90 (s) | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- | --- |
| `variable` | 60.7 | 166 | 22.6 / 45.7 | 57.3 | 54.5 | 2.74 |
| `shared_prefix` | 22.1 | 234 | 8.3 / 16.6 | 42.9 | 20.7 | 2.15 |

**`small` (29M), the launch-bound case:**

| Scenario | TTFT (ms) | TPOT (ms) | Output tokens/s | Makespan (s) |
| --- | --- | --- | --- | --- |
| `prefill_p128` / `p512` / `p1024` / `p2048` | 2.1 / 1.9 / 2.1 / 2.9 | | | |
| `prefill_b8_p1024` | 4.9 | | | |
| `decode_b1` | 2.3 | 1.81 | 552 | 0.23 |
| `decode_b8` | 3.2 | 2.21 | 3,611 | 0.28 |
| `decode_b32` | 7.6 | 7.45 | 4,292 | 0.95 |
| `variable` | 2,763 (mean) | 7.02 | 1,361 | 7.41 |
| `shared_prefix` | 1,026 (mean) | 5.30 | 1,900 | 2.73 |

The three runs of each scenario agree to within 2% of the makespan,
except the single-forward prefill scenarios: there a single run's noise
is up to 12% on `medium` and up to 90% on `small`, so read those as
indicative. Whole runs can be off too. The first baseline run, committed
with the benchmark, had `prefill_p1024` at 11.0 ms and `prefill_p2048`
at 12.3 ms; re-run on an idle GPU, the same code gives 9.4 and 10.4 ms
every time, and those are the numbers above. Every other scenario agreed
to within 2%.

### Where the time goes

Traces on `medium` ([`benchmarks/traces/`](benchmarks/traces/)), and one
on `small`:

| Trace | Host time | GPU busy | Kernels per forward | Host time per forward | GPU time per forward |
| --- | --- | --- | --- | --- | --- |
| `prefill_p128` | 13.9 ms | 18% | 595 | 12.1 ms | 2.2 ms |
| `prefill_p1024` | 14.3 ms | 36% | 595 | 11.8 ms | 4.7 ms |
| `decode_b1` | 1.44 s | 31% | 596 | 10.9 ms | 3.5 ms |
| `decode_b8` | 2.12 s | 94% | 596 | 16.0 ms | 15.6 ms |
| `variable` | 61.4 s | 98% | 596 | 59.4 ms | 59.2 ms |
| `variable`, `small` | 7.49 s | 97% | 116 | 3.4 ms | 7.2 ms |

"Host time per forward" is the width of the `forward` NVTX range: how
long the CPU took to run the forward's Python and launch its kernels.
"GPU time" is the kernels' own run time. NVTX ranges are pushed and
popped by the CPU thread, so they measure the CPU, never the GPU.

**The profiler slows the host down.** nsys records every CUDA API call
and NVTX range, which adds to the CPU's time per forward but not to the
kernels'. The same scenarios without nsys:

| Scenario | Without nsys (benchmark) | Under nsys |
| --- | --- | --- |
| `decode_b1`, TPOT | 7.5 ms | 11.2 ms |
| `prefill_p128`, TTFT | 8.5 ms | 13.6 ms |

so host times read from a trace are about 1.5× the real ones on this
model. GPU times are not affected.

Four things stand out.

**1. Decode recomputes everything.** A decode step of `decode_b32`
pushes 32 × 512 to 32 × 639 tokens through the model, more than the
8 × 1024 of `prefill_b8_p1024`, and takes about twice as long (60.6 against
28.8 ms). TPOT therefore grows with the batch (7.5, 16.3, 60.6 ms) and
with the context, and throughput hardly grows past batch 8 (491 against
529 tokens/s). In `variable`, 18.2 million token positions go through the
model to produce 48 thousand prompt and output tokens: 376 times the
positions a KV cache would process, each token once.

**2. The LM head is the biggest single cost.** One kernel,
`cutlass_75_tensorop_bf16_s1688gemm_bf16_128x128_tn_align1`, tops nsys's
kernel summary in every trace: 24% of the GPU time of `prefill_p1024`
(1.1 ms) and 32% of `decode_b8` and `variable`. It runs once per forward,
and matching every kernel to the NVTX range that launched it (through the
CUDA API call's correlation id) puts all of it in `lm-head`. GPU time of
`decode_b8` by range:

| `lm-head` | `mlp` | `rope` | `qkv-proj` | `sdpa` | `out-proj` | other |
| --- | --- | --- | --- | --- | --- | --- |
| 32.1% | 25.3% | 22.3% | 7.5% | 4.7% | 4.3% | 3.8% |

The LM head is more than any other part, though not more than the
attention block (38.8% with its projections and RoPE) and the MLPs
together. On `small` it is 76% of `variable`. It computes logits for
every position although `generate()` keeps only the last. Its kernel is
also a slow one: an sm75 CUTLASS GEMM with alignment 1, not the Hopper
`nvjet` kernels the other GEMMs get. The cause is the odd vocabulary of
50,257: [phase 1.1](#phase-11--padding-the-vocabulary) measures it and
pads the vocabulary, which makes the LM head 8× faster. RoPE comes third, at 22%
(elementwise kernels 16%, its `cat` 6%), and the attention kernel itself
is only 4.7%.

**3. Short work is host-bound.** The CPU launches kernels
asynchronously and the GPU runs them from a queue. When the GPU finishes
a kernel before the CPU has launched the next, it waits, and the step
takes as long as the CPU needs, however little the kernels compute.

Every forward on `medium` launches 596 kernels, about 25 per layer. In
the traces each `layer i` range is about 450 µs wide, roughly 18 µs of
CPU time per kernel, of which the CUDA launch call itself is about
3.5 µs (`cudaLaunchKernel` in the CUDA API summary); the rest is Python
and PyTorch's dispatcher. That is about 11 ms per forward under nsys, and
7–8 ms without it (`decode_b1`'s 7.5 ms TPOT, `prefill_p128`'s 8.5 ms).
A forward cannot take less than that, whatever its size:
`prefill_p128` and `prefill_p512` take 8.5 and 8.7 ms. In `prefill_p128`
the GPU is busy for 2.2 of the forward's 12.1 ms (18%), in `decode_b1`
31%, in `prefill_p1024` 36%. Batched decode only looks efficient (94–98%
busy) because it recomputes so much. On `small` the floor is about
1.8 ms (`decode_b1`).

**4. Static batching waits and pads.** In `variable`, the last group of
16 starts only when the first three have finished, so the mean TTFT is
22.6 s and the p90 45.7 s, for requests that need at most 1,280 tokens.
From the `static batch` ranges of the trace, with each group's lengths:

| Group | Runs (s) | Prompts | Outputs | Real tokens / padded rectangle |
| --- | --- | --- | --- | --- |
| 0 | 0.0 – 14.7 | 145 – 938 | 33 – 256 | 11,849 / 19,104 (62%) |
| 1 | 14.7 – 30.3 | 216 – 1,012 | 44 – 254 | 12,155 / 20,256 (60%) |
| 2 | 30.3 – 46.1 | 72 – 1,018 | 44 – 256 | 12,732 / 20,384 (62%) |
| 3 | 46.1 – 61.3 | 67 – 1,014 | 33 – 248 | 11,631 / 20,192 (58%) |

A group's first tokens come when it starts, so its requests' TTFT is the
time all earlier groups took. A request that wants 33 tokens keeps its
row for the group's 256 steps, and no waiting request can have it.
Each group is padded to its longest prompt and runs to its longest
output: 61% of the padded work is real tokens in `variable`, 84% in
`shared_prefix`. And `shared_prefix` recomputes its 512 shared tokens for
every one of its 64 requests.

### What the phases should change

These are predictions from the traces, to be checked by each phase:

* **Phase 3 (paged KV cache, last-token logits)** removes the recompute: a
  decode step processes one token per request, and the LM head runs on
  one row per request. Decode will then hit the host-bound floor of
  point 3, about 8 ms per step on `medium` at every batch size up to 32,
  so `decode_b32` should approach 32 / 8 ms ≈ 4,000 tokens/s, against 529.
* **Phase 4 (in-flight batching)** admits all of `variable` at once,
  memory permitting, with no padding: TTFT should drop from tens of
  seconds to the time of one or a few prefill steps.
* **Phase 6 (CUDA graphs)** attacks the floor itself: one graph launch per
  decode step instead of 596 kernel launches.
* **Phase 7 (chunked prefill)** bounds the work of any one step, so a long
  prompt no longer stalls every decoding request for a whole prefill.
* **Phase 8 (prefix caching)** prefills the shared 512 tokens of
  `shared_prefix` once instead of 64 times.

---

## Performance by phase

`medium`, one H100. Filled in as each phase lands; ratios are against the
baseline. The full tables come from `python -m benchmarks.compare`.

| Phase | `prefill_p2048` TTFT (ms) | `decode_b1` TPOT (ms) | `decode_b32` TPOT (ms) | `decode_b32` output tok/s | `variable` makespan (s) | `variable` TTFT mean (s) | `shared_prefix` TTFT mean (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 10.4 | 7.47 | 60.56 | 529 | 60.7 | 22.6 | 8.3 |
| 1 — checkpoints, `inference_context` | 10.5 (1.02×) | 7.40 (0.99×) | 60.53 (1.00×) | 529 (1.00×) | 60.7 (1.00×) | 22.6 (1.00×) | 8.3 (1.00×) |
| 1.1 — vocabulary padded to 128 | 8.4 (0.81×) | 7.41 (0.99×) | 44.42 (0.73×) | 721 (1.36×) | 44.7 (0.74×) | 16.7 (0.74×) | 6.1 (0.73×) |
| 3 — paged attention, last-token logits | 9.2 (0.89×) | 8.62 (1.15×) | 8.46 (0.14×) | 3,672 (6.94×) | 8.7 (0.14×) | 3.3 (0.15×) | 1.7 (0.20×) |
| 4 — in-flight batching | | | | | | | |
| 6 — decode CUDA graphs | | | | | | | |
| 7 — chunked prefill | | | | | | | |
| 8 — prefix caching | | | | | | | |

Phases 1 and 2 add no speed and should leave the baseline as it is;
phase 5 gets its own multi-GPU table. From phase 1.1 on, every phase
runs with the padded vocabulary, so each later row's gain over the one
before it is that phase's own.

---

## Phase 0 — Kernel feasibility

The plan depends on flash-attention's paged-KV kernels handling every
kind of request a step can hold, through a block table whose blocks are
scattered in the pool. Before any model code,
[`tools/probe_paged_kernels.py`](tools/probe_paged_kernels.py) checked
them on an H100 (flash-attention 2.7.4.post1) against an fp32 reference
with a bottom-right aligned causal mask.

The probe fills a paged cache with random K/V, gives three requests
shuffled block ids, and runs them as one mixed step:

| Request | Keys already in the cache | New queries | What it stands for |
| --- | --- | --- | --- |
| A | 300 | 5 | A chunked prefill continuing |
| B | 0 | 40 | A fresh prefill |
| C | 700 | 1 | A decode step |

```bash
python -m tools.probe_paged_kernels
```

**Block size.** Both kernels refuse 16, 64 and 128 tokens per block:
"Paged KV cache block size must be divisible by 256". At 256 both work.

**Accuracy at block size 256** (maximum absolute error):

| Request | `flash_attn_varlen_func` vs bottom-right reference | vs top-left reference | `flash_attn_with_kvcache` |
| --- | --- | --- | --- |
| A, chunk continuing | 1.2e-3 | 3.1 | |
| B, fresh prefill | 7.7e-3 | 7.7e-3 | |
| C, decode | 4.6e-4 | 3.6 | 4.6e-4 |

* **The causal mask is bottom-right aligned**, as requests with earlier
  keys need. The top-left reference, the negative control, is wrong by 3
  or more for A and C, and agrees for B, which has no earlier keys.
* **The block table is followed**: the blocks were deliberately
  scattered, and every result matches.
* **The errors are bf16 rounding.** B's is larger because its outputs
  are: an average over 40 keys rather than hundreds.

What follows for the design:

* The flash-attention backend uses blocks of 256 tokens, as Megatron does.
* Tests that need the cache to fill and run out quickly (pausing,
  eviction, prefix sharing) use the PyTorch reference with small blocks.
  One check runs both backends at block size 256 on the same workload,
  so the reference stays tied to the kernel.
* Chapter 9 found that cuDNN's varlen attention aligns its causal mask to
  the top left, so it is not usable for chunked prefill or decode against
  a cache.

---

## Phase 1 — Checkpoints and model loading

A trained model can now be loaded for inference with no model flags, on
any number of GPUs in any TP / PP layout, whatever layout it was trained
in. The model also takes the `inference_context` argument the later
phases fill in. Nothing in training or in `generate()` changed speed.

```python
from inference.checkpoint import load_model

model, info = load_model("checkpoints/small_packed/final")  # bf16, eval, on cuda
info.metadata  # {'tokenizer_name': 'gpt2', 'vocab_size': 50258, 'eos_token_id': 50256,
               #  'packed_sequences': True, 'seq_len': 512}
```

### What changed

| File | Change |
| --- | --- |
| `train/trainer.py` | Every shard also stores `format_version` (1), the `TransformerConfig` as a dict, and the run's `metadata` |
| `train/train.py` | Fills the metadata: tokenizer name, vocabulary size, EOS id, packed-sequences flag, training sequence length |
| `inference/checkpoint.py` | New: reads a checkpoint's shards and info, builds the inference config, re-shards the weights into the current layout, casts |
| `inference/base_context.py` | New: `BaseInferenceContext`, the type the model accepts; its subclasses arrive in phases 2 and 3 |
| `model/transformer.py`, `transformer_block.py`, `attention.py` | `forward(..., inference_context=None)`, passed down to attention. With a context, `Transformer` refuses CP, packed-sequence params and an attention mask, and attention raises `NotImplementedError` until phase 3 |
| `model/attention.py` | The `math` backend's softmax runs in fp32 explicitly (see below) |
| `tools/check_checkpoint.py` | New: the logits check across layouts |

**Checkpoint format.** The trainer still writes one file per shard,
`{prefix}_pp{p}_tp{t}[_ep{e}].pt`, and now each file holds the config
and metadata. Older checkpoints (format 0) still load, but need the
config: `load_model(prefix, config=TransformerConfig(...))`. Without
one the loader refuses with a message saying so. Stripping the config
from the target model's shard and loading it that way gives logits
identical to the normal load.

**The inference config** is the saved one with the parallel sizes
replaced by the current process's, and with what only training needs
switched off: dropout 0, no expert capacity factor (inference is
dropless, so a token's experts don't depend on what else is in the
step), no compiled routing (shapes change every step). CP > 1 is
refused. `max_seq_len` can be raised past the training length because
it only sizes the RoPE tables, which are not saved. Unknown config
fields are an error rather than silently dropped.

**Re-sharding.** For every parameter of the model being built,
`load_state_into` finds where it lives in the checkpoint and cuts out
this rank's piece:

* **Pipeline stage.** Layer names are stage-local (`blocks.{i}`), so the
  target's local index plus its `layer_offset` gives the global layer,
  and global layer // layers-per-source-stage gives the source stage. The
  embedding comes from the first stage, the final norm and LM head from
  the last.
* **Expert-parallel rank.** Global expert `e` lives on source EP rank
  `e // experts_per_rank` at local index `e % experts_per_rank`, either
  `local_experts.{i}` (sequential experts) or row `i` of the stacked
  weights (grouped experts).
* **Tensor-parallel split**, read from the module type rather than from
  names: `ColumnParallelLinear` splits weight and bias along dim 0,
  `RowParallelLinear` its weight along dim 1, and `GroupedExperts` its
  fc1 weight and bias along dim 1 and fc2's weight along dim 2. The
  source TP shards are concatenated into the full tensor, then chunked
  for the target TP size.
* **Vocabulary padding.** The embedding and LM head are padded so their
  rows divide by TP. If the target layout pads further than the source,
  zero rows are added. Logits at and above `info.vocab_size` are never
  used.

The examples below load the dense test checkpoint, trained at TP 2 × PP
2 (d_model 256, 4 layers, FFN 1024), into other layouts. The trainer
wrote it as one file per shard, which the loader indexes by
`(pp, tp, ep)`. A file with no `_ep` suffix counts as EP rank 0:

```text
final_pp0_tp0.pt  final_pp0_tp1.pt  final_pp1_tp0.pt  final_pp1_tp1.pt
```

The config, step and metadata are the same in every shard, so they are
read from the first one, `(0, 0, 0)`.

**An attention weight, at TP 4.** TP rank 1 needs
`blocks.3.attn.q_proj.weight`, shape `(64, 256)`. Layer 3 is on source
stage 3 // 2 = 1 as its local layer 1, so the loader reads
`blocks.1.attn.q_proj.weight` from `final_pp1_tp0.pt` and
`final_pp1_tp1.pt`, `(128, 256)` each. It's a `ColumnParallelLinear`,
so the two are concatenated along dim 0 into the full `(256, 256)`,
chunked four ways, and rank 1 keeps rows 64 to 127. `out_proj`
(`RowParallelLinear`) goes the same way along dim 1. A layer norm is
replicated, so it is taken from the first TP shard as it is.

**A layer, at PP 4.** PP rank 2 holds one layer and has `layer_offset`
2, so its `blocks.0.mlp.fc1.weight` is global layer 2: source stage
2 // 2 = 1, local layer 0. Without the offset it would load global layer
0, from stage 0. That mistake is the `--break pp-offset` control below,
which fails.

**The vocabulary, at TP 4.** The saved config already holds the
vocabulary padded for TP 2: 50,258 (the tokenizer's 50,257 rounded up
to a multiple of 2). TP 4 pads it to a multiple of 4, 50,260. The two
`(25129, 256)` LM-head shards concatenate to 50,258 rows, two zero rows
are added, and each rank gets `(12565, 256)`. The embedding is
replicated, not split, and is padded the same way to `(50260, 256)`.
Since padding starts from the saved size, the vocabulary never shrinks.
At TP 1 it stays 50,258. These are the sizes with phase 1's padding
(`make_vocab_size_divisible_by=1`). From
[phase 1.1](#phase-11--padding-the-vocabulary) on, the loader pads to a
multiple of 128 × TP by default, which is 50,304 at TP 1 and 50,688 at
TP 4, the same way.

**Grouped experts, EP 2 to EP 1.** The MoE test checkpoint has 4
experts, 2 per EP rank, in `final_pp0_tp0_ep{0,1}.pt`. Each file's
`fc1_weight` is `(2, 1024, 256)`. At EP 1 one rank holds all four,
`(4, 1024, 256)`, and assembles it row by row:

| Target row (global expert) | Source EP rank | Source row |
| --- | --- | --- |
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 2 | 1 | 0 |
| 3 | 1 | 1 |

The stacked rows are then split across TP along the FFN dim, dim 1 for
`fc1_weight` and dim 2 for `fc2_weight`. With sequential experts the
index is in the key instead (`...experts.local_experts.1.fc1.weight`);
the loader rewrites it to the source rank's local index. Non-expert
parameters of an MoE layer, such as the router, are the same on every EP
rank and are read from EP rank 0.

The state dict is loaded with `strict=True`, so a missing or extra key
is an error, never a parameter silently left at its random
initialization. Shards are memory-mapped, so a rank reads only the
tensors it needs. For a split tensor it still builds the full tensor on
the CPU before cutting its slice, which is fine at this size. A large
model would read only the overlapping slices. Layers must divide evenly
between stages, which is also how the trainer places them.

### Checks

`tools/check_checkpoint.py` saves reference logits from the layout a
checkpoint was trained in, then loads the checkpoint in another layout
and compares:

```bash
# reference, in the trained layout
torchrun --nproc-per-node 4 -m tools.check_checkpoint checkpoints/phase1/tp2pp2/final \
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --save-reference ref.pt
# any other layout
torchrun --nproc-per-node 4 -m tools.check_checkpoint checkpoints/phase1/tp2pp2/final \
    --tensor-model-parallel-size 4 --sequence-parallel --reference ref.pt
```

It runs the model in both fp32 and bf16. **fp32 must match to a relative
maximum error of 2e-5.** That tolerance checks the weights' placement
and leaves room only for reduction order. bf16 can't be held to that,
because a different TP size changes how the matmuls round, so its error
is reported as a ratio to the bf16 error of the trained layout itself
against its fp32 logits.

**TF32 had to be turned off.** NGC containers set
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, which makes fp32 matmuls use TF32
whatever PyTorch's flags say. With it, fp32 differed by 1.3e-4 between
layouts; the checker sets it to 0 before importing torch, and the error
dropped to 3.8e-7.

Three checkpoints, each trained 20 steps (d 256, 4 layers, 8 heads, FFN
1024, sequence 128) to cover the layouts and both expert
implementations:

| Checkpoint | Trained as | Loaded as | fp32 error | bf16 error vs trained layout |
| --- | --- | --- | --- | --- |
| dense | TP 2 × PP 2 | TP 1 | 3.8e-7 | 0.98× |
| | | TP 2 | 0 | 1.00× |
| | | TP 4 | 3.8e-7 | 0.98× |
| | | TP 4 + SP | 3.8e-7 | 1.14× |
| | | PP 2 | 3.8e-7 | 0.98× |
| | | PP 4 | 3.8e-7 | 0.98× |
| | | TP 2 + SP × PP 2 | 0 | 1.00× |
| MoE, grouped experts, all-to-all | EP 2 × DP 2 | TP 1 | 3.6e-7 | 1.00× |
| | | TP 2 + SP | 3.6e-7 | 1.01× |
| | | PP 2 | 3.6e-7 | 1.00× |
| MoE, sequential experts, all-gather | TP 2 + SP | TP 1 | 3.7e-7 | 1.27× |
| | | TP 4 | 4.2e-7 | 0.78× |
| | | TP 2 × PP 2 | 0 | 1.00× |

The MoE models' bf16 error is about 7e-2, against 6e-3 for the dense
one, in every layout including the trained one. That is routing: a bf16
rounding difference flips a token's top-k choice now and then, and that
token's output changes by a whole expert. The ratios of 0.78 and 1.27 are
that effect at a different TP size; fp32, where nothing flips, matches.

**Negative controls.** `--break` loads deliberately wrong, so the check
is known to catch the mistakes it is for:

| Break | Layout | fp32 error | |
| --- | --- | --- | --- |
| `tp-order`: TP shards concatenated in reverse | TP 1, dense | 1.1 | fails |
| | TP 1, MoE sequential | 1.3 | fails |
| `pp-offset`: stage-local layer index used as global | PP 2 | 0.23 | fails |
| | PP 4 | 0.91 | fails |

The whole matrix is `tools/check_checkpoint_matrix.sh` (4 GPUs). Its
header has the commands that train the three checkpoints.

**Training still matches.** `tools/check_packed_sequences` at DP 2 gives
chapter 9's results: `math` fp32 7.0e-7 and bf16 1.00×, `sdpa` fp32
1.6e-6 and bf16 1.03×.

**The `math` attention path in pure bf16.** Training runs under
autocast. The benchmark and inference instead cast the model to bf16,
and there the `math` backend failed: the fp32 causal mask promoted the
scores to fp32, and the matmul with bf16 `v` refused the mix. The
softmax now runs in fp32 explicitly (`F.softmax(..., dtype=torch.float32)`)
and its result is cast back to `v`'s dtype. Under autocast that is the
same computation as before, which the training check above confirms.

### The target model

`checkpoints/small_packed/final` is a fixed model for later phases'
correctness checks: from phase 3 on, generation is compared against
`generate()` on it. It is git-ignored, so it is rebuilt with:

```bash
# in an environment with transformers and datasets (see below)
torchrun --standalone --nproc-per-node 2 -m train.train --packed-sequences \
    --attention-backend sdpa --seq-len 512 --num-heads 8 --batch-size 16 \
    --num-steps 3000 --log-every 250 --output-dir checkpoints/small_packed
```

It is the `small` shape (29M parameters: d 256, 4 layers, 8 heads, FFN
1024), trained with DP 2 on wikitext-2 with packed sequences. Training
loss falls from 7.54 at step 250 to 3.28 at step 3000 (perplexity 26.7).
Wikitext-2 is small, so 3000 steps are about 20 passes over it, and that
loss is training loss, not a measure of the model on new text. It writes
fluent wikitext-style English, loaded with no flags and sampled greedily:

> **The history of the city** had a large number of other groups ,
> including the United Kingdom , the United States . The government ,
> named " Iguanodon , " which were also known as the " Iguanodon "

> **In 1999 , the band** announced that the group had previously worked
> on a new edition of the film 's release , stating that it was " a lot
> of music video , not to be released " . The album was released on

Training runs in a separate environment from inference (a venv with
torch 2.15, `transformers` and `datasets`; the NGC 26.04 container,
torch 2.12, has no `transformers`). The checkpoint loads in both.

### Benchmark

Re-run against a fresh baseline from the previous commit, both on idle
GPUs at the same time:

| Scenario | Baseline | Phase 1 |
| --- | --- | --- |
| `prefill_p2048` TTFT | 10.4 ms | 10.5 ms (1.02×) |
| `decode_b1` TPOT | 7.47 ms | 7.40 ms (0.99×) |
| `decode_b32` TPOT | 60.56 ms | 60.53 ms (1.00×) |
| `variable` makespan | 60.7 s | 60.7 s (1.00×) |
| `shared_prefix` TTFT mean | 8.3 s | 8.3 s (1.00×) |

Every scenario agrees to within 2%, and peak memory is identical. The
benchmark uses the `sdpa` backend, so the softmax change doesn't run in
it. `python -m benchmarks.compare baseline phase1` gives every metric.

---

## Phase 1.1 — Padding the vocabulary

At inference the vocabulary is now padded to a multiple of 128, so the
LM head runs on the H100's own GEMM kernels. That makes the LM head 8×
faster, and every scenario with a batch about 1.36× faster. The padding
is invisible from outside: the real logits are bit-identical, and no
padding token can be sampled.

### The problem

The LM head turns each position's hidden state into one logit per
vocabulary token: `F.linear(x, W)` with `x` of `(M, d_model)` and `W` of
`(vocab, d_model)`. In the baseline traces it is the most expensive
single kernel, 32% of the GPU time of `decode_b8`, and it is the only
GEMM that does not get Hopper's `nvjet` kernels. It runs on
`cutlass_75_tensorop_bf16_s1688gemm_bf16_128x128_tn_align1`, a kernel
for an older GPU generation that loads one element at a time (`align1`).

The cause is the GPT-2 vocabulary, 50,257, an odd number. The logits are
a `(M, 50257)` matrix, so each row starts at an address that is not a
multiple of 16 bytes, and cuBLAS can only choose kernels that make no
alignment assumption. Every other GEMM in the model has round dimensions
(1024, 4096, …) and is unaffected.

Phase 3 will compute logits only for each request's last token, but that
leaves this problem in place. A decode step will still multiply
`(batch, 1024)` by `(1024, 50257)`, the biggest GEMM of the step.

### Measured

[`tools/bench_lm_head.py`](tools/bench_lm_head.py) times the LM head's
GEMM alone, at the same `d_model` (1024, `medium`) and dtype (bf16), for
four vocabulary sizes. They are the unpadded one, what TP 2 already pads
to, a multiple of 8, and a multiple of 128. It also records the kernel
cuBLAS picks:

```bash
python -m tools.bench_lm_head                 # medium
python -m tools.bench_lm_head --d-model 256   # small
```

| Rows `M` | 50,257 (µs) | 50,258 (µs) | 50,264 (µs) | 50,304 (µs) | 50,304 vs 50,257 |
| --- | --- | --- | --- | --- | --- |
| 1 | 42.3 | 42.4 | 41.0 | 41.2 | 1.03× |
| 8 | 140.0 | 49.3 | 41.6 | 41.8 | 3.35× |
| 32 | 146.0 | 50.6 | 43.4 | 43.3 | 3.37× |
| 64 | 136.1 | 54.3 | 44.9 | 44.7 | 3.04× |
| 512 | 564.6 | 208.3 | 81.0 | 82.5 | 6.84× |
| 2048 | 2,208 | 821.0 | 324.9 | 322.3 | 6.85× |
| 18432 | 19,550 | 7,203 | 3,095 | 3,004 | 6.51× |

| Vocabulary | Alignment of a logits row | Kernel cuBLAS picks (2 ≤ `M`) |
| --- | --- | --- |
| 50,257 | 1 element (odd) | `cutlass_75_…_align1`: an sm75 kernel, scalar loads |
| 50,258 | 2 elements | `cutlass_80_…_align2`: sm80, still narrow loads |
| 50,264 | 8 elements (16 bytes) | `nvjet_sm90_…`: Hopper |
| 50,304 | 128 elements | `nvjet_sm90_…`: Hopper |

* **Rows 8 to 64** are a decode step once phase 3 lands (one row per
  request). The LM head gets 3.0 to 3.4× faster.
* **512 rows or more** are a prefill, or `generate()`'s recompute. It
  gets 6.4 to 6.9× faster.
* **One row** is a matrix-vector product. cuBLAS uses a GEMV kernel at
  50,257 and `nvjet` once padded, and both are limited by reading the
  weight, so they take the same time.
* **TP's padding is not enough.** At TP 2 the vocabulary is already
  padded to 50,258, which is even but not a multiple of 8. That gets an
  sm80 kernel that is 2.4 to 2.7× slower than 50,304. The test
  checkpoints and the target model all have 50,258 rows.
* **What matters is a multiple of 8**, which 50,264 already reaches.
  128 is Megatron's default (`--make-vocab-size-divisible-by 128`) and
  keeps each TP shard aligned for any TP size. 50,304 is also slightly
  faster than 50,264 at the largest sizes.
* **`small`** (`d_model` 256) shows the same pattern: 2.9× at 32 rows,
  5.4× at 18,432.

### The fix

Pad at inference only. Training, its checkpoints and chapter 9's
comparisons are unchanged.

* `padded_vocab_size(vocab, tp, divisible_by)` (`model/config.py`) rounds
  up to a multiple of `divisible_by × TP`. Existing callers pass no third
  argument and get exactly the old result.
* `inference_config` and `load_model` take
  `make_vocab_size_divisible_by=128` and pad the vocabulary with it. The
  loader already adds zero rows when the target layout pads more than
  the checkpoint (phase 1), so nothing else in loading changed. Pass 1
  to load exactly as phase 1 did.
* `Transformer.generate()` takes `vocab_size`, the tokenizer's, and drops
  the logits above it before sampling.

Dropping them is required, not a tidy-up. A padding row of the LM head
is all zeros, so its logit is exactly 0. A real token's logit is often
negative, so under greedy decoding a padding token could win, and with
sampling it would always get some probability. The phase 3–4 sampler
will apply the same rule: only logits below `info.vocab_size` exist. The
same was already true of TP's padding, but there it was rarely more than
a row or two.

The cost is a few rows. At TP 1, 50,257 becomes 50,304: 47 rows, 0.09%
of the vocabulary. At TP 4 the multiple is 512, so phase 1's TP 4
example now pads to 50,688 instead of 50,260: 430 zero rows over the
checkpoint's 50,258, or 0.9%.

The benchmark pads as inference does: `benchmarks.bench` takes
`--make-vocab-size-divisible-by`, which defaults to 128, and records the
vocabulary size in its results. `--make-vocab-size-divisible-by 1`
reproduces the baseline.

### Checks

**The real logits do not change.** The target model,
`checkpoints/small_packed/final`, saved with 50,258 rows, was loaded
padded (50,304 rows) and unpadded on one GPU. Its logits for the 50,258
real tokens were compared on a fixed batch of 4 × 256 tokens:

| | Padded vs unpadded, real vocabulary (relative max error) |
| --- | --- |
| fp32 | 0 |
| bf16 | 0 |

The match is bit-for-bit, not just within tolerance: each logit is the
same dot product, done by a different kernel, with the same rounding.
The 46 padding logits are exactly 0, and greedy generation from
" The history of the city" gives the same 40 tokens.

**Every layout still loads.** The full checkpoint matrix
(`tools/check_checkpoint_matrix.sh`) now runs with the padding on, which
is the default. The trained layouts are padded too, so the references
were recomputed. Every line of its output is the same as in phase 1:
all 13 loads pass with the same fp32 and bf16 errors, and all four
negative controls fail with the same errors.

**The unpadded path is unchanged.** The new code with
`--make-vocab-size-divisible-by 1` (`phase1_1_unpadded`) matches the
baseline to within 2% on every scenario.

### Where the time went

`decode_b8` traced again ([`benchmarks/traces/`](benchmarks/traces/)),
GPU time by NVTX range against the baseline trace:

| Range | Baseline (ms) | Phase 1.1 (ms) | Share now |
| --- | --- | --- | --- |
| `lm-head` | 639.7 | 78.3 (8.2× faster) | 5.5% |
| `mlp` | 504.5 | 504.6 | 35.3% |
| `rope` | 444.1 | 445.3 | 31.1% |
| `qkv-proj` | 149.7 | 149.2 | 10.4% |
| `sdpa` | 94.5 | 94.2 | 6.6% |
| `out-proj` | 85.1 | 85.1 | 5.9% |
| All kernels | 1,991.7 | 1,431.4 | |

Only the LM head moved. It now runs on `nvjet_sm90` kernels, a
different tile shape for each sequence length. The largest costs are
now the MLPs and RoPE. RoPE at 31% is the next obvious target, though
not one of this chapter's phases.

### Benchmark

Against the baseline (full tables: `python -m benchmarks.compare
baseline phase1_1_unpadded phase1_1`):

| Scenario | Baseline | Phase 1.1 |
| --- | --- | --- |
| `prefill_p128` TTFT | 8.5 ms | 8.4 ms (0.98×) |
| `prefill_p2048` TTFT | 10.4 ms | 8.4 ms (0.81×) |
| `prefill_b8_p1024` TTFT | 28.8 ms | 21.1 ms (0.73×) |
| `decode_b1` TPOT | 7.47 ms | 7.41 ms (0.99×) |
| `decode_b8` TPOT | 16.30 ms | 11.95 ms (0.73×) |
| `decode_b32` TPOT | 60.56 ms | 44.42 ms (0.73×) |
| `decode_b32` output tokens/s | 529 | 721 (1.36×) |
| `variable` makespan | 60.7 s | 44.7 s (0.74×) |
| `variable` TTFT mean | 22.6 s | 16.7 s (0.74×) |
| `shared_prefix` TTFT mean | 8.3 s | 6.1 s (0.73×) |

Peak memory is unchanged everywhere.

* **Batched work is 1.36× faster** (makespan 0.73–0.74×), which is what
  the trace predicts. The LM head was 32% of the GPU time and is now
  about 4% of the old total, so the step takes 1 − 0.28 = 0.72 of the
  time.
* **Single-request prefill is about 8.4 ms at every length.** It was
  8.5 to 10.4 ms. All of the GPU work now finishes within the host's
  time to launch the forward, so these steps are host-bound
  ([point 3](#where-the-time-goes)).
* **`decode_b1` doesn't move.** It was already host-bound, with the GPU
  busy 31% of the time.

The first run of the single-request scenarios shared the node with an
nsys trace and two other benchmarks. The unpadded control was 20%
slower than the baseline there, with identical kernels, which means
CPU contention. Those six scenarios were re-run alone, and the results
files say so.

---

## Phase 2 — The block allocator and the dynamic context

Everything an engine needs to know about its requests, on the CPU, with
no model yet. The context hands out KV blocks, keeps one row per request,
lays out each step's flat token row, builds the attention metadata, and
copies all of it to the GPU in one transfer. Phase 3 makes attention read
and write the cache through it, and phase 4 drives it from an engine.

### What changed

| File | What it holds | Megatron |
| --- | --- | --- |
| `inference/config.py` | `InferenceConfig`: block size, cache budget or block count, paused budget, `max_requests`, `max_tokens`, `max_sequence_length` | `InferenceConfig` (the context's fields) |
| `inference/request.py` | `DynamicInferenceRequest`: prompt, budget, generated tokens; what to prefill after an eviction | `DynamicInferenceRequest` |
| `inference/kv_block_allocator.py` | `KVBlockAllocator`: the free-block stack, the dummy block, `paused_limit` | `contexts/kv_block_allocator.py` |
| `inference/dynamic_context.py` | `DynamicInferenceContext`: the cache, request slots, token row, admission, update, pause / resume / evict, attention metadata, the GPU view | `contexts/dynamic_context.py`, `contexts/gpu_view.py` |
| `tools/check_dynamic_context.py` | The randomized checker, below | |
| `tools/bench_context.py` | Host time of the bookkeeping per step | |

**Sizing.** One block holds K and V for `block_size_tokens` tokens in
every layer of this pipeline stage, for this rank's heads:
`2 × layers × block_size × heads / TP × d_head × dtype bytes`, 24 MiB for
`medium` in bf16 at 256 tokens. The block count is the cache budget over
that, or `num_blocks` directly. Under PP the stages take the minimum, so
every stage pauses and evicts the same requests. The pool's last block is
the dummy. `max_requests` defaults to one per usable block, rounded down
to a multiple of 4 and of TP; `max_tokens` to 16,384. The cache is
`memory_buffer: (2, layers, blocks, block_size, heads / TP, d_head)`, so
`memory_buffer[0, layer]` is the `(blocks, block_size, heads, d_head)`
key cache flash-attention takes.

**The CPU state and the GPU view.** Per-request tensors (`request_*`)
live on the CPU only. What the forward reads is laid out in one pinned
byte buffer:

* the token row: `token_to_input_ids`, `_pos_ids`, `_block_idx`,
  `_local_position_within_kv_block`, `_request_idx`,
  `_position_in_request`;
* the active requests' query lengths, cached lengths and prefill flags,
  staged so that row `i` is active request `i`;
* the last-token index of each request;
* the attention metadata: query and KV lengths, their cumulative sums,
  and the block table.

`ctx.gpu_view` has the same fields at the same offsets in a GPU buffer, so
`transfer_bookkeeping_to_gpu` is one `copy_`: about 600 KB at `medium`'s
sizes. The copy is asynchronous from pinned memory. That makes the pinned
buffer unsafe to rewrite until the copy has run, so the context records
an event and every method that writes the buffer waits on it first.
Megatron's non-async path makes the copy blocking instead.

**One step.** The engine calls the context in this order:

1. `check_availability(req)` returns three flags: a free slot, room for
   the prompt in this step's token budget, and blocks for it. A slot
   counts as free only when nothing is paused.
2. `add_request(req)` takes `ceil(prompt / block_size)` blocks, fills the
   next slot, and appends the prompt to the token row. Its tokens get
   positions `0…P−1`, block `blocks[pos // block_size]` and offset
   `pos % block_size`. Errors are split by whether waiting can help:
   - **transient:** no slot, no room in this step, or no blocks now;
   - **permanent:** the request is longer than `max_sequence_length`, its
     full length needs more blocks than the pool has, or its prompt is
     longer than `max_tokens` (phase 7's chunked prefill lifts the last).
3. `initialize_attention_state()` pads the row and builds the metadata,
   then makes the single copy.
   - A decode-only step pads to `min(max_tokens, max_requests,
     round_up_64(T))`, and every padding token is a padding request with
     no queries and no keys.
   - A mixed step pads its tokens to a multiple of 64 and its requests to
     a multiple of 4. Both multiples are also divisible by TP, for
     sequence parallelism.
   - Padding tokens write into the dummy block. Block-table entries past
     a request's blocks point at the dummy too, because the kernels read
     whole rows.
   - `max_seqlen_q` is at least 2 in a mixed step, for the `varlen`
     kernel.
4. The forward, in phase 3. `current_input_and_position_ids()` gives
   `(1, padded_T)` ids from the GPU view, and `last_token_logits(logits)`
   picks one row per request at `cumsum(query_lengths) − 1`.
5. `update_requests(mask, tokens)`, with one entry per active request in
   logit order. It does Megatron's steps in Megatron's order:
   1. prefill becomes decode;
   2. if nothing is left, release everything;
   3. the paused requests' pending tokens are put in front of the new
      ones, so tokens are indexed by slot;
   4. finished requests' blocks are released, and their slots are
      refilled from the right of the active range;
   5. active requests whose last block is full move left, into the paused
      range;
   6. resume what fits, evict what exceeds the paused budget, resume
      again;
   7. the active requests advance (`cached += query_length`,
      `query_length = 1`), and the next row gets one decode token each,
      written at the request's last block and `cached % block_size`.

   The update returns the ids of requests still paused and of requests
   evicted.

**Pause, resume, evict: the rules.**

* **When a request pauses:** a request pauses when its last block is
  full. That means the offset of its last cached token is
  `block_size − 1`, so its next token needs a new block. A paused request
  sits out the step and keeps its blocks. Its sampled token waits in
  `paused_tokens`, and its cached length is not advanced until it
  resumes.
* **Resuming:** paused requests resume from the right of the paused
  range, last in first out. A request resumes only if a block and an
  active slot are free for it, and on resuming it gets its new block,
  which becomes its last block.
* **The paused budget:** `paused_limit` blocks may stay with paused
  requests across a step. The context keeps the longest left prefix of
  the paused range that fits the budget. Every request to the right of
  that prefix must resume now or be evicted, and the context evicts the
  shortest right-most run whose released blocks let the rest resume.
* **The default budget is 0,** which means nothing stays paused across a
  step. A request that can't get a block is evicted on the spot.
  "Pausing" then only means waiting for blocks that other requests free in
  the same update.
* **Eviction:** an evicted request loses its blocks. The engine puts it at
  the front of the waiting queue, and when it is admitted again its
  prompt plus everything it has generated is prefilled. That rebuilds
  exactly the cache it lost (`DynamicInferenceRequest.prefill_tokens`).
* **Why the budget stops at `pool_size − 2`:** if every active request
  pauses, the paused requests then hold more blocks than the budget
  allows. Evicting some of them always frees a block, so at least one
  request is active after every update. The context asserts this.

**What is not here:**

* the K/V writes and attention (phase 3);
* sampling parameters per request (phase 4);
* CUDA-graph shapes (phase 6);
* chunked prefill (phase 7);
* block hashes and reference counts (phase 8);
* Megatron's paths for speculative decoding, MTP, Mamba, its async
  scheduler (which prepares step `n + 1` while step `n` runs), and KV
  offload, all out of scope.

### Same as Megatron, and different

The allocator, the slot layout, the order of `update_requests`, the
pause / resume / evict policy, the padding rules and the coalesced H2D
buffer follow Megatron step for step, down to the names. The differences:

* **Permanent overflow errors are separate from transient ones.**
  `ContextOverflowError.is_transient` is False when no amount of waiting
  helps. Without that, a request whose full length is more than the pool
  holds would be admitted, evicted and re-admitted forever.
* **The H2D copy is asynchronous, guarded by an event,** rather than
  blocking.
* **The ids `update_requests` returns as still paused exclude the evicted
  ones.** Megatron's list can contain requests it has also evicted.
* **The buffer layout is generated, not written out.** `_CoalescedBuffer`
  lays out named fields at 8-byte-aligned offsets, so the CPU and GPU
  layouts can't drift apart. Megatron keeps them in step by hand, in two
  files.
* **No sampling metadata in the buffer yet**, and the last-token indices
  are one `cumsum` over the active query lengths. That is the same
  result: decode requests have one token each and come first.

**Megatron admits nothing while a request is paused, and in this phase
that rule never changes anything.** A request is left paused only if
resume could not place it. Every paused request needs exactly one block,
so either no block is free, and a new prompt needs at least one, or every
slot is taken. Either way admission is already impossible. The rule
starts to matter in phase 8: a prompt whose blocks are all in the prefix
cache needs no new block, and could otherwise jump ahead of the paused
requests. The checker's first draft had a negative control that broke
this rule, and no seed could catch it, which is how this came to light.
That control was replaced.

### Checks

`python -m tools.check_dynamic_context [--device cuda]` plays the engine
with no model. It runs six scenarios over 100 seeds each, with requests
arriving at random steps, random prompt and output lengths, and EOS
from a hash. Two things stand in for the model:

* **A tag cache in place of the forward.** Every token of the step
  writes `(request id, position, input token)` at its `(block, offset)`,
  padding included, reading only `ctx.gpu_view`. Then every active request
  reads its whole history back through the block table and must find its
  own tags in order. That catches four kinds of bug at once:
  - a wrong or stale block id;
  - a wrong offset or input;
  - padding landing in a real block;
  - a block reused while still owned.
* **Outputs known in advance.** The sampled token is a hash of
  `(request id, length)`. Every request must produce exactly the output
  computed without the context, however often it was paused or evicted.

After every admission phase, every attention-state build and every
update, the checker also checks these invariants:

* **Blocks:** every usable block is free or owned exactly once, and the
  dummy is never owned.
* **Per request:** block counts, last block and last offset agree with
  the length. A paused request's last block is full.
* **Slot layout:** slots are `[paused | active | free]`, and active slots
  are decode first, then prefill.
* **The token row:** every token's slot, position, block, offset and input
  id agree with the per-request tensors.
* **Attention metadata:** the lengths, cumulative lengths, block table,
  padding and `max_seqlen` values are right.
* **The GPU view** is a byte-for-byte copy of the CPU buffer.
* **The paused budget:** paused requests keep at most `paused_limit`
  blocks across a step.

All held, on CPU and with the CUDA copy (identical counts):

| Scenario | Block size | Usable blocks | Paused budget | Steps | Admissions | Block crossings | Kept paused | Evictions | Peak blocks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `roomy` | 4 | 199 | 0 | 6,182 | 4,000 | 8,980 | 0 | 0 | 59 |
| `block1` | 1 | 39 | 0 | 5,741 | 3,467 | 16,181 | 0 | 467 | 39 |
| `tight` | 4 | 13 | 0 | 9,614 | 5,512 | 7,143 | 0 | 1,512 | 13 |
| `tight-retain` | 4 | 13 | 6 | 9,827 | 4,823 | 7,143 | 1,709 | 823 | 13 |
| `odd-retain` | 3 | 21 | 12 | 13,566 | 5,224 | 12,084 | 2,101 | 1,224 | 21 |
| `big-blocks` | 16 | 6 | 2 | 8,181 | 3,114 | 1,221 | 416 | 114 | 6 |

Each scenario's columns mean:

* **Admissions** count re-admissions after an eviction.
* **Block crossings** are continuing requests whose last block was full.
* **Kept paused** counts requests still paused when an update returned.
* **Peak blocks** is the most owned at once.

In `block1` every decode token needs a new block, so every request
pauses and resumes at every step. The tight scenarios run the pool dry
and evict. The `retain` scenarios keep up to five or six requests paused
across steps.

**Negative controls.** `--break NAME` plants a bug. Every one is caught
twice: by the invariants, and with `--end-to-end-only` (invariants off)
by the tag cache, the outputs or the context's own assertion alone:

| Planted bug | Caught by the invariants | Caught end to end |
| --- | --- | --- |
| `leak`: finished requests' blocks never released | blocks neither free nor owned | the pool runs dry, nothing can be active |
| `late-pause`: a full block not noticed | 4 blocks for 17 tokens | position 12 overwritten by position 16 |
| `stale-last-block`: resume adds a block but keeps writing the old one | last block ≠ the row's last | position 12 overwritten by position 16 |
| `padding-in-block-0` | padding not in the dummy | a request's block 0 holds a padding tag |
| `dummy-allocatable`: the dummy handed out | a request owns block 199, the dummy | padding overwrites a request's token |
| `tokens-not-moved`: moving a slot leaves its token | input 0 ≠ 243 | the cache holds token 0 where 243 was |
| `offset-not-advanced`: a resumed request's length not advanced | cached length off by one | 12 of 13 tokens cached |
| `no-evict`: overflow kept paused | 35 blocks kept, budget 0 | every request paused, none active |

### Host cost

There is no GPU work to benchmark yet. The engine will run this
bookkeeping before every forward, and the forward is
[host-bound](#where-the-time-goes), so the CPU time is the number that
matters. `python -m tools.bench_context` measures it on `medium`'s cache
layout with 256-token blocks, on the H100 node's CPU:

| Decode batch | `update_requests` (µs) | `initialize_attention_state` (µs) | Total (µs) |
| --- | --- | --- | --- |
| 1 | 72 | 105 | 177 |
| 8 | 71 | 105 | 176 |
| 32 | 72 | 106 | 177 |
| 64 | 68 | 100 | 168 |

| Admitted | `add_request` × N (µs) | `initialize_attention_state` (µs) |
| --- | --- | --- |
| 1 × 2,048 tokens | 99 | 154 |
| 8 × 256 tokens | 590 | 155 |
| 32 × 64 tokens | 2,251 | 157 |

* **A decode step costs about 175 µs, whatever the batch.** The profiler
  counts 103 ATen calls in `update_requests` and 162 in
  `initialize_attention_state`, including views and nested calls. That is
  about 0.7 µs per call, and the work per element is nothing. That is 2.4% of `decode_b1`'s 7.4 ms step today. It will
  matter more once CUDA graphs (phase 6) shrink the launch time.
* **Admission costs about 70 µs per request.** The profiler puts most of
  it in scalar writes into the per-request tensors (`select` and `copy_`).
  One such write costs 2.1 µs through torch and 0.06 µs through a NumPy
  view of the same memory. That fix waits until the engine's
  trace shows where the step's host time actually goes.

Phase 2 changes nothing the benchmark runs, so its row in
[Performance by phase](#performance-by-phase) stays empty.

---

## Phase 3 — Paged attention

The model now runs a dynamic-batching step. Given a
`DynamicInferenceContext`, every attention layer writes the step's keys
and values into the paged cache and attends through the block table, and
the LM head runs on one row per request. Decode stops recomputing: a
step processes one token per request. A small greedy driver,
`inference/paged_generate.py`, runs the context's step loop until phase 4
brings the engine.

### What changed

| File | What it holds | Megatron |
| --- | --- | --- |
| `inference/paged_attention.py` | `attention(ctx, layer, q, scale)`: the flash backend (decode-only and mixed steps) and the PyTorch reference | `attention.py`'s `flash_decode_and_prefill` |
| `inference/dynamic_context.py` | `append_key_value_cache`, `key_value_cache`, the per-token cache slot, the backend choice | `append_key_value_cache`, `key_value_cache` |
| `inference/config.py` | `attention_backend` (`auto`, `flash`, `torch`), `materialize_only_last_token_logits` | the same two settings |
| `model/attention.py` | `_inference_forward`: projections, RoPE at each token's position, K/V write, paged attention, out-projection | `SelfAttention.forward` with a context |
| `model/transformer.py` | positions from the context; `last_token_logits` before the final norm and LM head | `GPTModel` with `materialize_only_last_token_logits` |
| `model/transformer_block.py` | the layer's index on this stage, for the cache | `layer_number` |
| `inference/paged_generate.py` | greedy generation through the context: admit, step, update, re-queue the evicted | the engine's step loop, reduced |
| `tools/check_paged_attention.py` | the checker, below | |
| `benchmarks/bench.py` | `--engine paged_static` and `paged_static_full_logits` | |

**One layer, one step.** The input is the flat row
`(1, padded_tokens, d_model)` from `current_input_and_position_ids()`.

1. **RoPE.** `q`, `k` and `v` are viewed as `(tokens, heads, d_head)`.
   RoPE uses each token's position in its own request
   (`token_to_pos_ids`), so a decode token of a 700-token request is
   rotated by 700, next to a prompt token rotated by 3. The model computes
   `cos` and `sin` once per step with `RotaryEmbedding.at(position_ids)`,
   as phase 1 set up.
2. **The K/V write.** Every token of the padded row is written, so
   padding goes into the dummy block and needs no masking.
   `initialize_attention_state` turns each token's block and offset into
   one flat slot, `block × block_size + offset`, on the CPU, and
   `append_key_value_cache` does one `index_copy_` each for K and V
   into the layer's cache, viewed as `(blocks × block_size, heads, d_head)`.
   [The K/V write, in detail](#the-kv-write-in-detail) walks through it.
3. **Attention**, by `ctx.attention_backend`:
   - **flash, decode-only step:** `flash_attn_with_kvcache` with
     `q (requests, 1, heads, d_head)`, the cached lengths and the block
     table.
   - **flash, step with prefill:** the paged `varlen` kernel with
     cumulative query and KV lengths and the block table. Its causal mask
     is aligned bottom-right (phase 0): query `i` of a request sees keys
     `0 … kv_len − q_len + i`.
   - **torch:** for each request, gather its keys through the block
     table, then masked attention with the softmax in fp32. Any dtype and
     any block size; one launch group per request, so it is for checks.
   - **Both:** the rows past the real tokens are zeroed, so padding
     carries no NaN into the rest of the step.
4. **Out-projection** over `(1, tokens, heads × d_head)`, as before.

`auto` picks flash on CUDA in bf16 or fp16, with blocks a multiple of 256
tokens and `flash_attn` importable, and the reference otherwise. Asking
for `flash` where it cannot run is an error.

**Last-token logits.** With `materialize_only_last_token_logits` (the
default), the model picks each request's last hidden state
(`ctx.last_token_logits`) before the final norm and the LM head, after the
sequence-parallel gather when SP is on, and returns `(1, requests, vocab)`.
Without it, the LM head runs on every token and the caller picks the rows.

**The driver.** `paged_generate(model, ctx, prompts, n)` is the step loop:

1. admit requests first in, first out while they fit;
2. `initialize_attention_state`, forward, argmax over the real vocabulary
   (or forced tokens, for comparisons);
3. `update_requests`;
4. put evicted requests back at the front of the queue.

It is greedy, with no EOS and no sampling. Phase 4 replaces it with the
engine and the text-generation controller.

### The K/V write, in detail

**The cache and what a block holds.** The cache is one tensor, allocated
once:

```
memory_buffer: (2,       layers, pool_size, block_size, heads / TP, d_head)
                K or V
```

* `pool_size` is the number of blocks, the last of which is the dummy;
* `block_size` is the number of tokens per block (256 with flash).

One block id names `block_size` token slots in every layer's K and V
cache. On `medium` in bf16 that is
`2 × 24 × 256 × 16 × 64 × 2 bytes = 24 MiB`.

A block belongs to one request at a time. Offset `o` of a request's
`k`-th block holds its token `k × block_size + o`. Blocks never hold two
requests' tokens. A request's last block is usually part empty: a
300-token request holds 512 slots. That is the waste paging accepts.
When a request finishes or is evicted, its blocks go back to the free
stack, stale contents and all. Nothing reads them until a new owner has
written them, because attention reads each request only up to its length.
The dummy block takes every step's padding and belongs to no one.
Phase 8 will let several requests share full, read-only blocks of a
common prefix.

**`key_value_cache(layer)`** returns `memory_buffer[0, layer]` and
`memory_buffer[1, layer]`. Each is a `(pool_size, block_size, heads,
d_head)` view of the whole pool, with no copy. Which blocks belong to
which request is the block table's business: the kernel reads request
`i`'s key `j` at block `block_table[i, j // block_size]`, offset
`j % block_size`, and stops at the request's KV length.

**`key` and `value` are the whole step, not one request.** The forward has
no batch dimension: its input is the flat row `(1, padded_tokens,
d_model)`. That row holds decode tokens first, one per decoding request,
then prefill tokens, then padding to a multiple of 64. So the layer's
`key` and `value` are `(padded_tokens, heads / TP, d_head)`: every token
of the step, from every request, after RoPE. Each must go to its own
request's block, at its own offset.

**`token_to_kv_slot`: where each token goes.** The context knows every
token's block and offset when it builds the row:

* `add_request`: prompt token `p` goes to `blocks[p // block_size]`, at
  offset `p % block_size`.
* `update_requests`: a decode token goes to the request's last block, at
  offset `cached_length % block_size`.
* padding goes to the dummy block, at offset 0.

`initialize_attention_state` folds the two into one number per token, on
the CPU:

```python
torch.add(
    self.token_to_local_position_within_kv_block[:padded_tokens],   # offset
    self.token_to_block_idx[:padded_tokens],                        # block
    alpha=self.block_size_tokens,
    out=v.token_to_kv_slot[:padded_tokens],
)
```

`torch.add(a, b, alpha=k, out=c)` writes `a + k × b` into `c`, so this is
`slot = offset + block_size × block` for every token. It allocates
nothing: the output is the `token_to_kv_slot` field of the pinned
buffer. It goes to the GPU in the step's single H2D copy, and the layers
read `gpu_view.token_to_kv_slot`. It is computed once per step: all
layers write the same tokens to the same slots, each in its own cache.

**The flattened view.** At allocation the context also keeps

```python
self._memory_buffer_slots = self.memory_buffer.flatten(2, 3)
# (2, layers, pool_size, block_size, H, D) → (2, layers, pool_size × block_size, H, D)
```

That is the same memory with block and offset merged into one slot
index: slot `s` is block `s // block_size`, offset `s % block_size`. The
write is then one `index_copy_` per K and V, which puts row `t` of `key`
in row `slots[t]` of the layer's cache:

```python
slots = self.gpu_view.token_to_kv_slot[:n]
self._memory_buffer_slots[0, layer_number].index_copy_(0, slots, key[:n])
self._memory_buffer_slots[1, layer_number].index_copy_(0, slots, value[:n])
```

**An example.** Take 4-token blocks and a pool of 5, with block 4 the
dummy. One step has three requests:

* A is decoding position 6 and owns blocks `[3, 0]`;
* B is decoding position 3 and owns `[2]`;
* C is new, with a 3-token prompt in block `[1]`.

That is 5 tokens, padded to 8 here (the real code pads to 64):

| Row `t` | Token | Block | Offset | `token_to_kv_slot[t]` |
| --- | --- | --- | --- | --- |
| 0 | A, position 6 | 0 | 2 | 2 + 4 × 0 = 2 |
| 1 | B, position 3 | 2 | 3 | 3 + 4 × 2 = 11 |
| 2–4 | C, positions 0–2 | 1 | 0–2 | 4, 5, 6 |
| 5–7 | padding | 4 (dummy) | 0 | 16 |

`key` is `(8, H, D)`. The write puts `key[0]` in slot 2, `key[1]` in
slot 11, `key[2:5]` in slots 4–6, and all three padding rows in slot 16.
Which padding row wins is undefined, and it does not matter: the dummy is
never read.

After the write, every request's whole history is in its blocks. A's
block table row `[3, 0]` with length 7 now includes the token just
written at slot 2, so its query attends to itself, as causal attention
requires. Writing before attending also means a prompt's tokens find each
other in the cache, so prefill and decode take the same path.

**Why one flat slot, not Megatron's two indices.** Megatron writes with
`memory_buffer[0, layer, blocks, offsets] = key`, and the result is the
same. But that advanced-indexing assignment costs 19 µs of host time per
layer for K and V together. Two `index_copy_` calls on a precomputed slot
cost 9.5 µs. The forward is host-bound, so that matters: it saves
0.2 ms per step on `medium`.

### Same as Megatron, and different

The flow is Megatron's:

* the K/V write before attention, through per-token cache indices;
* `key_value_cache(layer)` handing the kernels the
  `(blocks, block_size, heads, d_head)` caches;
* `flash_attn_with_kvcache` for decode-only steps and the paged `varlen`
  kernel otherwise;
* the last-token selection before the output layer, after the SP gather.

The differences:

* **The K/V write is one `index_copy_` on a flat slot.** Megatron indexes
  the cache with `(block, offset)` pairs:
  `memory_buffer[0, layer, blocks, offsets] = key`. That advanced-indexing
  assignment costs 19 µs of host time per layer for K and V together,
  against 9.5 µs for two `index_copy_` calls. The slot is computed once
  per step on the CPU and travels in the same H2D copy as the rest.
* **The mixed-step kernel is called without its Python wrapper.**
  `flash_attn_varlen_func` in flash-attn 2.7.4 goes through an autograd
  function and a `torch.library` custom op. Measured on the 2,048-token
  prefill, that costs 38 µs of host time per call against 9 µs for
  `flash_attn_gpu.varlen_fwd`, the same kernel. Over 24 layers that is
  0.7 ms per step. The positional signature is 2.7.4's, which phase 0
  pins. The decode kernel's wrapper already calls the extension directly.
* **There is a PyTorch reference backend.** It runs in fp32 and at any
  block size, which is what makes the exact checks below possible: flash
  needs bf16 and 256-token blocks.
* **Padding rows are zeroed after attention.** Flash leaves them
  unwritten, and the reference divides by zero keys.
* **Megatron's optional fast paths are left out:**
  - **Fused RoPE.** Megatron can rotate `q` and `k` in one FlashInfer
    kernel (`use_flashinfer_fused_rope`), reading positions from the
    token row. Here RoPE is the model's own, a dozen small ops per layer,
    so the fp32 checks compare the same math as training. It is the
    largest host cost per layer, at 117 µs in the `decode_b8` trace. Phase 6's
    CUDA graphs remove that cost for decode, and a fused kernel is the
    natural next step for prefill.
  - **A Triton K/V-append kernel.** `triton_append_key_value_cache`
    writes K and V in one launch and skips padding. Here two `index_copy_`
    calls on the flat slot cost about 35 µs per layer, a difference CUDA
    graphs make negligible.
  - **FlashInfer elsewhere.** Megatron also uses FlashInfer for top-k and
    top-p sampling and for quantized MoE kernels; its attention still
    goes through flash-attn, as ours does. Phase 4 samples in plain
    PyTorch, and the chapter has no quantized MoE.
  - **MLA (multi-latent attention, DeepSeek-V2/V3).** Megatron can cache
    a compressed latent per token (`cache_mla_latent`) instead of K and V
    per head. Prefill decompresses it, and decode folds the up-projections
    into the query and output projections. That shrinks the cache several
    times, but it is a model architecture: our model is standard
    multi-head attention.

### Checks

`python -m tools.check_paged_attention` uses the trained
`checkpoints/small_packed/final`: 4 layers, `d_model` 256, 8 heads. The
reference is the cache-free forward over `prompt + tokens[:-1]`, whose
logits at positions `P − 1` onward are the ones the cache must reproduce.
For fp32 run `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`, so cuBLAS does not use
TF32.

**fp32, PyTorch backend: greedy generation, compared logit for logit.**
The error is the largest absolute logit difference over the largest
reference logit, across every generated position. Each case must give the
same tokens and an error at most 2e-5.

| Case | Block | Usable blocks | Steps | Decode-only | Kept paused | Evictions | Tokens | Relative max logit error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one request | 16 | 63 | 60 | 59 | 0 | 0 | same | 9.0e-07 |
| mixed batch, 4 slots | 16 | 255 | 75 | 71 | 0 | 0 | same | 1.1e-06 |
| tight pool | 8 | 29 | 220 | 215 | 0 | 6 | same | 1.9e-06 |
| tight pool, paused budget | 8 | 29 | 196 | 191 | 1 | 6 | same | 1.9e-06 |
| long requests | 16 | 255 | 260 | 258 | 0 | 0 | same | 1.2e-06 |
| blocks of 1 token | 1 | 119 | 46 | 44 | 0 | 2 | same | 1.5e-06 |
| full logits | 16 | 255 | 75 | 71 | 0 | 0 | same | 1.1e-06 |

* **The mixed batch** has seven prompts of 1 to 333 tokens, so a block
  boundary falls inside and at the edge of prompts, and four slots, so
  requests wait and join a batch that is already decoding.
* **The tight pools** use short prompts and long outputs, so the pool
  runs dry partway through decode. A first draft with long prompts never
  evicted, because admission simply waited for room.
* **Evicted requests come back with their prompt and output prefilled**
  and still match the reference exactly. That checks re-prefill as well
  as the cache.
* **Blocks of 1 token** make every decode step cross a block boundary.

**bf16, block size 256, flash and the reference, teacher-forced with the
fp32 run's tokens.** Errors are against the fp32 reference. Each paged
error must be within 4× of the cache-free bf16 forward's own error, and
every logit must be finite:

| Workload | Steps (decode-only) | Evictions | Cache-free bf16 | Paged, flash | Paged, PyTorch | Flash vs PyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| mixed batch, 4 slots | 75 (71) | 0 | 9.9e-03 | 1.0e-02 | 1.6e-02 | 1.2e-02 |
| long requests, 3 blocks | 512 (507) | 4 | 1.6e-02 | 1.5e-02 | 1.9e-02 | 1.6e-02 |

The paged flash path is as accurate as the cache-free bf16 forward. The
reference is a little worse, because it casts its fp32 probabilities to
bf16 before multiplying by V, as the model's `math` path does.

**Negative controls.** Each plants one bug in the fp32 mixed batch,
teacher-forced so the error is measured on the same tokens. Each must
exceed 1e-2:

| Planted bug | Relative max logit error | Caught |
| --- | --- | --- |
| positions not reset per request (the row's index used as the position) | 6.0e-01 | yes |
| top-left causal mask | 1.2e+00 | yes |
| K/V write skipped | 9.1e-01 | yes |
| block table off by one | 1.1e+00 | yes |
| padding written into a real block | 3.4e-01 | yes |

The phase 2 checker (`tools/check_dynamic_context`) still holds every
invariant with the new slot field.

### Benchmark

```bash
python -m benchmarks.bench --label phase3 --engine paged_static
python -m benchmarks.bench --label phase3_full_logits --engine paged_static_full_logits
python -m benchmarks.compare phase1_1 phase3 phase3_full_logits
```

`paged_static` keeps the baseline's static groups, so only the cache and
the last-token logits change. A group is prefilled in one step. Then each
request decodes one token per step, reading its earlier tokens from the
cache, and leaves the batch when it is done. Nothing joins until the whole
group has finished; that is phase 4's in-flight batching. The cache has 256-token
blocks, enough for the largest group at full length, and is allocated in
the warmup run. Ratios are against phase 1.1:

| Scenario | TTFT mean (ms) | TPOT mean (ms) | Output tok/s | Makespan (s) | Peak mem (GB) |
| --- | --- | --- | --- | --- | --- |
| `prefill_p128` | 9.5 (1.13×) | – | 106 | 0.009 | 0.84 |
| `prefill_p2048` | 9.2 (1.10×) | – | 109 | 0.009 | 1.21 |
| `prefill_b8_p1024` | 22.0 (1.04×) | – | 364 | 0.022 | 2.30 |
| `decode_b1` | 9–14 | 8.62 (1.16×) | 115 (0.85×) | 1.11 | 1.27 |
| `decode_b8` | 12–17 | 8.52 (0.71×) | 932 (1.40×) | 1.10 | 1.93 |
| `decode_b32` | 41.1 (1.02×) | 8.46 (0.19×) | 3,672 (5.10×) | 1.12 | 4.47 |
| `variable` | 3,316 (0.20×) | 8.49 (0.20×) | 1,159 (5.13×) | 8.71 (0.19×) | 3.45 |
| `shared_prefix` | 1,658 (0.27×) | 8.49 (0.27×) | 1,189 (3.71×) | 4.35 (0.27×) | 3.81 |

* **Decode is flat at about 8.5 ms per token from batch 1 to batch 32.**
  The baseline section predicted the host-bound floor at about 8 ms, and
  `decode_b32` reaching about 4,000 tokens/s. It reaches 3,672, against
  721 in phase 1.1 and 529 in the baseline. In the `decode_b8` trace a
  step runs 679 kernels with 2.4 ms of GPU work, against 11.2 ms in
  phase 1.1's trace. The GPU is busy 18% of the time: from here on the
  host is the limit.
* **`variable` and `shared_prefix` are 5× and 3.7× faster,** still with
  static groups. Each group now takes about 256 steps of 8.5 ms instead of
  about 256 of 42 ms, so the later groups' TTFT shrinks by the same
  factor. Phase 4 removes the groups.
* **`decode_b1` is 1.2 ms per token slower** (8.62 against 7.41 ms). With
  one request there was no recompute to remove, so only the new costs
  show:
  - the context's bookkeeping, about 0.2 ms per step (phase 2);
  - the token read back to the host every step, which leaves the GPU
    idle while the host does that bookkeeping and starts the next
    forward;
  - about 3 more kernels and 25 µs more host time per layer for the K/V
    write and the paged kernel (`attention` 382 against 358 µs a layer in
    the traces).

  Phase 6's decode CUDA graphs replace the forward's launches with one,
  and that is the fix for all three.
* **Prefill is 0.8–1.1 ms slower** (9.2 against 8.4 ms at 2,048 tokens).
  The forward's host time is 7.9 ms against 7.2 ms for the cache-free
  forward. On top of that come about 0.3 ms of `add_request` and
  `initialize_attention_state` and the readback. Prefill has no recompute
  to save, and its host floor is the same.
* **Peak memory grows by 0.4–1.7 GB.** The cache has blocks for the
  largest group at full length, 24 MiB each: 97 blocks (2.3 GB) for
  `decode_b32`, partly offset by the recompute's activations, which are
  gone. For `decode_b1` the cache is only 4 blocks (0.1 GB) of the
  0.42 GB increase; the rest is not yet accounted for.
* **TTFT of the decode scenarios moves by several milliseconds from run to
  run** (13.7 and 9.2 ms for the same `decode_b1`), so the table shows a
  range. It is one first step per request, averaged over three repeats,
  and one slow step shifts it.

**With and without last-token logits.** Running the LM head on every
token of the step changes the times by less than the noise: prefill
TTFT 9.2–9.5 against 9.2 ms, and decode TPOT the same within 0.05 ms.
The step is host-bound, and the LM head is one GEMM either way. It
changes memory:

| Scenario | Last-token logits (GB) | Full logits (GB) |
| --- | --- | --- |
| `prefill_p2048` | 1.21 | 1.36 |
| `prefill_b8_p1024` | 2.30 | 2.91 |
| `decode_b32` | 4.47 | 5.69 |
| `shared_prefix` | 3.81 | 4.62 |

The full logits of an 8 × 1,024-token prefill are
`8,192 × 50,304 × 2 bytes` = 0.8 GB, for eight rows that are used. With
larger step budgets (phase 4 packs many prompts into one step) this is
what would run out of memory first.

### Where the time went

The first version of this phase prefilled 2,048 tokens in 16.7 ms, twice
phase 1.1's 8.4 ms, with only 6.9 ms of GPU work. Timing the pieces without
the profiler found three host costs:

| Cost | Before | After |
| --- | --- | --- |
| `model.eval()` on every `paged_generate` call: it walks every module | 0.6 ms per call | only when the model is training |
| `flash_attn_varlen_func`'s wrapper | 38 µs per layer | 9 µs: `varlen_fwd` directly |
| the K/V write by `(block, offset)` advanced indexing | 19 µs per layer | 9.5 µs: one `index_copy_` on a flat slot |

The forward's host time went from 10.3 to 7.9 ms, and one call of
`paged_generate` for a 2,048-token prompt from 12.3 to 9.4 ms. Traces of
`decode_b8`, `prefill_p2048` and `variable` are in `benchmarks/traces/phase3_*`.
In them, the paged prefill uses `flash_fwd_splitkv_kernel`: flash-attn 2
runs every paged call through its split-KV kernel. At 1.5 ms it is 22% of
the prefill's GPU time.

Phase 3 row in [Performance by phase](#performance-by-phase): decode
TPOT 0.19× at batch 32, `variable` 0.14× of the baseline's makespan.

---

## Phase 4 — The engine: in-flight batching

*Planned.* `inference/text_generation_controller.py`,
`inference/dynamic_engine.py`, sampling (temperature, top-k, top-p),
termination, and `inference/generate.py`, a command-line tool that loads a
checkpoint and generates for a file of prompts.

**Check:** the engine's greedy outputs equal `generate()`'s for every
request of a mixed workload, alone and batched, and with a pool small
enough to force pausing and eviction. Same-seed sampling is reproducible.

**Benchmark:** `--engine dynamic` on every scenario.

---

## Phase 5 — Parallelism

*Planned.* TP and SP (the cache holds each rank's heads; the token row is
split over TP), PP (one forward per step through the stages, logits
broadcast from the last, the block count the minimum over stages), DP
replicas with a fixed share of the requests each, and MoE at EP = 1,
dropless.

**Check:** greedy outputs equal the single-GPU engine's in every layout.

**Benchmark:** TP 2 and 4, PP 2, DP 4, and their combinations, against
one GPU.

---

## Phase 6 — Decode CUDA graphs

*Planned.* Graphs captured at startup for decode-only steps over a list
of batch sizes; a step is padded up to the nearest one. Static addresses
for every input and the metadata.

**Check:** graphed and eager runs give the same tokens. **Benchmark:**
decode TPOT on `medium` and on `small`, where launches dominate.

---

## Phase 7 — Chunked prefill

*Planned.* A prompt longer than what the step has left is prefilled in
pieces over several steps; the partial request stays the last active slot.

**Check:** outputs equal unchunked prefill for every chunk size.
**Benchmark:** `variable` with a small token budget per step; step-time
distribution and TPOT tails.

---

## Phase 8 — Prefix caching

*Planned.* Block hashes chained over each request's prompt, reference
counts, a hash-to-block map, and eviction of unreferenced blocks, least
recently used first.

**Check:** outputs equal those without prefix caching; blocks are shared
and released correctly under the phase 2 invariant driver. **Benchmark:**
`shared_prefix`.

---

## Phase 9 — Benchmarks and documentation

*Planned.* The full comparison across phases, model sizes and parallel
layouts, with traces, and a final pass over this README.

---

## Background: chapter 9

This chapter starts from chapter 9 (packed sequences); its write-up is in
[chapter9-PackedSequences.md](chapter9-PackedSequences.md). What inference
relies on:

* **`PackedSeqParams` and varlen attention.** Chapter 9 runs several
  documents in one row with `cu_seqlens` boundaries. A step of the dynamic
  engine is the same idea with a cache behind it: requests in one row,
  separated by their boundaries.
* **`RotaryEmbedding.at(position_ids)`** rotates each token by its own
  position, which is what a flat row of requests at different positions
  needs.
* **The kernels.** Chapter 9's cuDNN varlen kernel aligns its causal mask
  to the top left, which is right for training but wrong against a cache;
  inference uses flash-attention's paged kernels
  ([phase 0](#phase-0--kernel-feasibility)).
* **Parallelism.** TP with SP, PP with `send_forward` / `recv_forward`,
  and MoE with the all-gather and all-to-all dispatchers, as in training.

Earlier write-ups still in this repository:

* [Megatron — MoE implementation](Megatron-MOE-Implementation.md)
* [Optimization 1 — segment broadcast](optimization1-SegmentBroadcast.md)
* [Optimization 2 — Triton segment-broadcast kernel](optimization2-TritonKernelSegmentBroadcast.md)
* [Optimization 3 — gradient sync](optimization3-GradientSync.md)
* [Optimization 4 — compiled routing](optimization4-CompiledRouting.md)
* [Optimization 5 — CUDA graphs](optimization5-CudaGraphs.md)
* [CLI guide](cli-guide.md)
