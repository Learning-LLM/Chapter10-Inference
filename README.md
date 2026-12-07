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
| [1](#phase-1--checkpoints-and-model-loading) | Checkpoints that carry their config; a loader that rebuilds and casts the model; an `inference_context` argument through the model | nothing (checked) | planned |
| [2](#phase-2--the-block-allocator-and-the-dynamic-context) | The KV block allocator and the dynamic context's bookkeeping: request slots, per-token metadata, pause / resume / evict | nothing (CPU only) | planned |
| [3](#phase-3--paged-attention) | Paged attention: write K/V into the cache, attend with flash-attention or a PyTorch reference; last-token logits | decode TPOT, throughput | planned |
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
in, first out when blocks free up. If paused requests hold more blocks
than the pool can spare, the newest are **evicted**: their blocks are
released, and they go back to the waiting queue to be prefilled again
from their prompt plus what they have generated.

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
# All scenarios, the default medium model; writes benchmarks/results/<label>.json
python -m benchmarks.bench --label baseline --engine baseline
python -m benchmarks.bench --label baseline_small --model small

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
| `prefill_p512` | 8.5 | 59.9k | 0.84 |
| `prefill_p1024` | 11.0 | 92.8k | 0.89 |
| `prefill_p2048` | 12.3 | 167k | 0.98 |
| `prefill_b8_p1024` | 28.9 | 283k | 1.57 |

**`medium`, decode** (512-token prompts, 128 output tokens):

| Scenario | TTFT (ms) | TPOT (ms) | Output tokens/s | E2E (s) | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- |
| `decode_b1` | 8.8 | 7.32 | 136 | 0.94 | 0.85 |
| `decode_b8` | 15.9 | 16.33 | 490 | 2.09 | 1.28 |
| `decode_b32` | 54.4 | 60.68 | 528 | 7.76 | 2.75 |

**`medium`, mixed lengths:**

| Scenario | Makespan (s) | Output tokens/s | TTFT mean / p90 (s) | TPOT mean (ms) | E2E p90 (s) | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- | --- |
| `variable` | 60.7 | 166 | 22.6 / 45.7 | 57.4 | 54.6 | 2.74 |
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
except the prefill scenarios that take about 2 ms: there a single run's
noise is up to 12% on `medium` and up to 90% on `small`, so read those as
indicative.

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
| `decode_b1`, TPOT | 7.3 ms | 11.2 ms |
| `prefill_p128`, TTFT | 8.5 ms | 13.6 ms |

so host times read from a trace are about 1.5× the real ones on this
model. GPU times are not affected.

Four things stand out.

**1. Decode recomputes everything.** A decode step of `decode_b32`
pushes 32 × 512 to 32 × 639 tokens through the model, more than the
8 × 1024 of `prefill_b8_p1024`, and takes about twice as long (60.7 against
28.9 ms). TPOT therefore grows with the batch (7.3, 16.3, 60.7 ms) and
with the context, and throughput hardly grows past batch 8 (490 against
528 tokens/s). In `variable`, 18.2 million token positions go through the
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
`nvjet` kernels the other GEMMs get. The likely cause is the odd
vocabulary of 50,257, which leaves the weight's rows unaligned; that is
inferred from the kernel name, not yet measured. RoPE comes third, at 22%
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
7–8 ms without it (`decode_b1`'s 7.3 ms TPOT, `prefill_p128`'s 8.5 ms).
A forward cannot take less than that, whatever its size:
`prefill_p128` and `prefill_p512` both take 8.5 ms. In `prefill_p128`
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
  so `decode_b32` should approach 32 / 8 ms ≈ 4,000 tokens/s, against 528.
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
| Baseline | 12.3 | 7.32 | 60.68 | 528 | 60.7 | 22.6 | 8.3 |
| 3 — paged attention | | | | | | | |
| 4 — in-flight batching | | | | | | | |
| 6 — decode CUDA graphs | | | | | | | |
| 7 — chunked prefill | | | | | | | |
| 8 — prefix caching | | | | | | | |

Phases 1 and 2 add no speed and should leave the baseline as it is;
phase 5 gets its own multi-GPU table.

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

*Planned.*

* `train/trainer.py`'s checkpoints also store the model config, the
  tokenizer name and the packed-sequences flag. Older checkpoints load with
  the config given on the command line.
* `inference/checkpoint.py` rebuilds the model from a checkpoint for any
  TP and PP layout the shards were saved with, and casts it to bf16.
* `Transformer`, `TransformerBlock` and `MultiHeadAttention` take an
  `inference_context=None` argument. Without it every path is chapter 9's,
  unchanged.
* A small model trained on wikitext, kept as a fixed target for the
  correctness checks.

**Check:** a checkpoint loads with no model flags and gives the same
logits as the model that saved it; the training checkers still pass. The
baseline benchmark is re-run to confirm nothing moved.

---

## Phase 2 — The block allocator and the dynamic context

*Planned.* `inference/kv_block_allocator.py` and the bookkeeping half of
`inference/dynamic_context.py`: the KV memory buffer and its dummy block,
request slots, the per-token tensors, admission against the token,
request and block budgets, and pause, resume and evict, all on the CPU
with one copy to the GPU per step.

**Check:** a randomized driver adds, steps and finishes requests against a
tiny pool and checks invariants after every step: every block is free or
owned by exactly one request, block counts match the lengths, the slots
are `[paused | active | free]`, and the per-token tensors agree with the
per-request ones. No GPU work changes, so there is no benchmark.

---

## Phase 3 — Paged attention

*Planned.* `inference/paged_attention.py`: each attention layer writes the
step's K/V into the cache, then attends through the block table, with
flash-attention (`varlen` for mixed steps, `with_kvcache` for decode-only
ones) or the PyTorch reference. RoPE at each token's position; logits for
the last token of each request only.

**Check:** greedy generation through the cache against `generate()` in
fp32, token for token and logit for logit, for one request, a batch of
mixed lengths, and a pool small enough to force pausing and eviction. bf16
errors against the fp32 reference. Negative controls: positions not
reset per request, a top-left causal mask, the K/V write skipped, the
block table off by one, padding written into a real block.

**Benchmark:** a static batch on the paged cache (`--engine paged_static`),
with and without last-token logits, so the cache and the LM head show
separately.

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
