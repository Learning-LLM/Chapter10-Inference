"""Phase 0 probe: can flash_attn's paged-KV kernels serve dynamic inference?

Builds a paged KV cache with deliberately scattered block ids and a mixed
batch of three requests:

* A: chunked-prefill continuation (prior KV, several new queries)
* B: fresh prefill (no prior KV)
* C: decode (prior KV, one new query)

and compares ``flash_attn_varlen_func(block_table=...)`` and
``flash_attn_with_kvcache(block_table=...)`` against an fp32 reference with
bottom-right aligned causal masking (query i of a request with ``kv_len``
keys and ``q_len`` queries sees keys ``0 .. kv_len - q_len + i``). A
top-left aligned reference is reported as a negative control: it must
disagree for A and C.

Run: python -m tools.probe_paged_kernels
"""

from __future__ import annotations

import math

import torch


def reference(q, k, v, q_len, kv_len, align="bottom_right"):
    """``q`` (q_len, H, D), ``k``/``v`` (kv_len, H, D) -> (q_len, H, D) in fp32."""
    q, k, v = q.float(), k.float(), v.float()
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(q.shape[-1])
    qi = torch.arange(q_len, device=q.device)[:, None]
    ki = torch.arange(kv_len, device=q.device)[None, :]
    shift = kv_len - q_len if align == "bottom_right" else 0
    scores = scores.masked_fill(ki > qi + shift, float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)


def build_case(block_size, heads, d_head, device, dtype, gen):
    # (prior kv, new queries) per request
    requests = [(300, 5), (0, 40), (700, 1)]
    kv_lens = [p + n for p, n in requests]
    blocks_per_req = [math.ceil(n / block_size) for n in kv_lens]
    num_blocks = sum(blocks_per_req) + 3  # spare blocks, incl. a "dummy"
    perm = torch.randperm(num_blocks - 1, generator=gen).tolist()

    k_cache = torch.randn(num_blocks, block_size, heads, d_head, generator=gen).to(device, dtype)
    v_cache = torch.randn(num_blocks, block_size, heads, d_head, generator=gen).to(device, dtype)

    max_blocks = max(blocks_per_req)
    block_table = torch.full((len(requests), max_blocks), num_blocks - 1, dtype=torch.int32)
    cursor = 0
    for r, nb in enumerate(blocks_per_req):
        block_table[r, :nb] = torch.tensor(perm[cursor : cursor + nb], dtype=torch.int32)
        cursor += nb
    block_table = block_table.to(device)

    q_lens = [n for _, n in requests]
    q = torch.randn(sum(q_lens), heads, d_head, generator=gen).to(device, dtype)
    return requests, kv_lens, q_lens, q, k_cache, v_cache, block_table


def gather_kv(cache, block_row, kv_len, block_size):
    nb = math.ceil(kv_len / block_size)
    return cache[block_row[:nb].long()].reshape(-1, *cache.shape[2:])[:kv_len]


def references(q, q_lens, kv_lens, k_cache, v_cache, block_table, block_size, align):
    outs, start = [], 0
    for r, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        k = gather_kv(k_cache, block_table[r], kl, block_size)
        v = gather_kv(v_cache, block_table[r], kl, block_size)
        outs.append(reference(q[start : start + ql], k, v, ql, kl, align))
        start += ql
    return outs


def split(x, q_lens):
    return list(torch.split(x, q_lens, dim=0))


def main():
    from flash_attn import __version__ as fa_version
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    device = torch.device("cuda")
    dtype = torch.bfloat16
    heads, d_head = 8, 64
    print(f"torch {torch.__version__}  flash_attn {fa_version}  {torch.cuda.get_device_name()}")
    names = ["A chunk-cont", "B prefill", "C decode"]

    for block_size in (16, 64, 128, 256):
        gen = torch.Generator().manual_seed(block_size)
        requests, kv_lens, q_lens, q, k_cache, v_cache, block_table = build_case(
            block_size, heads, d_head, device, dtype, gen
        )
        ref_br = references(q, q_lens, kv_lens, k_cache, v_cache, block_table, block_size, "bottom_right")
        ref_tl = references(q, q_lens, kv_lens, k_cache, v_cache, block_table, block_size, "top_left")

        cu_q = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device=device)
        cu_k = torch.tensor([0] + list(torch.tensor(kv_lens).cumsum(0)), dtype=torch.int32, device=device)

        print(f"\n== block_size {block_size} ==")
        try:
            out = flash_attn_varlen_func(
                q, k_cache, v_cache,
                cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                max_seqlen_q=max(q_lens), max_seqlen_k=max(kv_lens),
                causal=True, block_table=block_table,
            )
            for name, o, rb, rt in zip(names, split(out, q_lens), ref_br, ref_tl):
                eb = (o.float() - rb).abs().max().item()
                et = (o.float() - rt).abs().max().item()
                print(f"  varlen   {name:13s} err vs bottom-right {eb:.2e}   vs top-left {et:.2e}")
        except Exception as exc:  # noqa: BLE001
            print(f"  varlen   FAILED: {type(exc).__name__}: {str(exc).splitlines()[0]}")

        # Decode-only path: just request C, one query per request.
        try:
            c = 2
            q_dec = q[sum(q_lens[:c]) :].unsqueeze(1)  # (B=1, 1, H, D)
            out = flash_attn_with_kvcache(
                q_dec, k_cache, v_cache,
                cache_seqlens=torch.tensor([kv_lens[c]], dtype=torch.int32, device=device),
                block_table=block_table[c : c + 1],
                causal=True,
            )
            eb = (out[0].float() - ref_br[c]).abs().max().item()
            print(f"  kvcache  {names[c]:13s} err vs reference    {eb:.2e}")
        except Exception as exc:  # noqa: BLE001
            print(f"  kvcache  FAILED: {type(exc).__name__}: {str(exc).splitlines()[0]}")

    # Scale of bf16 noise for comparison: reference on bf16-rounded vs fp32 output.
    print("\n(bf16 output rounding alone is ~4e-3 at |out|~1)")


if __name__ == "__main__":
    main()
