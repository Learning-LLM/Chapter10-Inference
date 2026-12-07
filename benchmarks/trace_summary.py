"""Summarize an nsys trace of one benchmark scenario.

    python -m benchmarks.trace_summary benchmarks/traces/baseline_decode_b8.sqlite

Reads the SQLite export ``benchmarks/profile.sh`` makes and prints:

* **host time**, the ``scenario`` NVTX range: how long the CPU took to
  issue the whole scenario;
* **GPU span**, from the first kernel's start to the last kernel's end;
* **GPU busy**, the union of all kernel intervals, and its share of the
  span. The rest of the span the GPU sat idle, waiting for launches;
* the kernel count, per engine step (an NVTX range named ``forward …`` or
  ``step …``), and the mean host time of a step;
* the kernels that take the most GPU time.
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import defaultdict


def _ranges(conn: sqlite3.Connection) -> list[tuple[str, int, int]]:
    rows = conn.execute(
        "SELECT COALESCE(e.text, s.value), e.start, e.end FROM NVTX_EVENTS e "
        "LEFT JOIN StringIds s ON e.textId = s.id WHERE e.end IS NOT NULL"
    ).fetchall()
    return [(name or "", start, end) for name, start, end in rows]


def _union(intervals: list[tuple[int, int]]) -> int:
    busy, current_start, current_end = 0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                busy += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        busy += current_end - current_start
    return busy


def summarize(path: str, top: int = 8) -> str:
    conn = sqlite3.connect(path)
    ranges = _ranges(conn)
    kernels = conn.execute(
        "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON k.shortName = s.id"
    ).fetchall()
    scenario = [r for r in ranges if r[0].startswith("scenario ")]
    steps = [r for r in ranges if r[0].startswith(("forward ", "step "))]

    span = max(k[1] for k in kernels) - min(k[0] for k in kernels)
    busy = _union([(k[0], k[1]) for k in kernels])
    by_name: dict[str, int] = defaultdict(int)
    for start, end, name in kernels:
        by_name[name] += end - start
    kernel_total = sum(by_name.values())

    ms = 1e6
    lines = [f"Trace `{path}`", ""]
    lines.append("| Measure | Value |")
    lines.append("| --- | --- |")
    if scenario:
        name, start, end = scenario[0]
        lines.append(f"| Host time (`{name}`) | {(end - start) / ms:.2f} ms |")
    lines.append(f"| GPU span | {span / ms:.2f} ms |")
    lines.append(f"| GPU busy | {busy / ms:.2f} ms ({100 * busy / span:.1f}% of the span) |")
    lines.append(f"| Kernels | {len(kernels):,} |")
    if steps:
        host = sum(e - s for _, s, e in steps) / len(steps)
        lines.append(f"| Steps | {len(steps):,} |")
        lines.append(f"| Kernels per step | {len(kernels) / len(steps):.1f} |")
        lines.append(f"| Host time per step (mean) | {host / ms:.3f} ms |")
        lines.append(f"| GPU busy per step (mean) | {busy / len(steps) / ms:.3f} ms |")
    lines += ["", "| Kernel | GPU time (ms) | Share |", "| --- | --- | --- |"]
    for name, total in sorted(by_name.items(), key=lambda kv: -kv[1])[:top]:
        lines.append(f"| `{name[:70]}` | {total / ms:.2f} | {100 * total / kernel_total:.1f}% |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sqlite")
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    print(summarize(args.sqlite, args.top))


if __name__ == "__main__":
    main()
