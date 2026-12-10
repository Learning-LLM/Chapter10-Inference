"""Compare benchmark results across phases, as markdown tables.

    python -m benchmarks.compare baseline phase3 phase4

One table per metric: a row per scenario, a column per label, and every
column after the first shows its change against the first label.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"

METRICS = {
    "makespan_s": ("Makespan (s)", "{:.3f}", False),
    "output_tok_per_s": ("Output tokens/s", "{:,.0f}", True),
    "total_tok_per_s": ("Total tokens/s", "{:,.0f}", True),
    "ttft_ms_mean": ("TTFT mean (ms)", "{:.1f}", False),
    "ttft_ms_p90": ("TTFT p90 (ms)", "{:.1f}", False),
    "tpot_ms_mean": ("TPOT mean (ms)", "{:.2f}", False),
    "e2e_ms_p90": ("E2E p90 (ms)", "{:.1f}", False),
    "peak_memory_gb": ("Peak memory (GB)", "{:.2f}", False),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--metrics", nargs="+", default=list(METRICS), choices=list(METRICS))
    args = parser.parse_args()

    records = [json.loads((RESULTS_DIR / f"{label}.json").read_text()) for label in args.labels]
    scenarios = list(records[0]["results"])
    for metric in args.metrics:
        title, fmt, higher_is_better = METRICS[metric]
        print(f"\n**{title}**\n")
        print("| Scenario | " + " | ".join(f"`{l}`" for l in args.labels) + " |")
        print("| --- |" + " --- |" * len(args.labels))
        for name in scenarios:
            cells = []
            base = records[0]["results"].get(name, {}).get("summary", {}).get(metric)
            for record in records:
                value = record["results"].get(name, {}).get("summary", {}).get(metric)
                if value is None:
                    cells.append("–")
                    continue
                cell = fmt.format(value)
                if record is not records[0] and base:
                    ratio = value / base
                    cell += f" ({ratio:.2f}×)"
                cells.append(cell)
            print(f"| `{name}` | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
