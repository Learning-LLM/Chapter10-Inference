#!/usr/bin/env bash
# Nsight Systems trace of one benchmark scenario.
#
#   benchmarks/profile.sh <label> <scenario> [extra benchmarks.bench args]
#   benchmarks/profile.sh baseline decode_b8
#
# Writes benchmarks/traces/<label>_<scenario>.nsys-rep (open it in the
# Nsight Systems GUI), <label>_<scenario>_stats.txt (nsys's NVTX, kernel
# and CUDA API summaries) and <label>_<scenario>_summary.md (GPU busy time,
# kernels and host time per step: benchmarks/trace_summary.py).
# Only the first measured run is captured; the warmup run is not.
set -euo pipefail

label=$1
scenario=$2
shift 2

cd "$(dirname "$0")/.."
mkdir -p benchmarks/traces
out=benchmarks/traces/${label}_${scenario}

nsys profile -o "$out" --force-overwrite true \
    --trace cuda,nvtx,osrt --sample none --cpuctxsw none \
    --capture-range cudaProfilerApi --capture-range-end stop \
    python -m benchmarks.bench --label "$label" --scenarios "$scenario" \
    --repeats 1 --profile "$@"

nsys stats --force-export true --report nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum \
    --format table "$out.nsys-rep" > "${out}_stats.txt"
python -m benchmarks.trace_summary "$out.sqlite" > "${out}_summary.md"
cat "${out}_summary.md"
echo "wrote $out.nsys-rep, ${out}_stats.txt and ${out}_summary.md"
