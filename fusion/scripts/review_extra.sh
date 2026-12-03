#!/usr/bin/env bash
# Follow-up W4A8 runs added after the first results (64-column groups, with INT8 adaLN), same protocols:
#   bash scripts/review_extra.sh <gpu-tag> <with-quality: yes|no>
# paired PSNR (needs gptq/w4_g64.pt), extra latency (W4A8 g64 variants), memory, and with "yes" the
# 10,000-image seed-1 generation + ADM metrics of W4A8 GPTQ g64 + INT8 adaLN (into gen_s1w4g64).
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=${1:?gpu tag}
QUAL=${2:-no}
ASSETS=/content/dit_pretrained_eval/assets
CK=$ASSETS/pretrained_models/DiT-XL-2-256x256.pt
DIT=$ASSETS/DiT
OUT=${REVIEW_OUT:-/content/review}
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 CUTLASS_DIR=${CUTLASS_DIR:-/content/cutlass}
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
LOG=$OUT/run.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
stage_ok() { grep -q "^$1 " "$OUT/STAGES" 2>/dev/null; }
done_stage() { (cd "$OUT" && tar -czf "$OUT/pkg/$1.tgz" $2 2>/dev/null); echo "$1 $(date +%s)" >> "$OUT/STAGES"; say "stage $1 done"; }
quiet() { grep -av "Warning\|warnings.warn\|UserWarning\|FutureWarning" "$1" > "$2"; }

if [ -f "$OUT/gptq/w4_g64.pt" ] && ! stage_ok paired_extra; then
  say "paired extra (W4A8 g64 + INT8 adaLN)"
  python3 -u -m fc1bench.paired --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/paired/paired.json" \
    --ref "$OUT/paired/fp32_reference_16.pt" --configs "w4g64_gptq_a8,w4a8,sdpa_pure16_w4_g64_a8,$OUT/gptq/w4_g64.pt" \
    > "$OUT/paired_extra_raw.log" 2>&1
  say "paired extra exit $?"
  quiet "$OUT/paired_extra_raw.log" "$OUT/paired/paired_extra.log"
  done_stage paired_extra "paired/paired.json paired/paired_extra.log"
fi

if ! stage_ok latency_extra; then
  say "latency extra (W4A8 g64 variants)"
  python3 -u -m fc1bench.latency_bench --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/latency_extra" \
    --modes fp16 w4a8 --batches 4 8 16 32 --warmup 10 --repeats 50 \
    --scaffolds sdpa_graph_pure16_compile_w4_g64 sdpa_graph_pure16_compile_w4_g64_a8 > "$OUT/latency_extra_raw.log" 2>&1
  say "latency extra exit $?"
  quiet "$OUT/latency_extra_raw.log" "$OUT/latency_extra/latency.log"
  done_stage latency_extra "latency_extra/summary.csv latency_extra/results.json latency_extra/latency.log"
fi

if ! stage_ok memory_extra; then
  say "memory extra"
  python3 -u -m fc1bench.memory_report --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/memory/memory.json" \
    --batches 4 32 --configs w4_g64,w4a8,sdpa_graph_pure16_compile_w4_g64 w4_g64_a8,w4a8,sdpa_graph_pure16_compile_w4_g64_a8 \
    > "$OUT/memory_extra_raw.log" 2>&1
  say "memory extra exit $?"
  done_stage memory_extra "memory/memory.json"
fi

if [ "$QUAL" = yes ]; then
  bash scripts/review_experiments.sh "$GPU" gen:1:10000:w4g64_gptq_a8:gen_s1w4g64 \
    quality:1:w4g64_gptq_a8:w4g64_gptq_a8:gen_s1w4g64
fi
say "review_extra done"
