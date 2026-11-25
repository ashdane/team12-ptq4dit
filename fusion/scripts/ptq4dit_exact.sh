#!/usr/bin/env bash
# PTQ4DiT W8A8 (DiT-XL/2, ImageNet 256, 50 steps) calibrated by the official code and executed with the
# INT8 kernels, with the equivalence checks of fc1bench.ptq4dit_verify.
#   bash scripts/ptq4dit_exact.sh <gpu-tag> [cali_iters]
# cali_iters is quant_sample.py's reconstruction length per block (official default 20000).
# Output: /content/ptq4dit (run.log, logs, verify/report.json + summary.md, pkg.tgz).
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=${1:?gpu tag}
ITERS=${2:-20000}
ASSETS=/content/dit_pretrained_eval/assets
CK=$ASSETS/pretrained_models/DiT-XL-2-256x256.pt
DIT=$ASSETS/DiT
OFFICIAL=${PTQ4DIT_REPO:-$(cd .. && pwd)/external/PTQ4DiT-main}
OUT=${PTQ4DIT_OUT:-/content/ptq4dit}
mkdir -p "$OUT"
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 CUTLASS_DIR=${CUTLASS_DIR:-/content/cutlass} PTQ4DIT_REPO=$OFFICIAL
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
LOG=$OUT/run.log
CAL=$OUT/calib/imagenet_DiT-256_classes0-15_50steps_allst.pt
say() { echo "[$(date +%T)] $*" >> "$LOG"; }

say "start gpu=$GPU cali_iters=$ITERS official=$OFFICIAL"
python3 tests/test_ptq4dit_kernels.py > "$OUT/test_ptq4dit_kernels.log" 2>&1
say "kernel tests exit $?"

if [ ! -f "$CAL" ]; then
  python3 -m fc1bench.ptq4dit_verify calib-data --ckpt "$CK" --out "$CAL" > "$OUT/calib.log" 2>&1
  say "calibration data exit $?"
fi

CKPT=$(ls -t "$OUT"/official/*/ckpt.pth 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then
  # README W8A8 256 command; only --cali_iters is set explicitly (default 20000)
  (cd "$OFFICIAL" && python3 quant_sample.py --model DiT-XL/2 --image-size 256 --ckpt "$CK" \
    --num-sampling-steps 50 --weight_bit 8 --act_bit 8 --cali_st 25 --cali_n 64 --cali_batch_size 32 --sm_abit 8 \
    --cali_data_path "$CAL" --outdir "$OUT/official" --cfg-scale 1.5 --seed 1 --ptq --recon \
    --cali_iters "$ITERS") > "$OUT/official_recon.log" 2>&1
  say "official calibration + reconstruction exit $?"
  CKPT=$(ls -t "$OUT"/official/*/ckpt.pth 2>/dev/null | head -1)
fi
say "checkpoint $CKPT"

python3 -m fc1bench.ptq4dit_verify verify --ckpt "$CK" --calib "$CAL" --resume "$CKPT" --out "$OUT/verify" \
  --batches 4 8 16 32 > "$OUT/verify.log" 2>&1
say "verify exit $?"

# FP16 and v4 / v4c latency on the same GPU for comparison
python3 -u -m fc1bench.latency_bench --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/baseline_latency" \
  --modes fp16 int8 --batches 4 8 16 32 --warmup 10 --repeats 50 --no-fp32-reference \
  --scaffolds sdpa_graph_pure16_compile_v4 sdpa_graph_pure16_compile_v4c > "$OUT/baseline_latency.log" 2>&1
say "baseline latency exit $?"

(cd "$OUT" && tar -czf pkg.tgz run.log *.log verify/report.json verify/summary.md verify/sampling_grid.png \
  baseline_latency/summary.csv official/*/run.log 2>/dev/null)
echo "DONE $(date +%s)" > "$OUT/DONE"
say "done"
