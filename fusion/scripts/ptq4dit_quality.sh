#!/usr/bin/env bash
# Image quality of the PTQ4DiT-calibrated model on the INT8 kernels: generation with the full-benchmark
# protocol (batch 32, 50 DDPM steps, CFG 1.5, seed 1, pinned sd-vae-ft-ema) and the ADM evaluator.
#   bash scripts/ptq4dit_quality.sh <gpu-tag> <images> <export.pt> [fp32|fp16 residual]
# Output: /content/ptq4dit_quality (run.log, gen/ptq4dit/manifest.json, gen/quality/comparison.*, pkg.tgz, DONE).
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=${1:?gpu tag}
NS=${2:?images}
EXPORT=${3:?export.pt from ptq4dit_verify}
RESID=${4:-fp32}
ASSETS=/content/dit_pretrained_eval/assets
CK=$ASSETS/pretrained_models/DiT-XL-2-256x256.pt
DIT=$ASSETS/DiT
VAE=f04b2c4b98319346dad8c65879f680b1997b204a
OUT=${PTQ4DIT_QOUT:-/content/ptq4dit_quality}
GEN=$OUT/gen
mkdir -p "$GEN"
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 CUTLASS_DIR=${CUTLASS_DIR:-/content/cutlass}
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
LOG=$OUT/run.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }

say "start gpu=$GPU images=$NS export=$EXPORT resid=$RESID"
python3 -u -m fc1bench.generate --dit-repo "$DIT" --checkpoint "$CK" --output "$GEN" --label ptq4dit \
  --mode ptq4dit --export "$EXPORT" --resid "$RESID" --image-size 256 --batch-size 32 --steps 50 --cfg 1.5 \
  --seed 1 --vae-revision "$VAE" --num-samples "$NS" > "$OUT/generate.log" 2>&1
say "generate exit $?"

python3 scripts/setup_pretrained.py --assets "$ASSETS" --image-size 256 > "$OUT/quality_setup.log" 2>&1
ADMPY=/content/adm-env/bin/python
[ -x "$ADMPY" ] || uv venv -q --python 3.11 /content/adm-env >> "$OUT/quality_setup.log" 2>&1
uv pip install -q --python "$ADMPY" "tensorflow[and-cuda]==2.15.1" numpy==1.23.5 scipy==1.11.4 requests==2.32.4 \
    tqdm==4.67.1 >> "$OUT/quality_setup.log" 2>&1 \
  || uv pip install -q --python "$ADMPY" tensorflow==2.15.1 numpy==1.23.5 scipy==1.11.4 requests==2.32.4 \
    tqdm==4.67.1 >> "$OUT/quality_setup.log" 2>&1
SMALL=""
[ "$NS" -lt 10000 ] && SMALL="--allow-small-sample"
"$ADMPY" -m fc1bench.image_quality --output "$GEN" --adm-repo "$ASSETS/guided-diffusion" \
  --reference "$ASSETS/references/VIRTUAL_imagenet256_labeled.npz" --modes ptq4dit --no-fp32-baseline $SMALL \
  > "$OUT/quality.log" 2>&1
say "quality exit $?"

grep -av "Warning\|warnings.warn" "$OUT/generate.log" | tail -40 > "$OUT/generate_tail.log"
(cd "$OUT" && tar -czf pkg.tgz run.log generate_tail.log quality.log gen/ptq4dit/manifest.json \
  gen/ptq4dit/preview_*.png gen/quality/comparison.json gen/quality/comparison.csv gen/quality/comparison.md 2>/dev/null)
echo "DONE $(date +%s)" > "$OUT/DONE"
say "done"
