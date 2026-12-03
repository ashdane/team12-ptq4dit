#!/usr/bin/env bash
# Reviewer experiments on one Colab GPU VM (resumable; every finished stage is packed into pkg/<stage>.tgz).
#   bash scripts/review_experiments.sh <gpu-tag: a100|l4> <stage> [<stage> ...]
#
# Stages (results under $REVIEW_OUT, default /content/review):
#   env          GPU / software record
#   tests        kernel unit tests (new W4A8 / adaLN tests and the existing GEMM / fused-op tests)
#   gptq         GPTQ group-wise W4 weights (FP16 and integer group scales, 128 columns per group)
#   paired       paired 16-image accuracy vs FP32 (latent rel-L2, decoded PSNR) of every variant
#   latency      CUDA-graph / torch.compile ablation for FP16, v4 and v4c, plus W4A8 and INT8-adaLN
#                variants, batches 4/8/16/32, with full 50-step sampling time at batches 4 and 32
#   memory       resident weights by category and step peak per variant (batches 4 and 32)
#   frameworks   torchao W8A8 and TensorRT FP16 / INT8 / INT8+SmoothQuant on the same CFG step
#   latency_b1   batch 1 (CFG model batch 2): the same CUDA-graph / compile ablation, INT8-adaLN and W4A8
#                (RTN weights; GPTQ weights run the same kernels) step latency, and full 50-step sampling time
#   memory_b1    resident weights and step peak at batch 1
#   frameworks_b1  torchao W8A8 and TensorRT FP16 / INT8 step latency at batch 1 (no PSNR: the quantizers are
#                per token or static, so outputs do not depend on the batch size)
#   gen:<seed>:<images>:<label>[,<label>...]   matched-seed generation per variant (batch 32, 50 DDPM steps,
#                                              CFG 1.5, sd-vae-ft-ema) into gen_s<seed>/<label>
#   quality:<seed>:<baseline>:<label>[,...]    ADM evaluator (FID, sFID, IS, Precision, Recall) on gen_s<seed>
#   (gen and quality take an optional 5th field: the output directory name instead of gen_s<seed>)
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=${1:?gpu tag (a100|l4)}
shift
ASSETS=/content/dit_pretrained_eval/assets
CK=$ASSETS/pretrained_models/DiT-XL-2-256x256.pt
DIT=$ASSETS/DiT
VAE=f04b2c4b98319346dad8c65879f680b1997b204a
OUT=${REVIEW_OUT:-/content/review}
PKG=$OUT/pkg
mkdir -p "$PKG"
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 CUTLASS_DIR=${CUTLASS_DIR:-/content/cutlass}
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
LOG=$OUT/run.log
GPTQ=$OUT/gptq
REF=$OUT/paired/fp32_reference_16.pt

say() { echo "[$(date +%T)] $*" >> "$LOG"; }
stage_ok() { grep -q "^$1 " "$OUT/STAGES" 2>/dev/null; }
# done_stage <name> "<paths or globs relative to $OUT>"
done_stage() {
  (cd "$OUT" && tar -czf "$PKG/$1.tgz" $2 2>/dev/null)
  echo "$1 $(date +%s)" >> "$OUT/STAGES"
  say "stage $1 done"
}
quiet() { grep -av "Warning\|warnings.warn\|UserWarning\|FutureWarning" "$1" > "$2"; }

variant_args() {
  case $1 in
    fp32) echo "--mode fp32 --scaffold sdpa_graph_compile --tf32" ;;
    fp16) echo "--mode fp16 --scaffold sdpa_graph_pure16_compile" ;;
    int8_v3) echo "--mode int8 --scaffold sdpa_graph_pure16_compile_v3" ;;
    int8_v4) echo "--mode int8 --scaffold sdpa_graph_pure16_compile_v4" ;;
    int8_v4c) echo "--mode int8 --scaffold sdpa_graph_pure16_compile_v4c" ;;
    int8_v4_a8) echo "--mode int8 --scaffold sdpa_graph_pure16_compile_v4_a8" ;;
    w4_rtn) echo "--mode w4a8 --scaffold sdpa_graph_pure16_compile_w4" ;;
    w4_gptq) echo "--mode w4a8 --scaffold sdpa_graph_pure16_compile_w4 --w4-weights $GPTQ/w4_g128.pt" ;;
    w4_gptq_a8) echo "--mode w4a8 --scaffold sdpa_graph_pure16_compile_w4_a8 --w4-weights $GPTQ/w4_g128.pt" ;;
    w4g64_gptq) echo "--mode w4a8 --scaffold sdpa_graph_pure16_compile_w4_g64 --w4-weights $GPTQ/w4_g64.pt" ;;
    w4g64_gptq_a8) echo "--mode w4a8 --scaffold sdpa_graph_pure16_compile_w4_g64_a8 --w4-weights $GPTQ/w4_g64.pt" ;;
    w4i_gptq) echo "--mode w4a8 --scaffold sdpa_graph_pure16_compile_w4i --w4-weights $GPTQ/w4i_g128.pt" ;;
    *) echo "UNKNOWN" ;;
  esac
}

run_env() {
  stage_ok env && return 0
  mkdir -p "$OUT/env"
  nvidia-smi > "$OUT/env/nvidia-smi.txt" 2>&1
  { python3 -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cuda', torch.version.cuda)"
    echo "cutlass $(git -C "$CUTLASS_DIR" rev-parse HEAD)"; nvcc --version | tail -1; nproc; free -g | head -2; } \
    > "$OUT/env/versions.txt" 2>&1
  done_stage env "env"
}

run_tests() {
  stage_ok tests && return 0
  say "tests"
  mkdir -p "$OUT/tests"
  for t in test_w4a8 test_fused_ops test_fused_gemm test_cutlass_gemm; do
    timeout 3600 python3 "tests/$t.py" > "$OUT/tests/$t.log" 2>&1
    echo "$t exit $?" >> "$OUT/tests/summary.txt"
  done
  done_stage tests "tests"
}

run_gptq() {
  stage_ok gptq && return 0
  say "gptq"
  mkdir -p "$GPTQ"
  python3 -u -m fc1bench.gptq --dit-repo "$DIT" --checkpoint "$CK" --output "$GPTQ/w4_g128.pt" \
    --hessians "$GPTQ/hessians.pt" > "$OUT/gptq_raw.log" 2>&1 || { say "gptq fp failed"; return 1; }
  python3 -u -m fc1bench.gptq --dit-repo "$DIT" --checkpoint "$CK" --output "$GPTQ/w4i_g128.pt" --int-scales \
    --hessians "$GPTQ/hessians.pt" >> "$OUT/gptq_raw.log" 2>&1 || { say "gptq int failed"; return 1; }
  python3 -u -m fc1bench.gptq --dit-repo "$DIT" --checkpoint "$CK" --output "$GPTQ/w4_g64.pt" --group 64 \
    --hessians "$GPTQ/hessians.pt" >> "$OUT/gptq_raw.log" 2>&1 || say "gptq g64 failed"
  quiet "$OUT/gptq_raw.log" "$GPTQ/gptq.log"
  rm -f "$GPTQ/hessians.pt"
  done_stage gptq "gptq/w4_g128.json gptq/w4i_g128.json gptq/w4_g64.json gptq/gptq.log"
}

run_paired() {
  stage_ok paired && return 0
  say "paired accuracy"
  mkdir -p "$OUT/paired"
  python3 -u -m fc1bench.paired --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/paired/paired.json" --ref "$REF" \
    --configs fp16,fp16,sdpa_pure16 int8_v4,int8,sdpa_pure16_v4 int8_v4c,int8,sdpa_pure16_v4c \
      int8_v4_a8,int8,sdpa_pure16_v4_a8 int8_v4c_a8,int8,sdpa_pure16_v4c_a8 \
      w4_rtn,w4a8,sdpa_pure16_w4 "w4_gptq,w4a8,sdpa_pure16_w4,$GPTQ/w4_g128.pt" \
      w4i_rtn,w4a8,sdpa_pure16_w4i "w4i_gptq,w4a8,sdpa_pure16_w4i,$GPTQ/w4i_g128.pt" \
      "w4_gptq_a8,w4a8,sdpa_pure16_w4_a8,$GPTQ/w4_g128.pt" "w4g64_gptq,w4a8,sdpa_pure16_w4_g64,$GPTQ/w4_g64.pt" \
    > "$OUT/paired_raw.log" 2>&1
  local rc=$?
  quiet "$OUT/paired_raw.log" "$OUT/paired/paired.log"
  say "paired exit $rc"
  done_stage paired "paired/paired.json paired/paired.log"
}

run_latency() {
  stage_ok latency && return 0
  say "latency (CUDA graph / compile ablation, W4A8, INT8 adaLN)"
  local sc=""
  for blk in "" _v4 _v4c; do
    sc="$sc sdpa_pure16$blk sdpa_pure16_compile$blk sdpa_graph_pure16$blk sdpa_graph_pure16_compile$blk"
  done
  sc="$sc sdpa_graph_pure16_compile_v4_a8 sdpa_graph_pure16_compile_v4c_a8 sdpa_graph_pure16_compile_w4"
  sc="$sc sdpa_graph_pure16_compile_w4i sdpa_graph_pure16_compile_w4_a8 sdpa_graph_pure16_compile_w4_g64"
  # shellcheck disable=SC2086
  python3 -u -m fc1bench.latency_bench --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/latency" \
    --modes fp16 int8 w4a8 --batches 4 8 16 32 --warmup 10 --repeats 50 \
    --sampling --sampling-batches 4 32 --sampling-repeats 2 --scaffolds $sc > "$OUT/latency_raw.log" 2>&1
  local rc=$?
  quiet "$OUT/latency_raw.log" "$OUT/latency/latency.log"
  say "latency exit $rc"
  done_stage latency "latency/summary.csv latency/results.json latency/manifest.json latency/latency.log"
}

run_memory() {
  stage_ok memory && return 0
  say "memory"
  mkdir -p "$OUT/memory"
  python3 -u -m fc1bench.memory_report --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/memory/memory.json" \
    --batches 4 32 --configs fp16,fp16,sdpa_graph_pure16_compile int8_v4,int8,sdpa_graph_pure16_compile_v4 \
      int8_v4c,int8,sdpa_graph_pure16_compile_v4c int8_v4_a8,int8,sdpa_graph_pure16_compile_v4_a8 \
      int8_v4c_a8,int8,sdpa_graph_pure16_compile_v4c_a8 w4,w4a8,sdpa_graph_pure16_compile_w4 \
      w4i,w4a8,sdpa_graph_pure16_compile_w4i w4_a8,w4a8,sdpa_graph_pure16_compile_w4_a8 \
    > "$OUT/memory_raw.log" 2>&1
  local rc=$?
  quiet "$OUT/memory_raw.log" "$OUT/memory/memory.log"
  say "memory exit $rc"
  done_stage memory "memory/memory.json memory/memory.log"
}

run_frameworks() {
  stage_ok frameworks && return 0
  say "frameworks: installing TensorRT / ONNX / torchao into /content/fw-env (system packages visible, isolated)"
  mkdir -p "$OUT/frameworks"
  local FWPY=/content/fw-env/bin/python
  {
    [ -x "$FWPY" ] || uv venv -q --system-site-packages --python "$(command -v python3)" /content/fw-env
    uv pip install -q --python "$FWPY" tensorrt-cu13 || uv pip install -q --python "$FWPY" tensorrt
    uv pip install -q --python "$FWPY" onnx onnxscript torchao
    "$FWPY" -c "import torch, tensorrt, onnx, torchao; print('torch', torch.__version__, 'tensorrt', tensorrt.__version__, 'onnx', onnx.__version__, 'torchao', torchao.__version__)"
  } > "$OUT/frameworks/install.log" 2>&1
  say "frameworks: run"
  "$FWPY" -u -m fc1bench.frameworks --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/frameworks/frameworks.json" \
    --ref "$REF" --work "$OUT/trt" --batches 4 8 16 32 --psnr-batch 16 \
    --trt-variants fp16 int8 int8_sq:16 > "$OUT/frameworks_raw.log" 2>&1
  local rc=$?
  quiet "$OUT/frameworks_raw.log" "$OUT/frameworks/frameworks.log"
  say "frameworks exit $rc"
  done_stage frameworks "frameworks/frameworks.json frameworks/frameworks.log frameworks/install.log"
}

run_latency_b1() {
  stage_ok latency_b1 && return 0
  say "latency at batch 1"
  local sc=""
  for blk in "" _v4 _v4c; do
    sc="$sc sdpa_pure16$blk sdpa_pure16_compile$blk sdpa_graph_pure16$blk sdpa_graph_pure16_compile$blk"
  done
  sc="$sc sdpa_graph_pure16_compile_v4_a8 sdpa_graph_pure16_compile_v4c_a8 sdpa_graph_pure16_compile_w4"
  sc="$sc sdpa_graph_pure16_compile_w4_g64 sdpa_graph_pure16_compile_w4_a8"
  # shellcheck disable=SC2086
  python3 -u -m fc1bench.latency_bench --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/latency_b1" \
    --modes fp16 int8 w4a8 --batches 1 --warmup 10 --repeats 50 \
    --sampling --sampling-batches 1 --sampling-repeats 3 --scaffolds $sc > "$OUT/latency_b1_raw.log" 2>&1
  local rc=$?
  quiet "$OUT/latency_b1_raw.log" "$OUT/latency_b1/latency.log"
  say "latency_b1 exit $rc"
  done_stage latency_b1 "latency_b1/summary.csv latency_b1/results.json latency_b1/manifest.json latency_b1/latency.log"
}

run_memory_b1() {
  stage_ok memory_b1 && return 0
  say "memory at batch 1"
  mkdir -p "$OUT/memory_b1"
  python3 -u -m fc1bench.memory_report --dit-repo "$DIT" --checkpoint "$CK" --output "$OUT/memory_b1/memory.json" \
    --batches 1 --configs fp16,fp16,sdpa_graph_pure16_compile int8_v4,int8,sdpa_graph_pure16_compile_v4 \
      int8_v4c,int8,sdpa_graph_pure16_compile_v4c int8_v4_a8,int8,sdpa_graph_pure16_compile_v4_a8 \
      int8_v4c_a8,int8,sdpa_graph_pure16_compile_v4c_a8 w4,w4a8,sdpa_graph_pure16_compile_w4 \
      w4_a8,w4a8,sdpa_graph_pure16_compile_w4_a8 \
    > "$OUT/memory_b1_raw.log" 2>&1
  local rc=$?
  quiet "$OUT/memory_b1_raw.log" "$OUT/memory_b1/memory.log"
  say "memory_b1 exit $rc"
  done_stage memory_b1 "memory_b1/memory.json memory_b1/memory.log"
}

run_frameworks_b1() {
  stage_ok frameworks_b1 && return 0
  say "frameworks at batch 1: installing TensorRT / ONNX / torchao into /content/fw-env"
  mkdir -p "$OUT/frameworks_b1"
  local FWPY=/content/fw-env/bin/python
  {
    [ -x "$FWPY" ] || uv venv -q --system-site-packages --python "$(command -v python3)" /content/fw-env
    uv pip install -q --python "$FWPY" tensorrt-cu13 || uv pip install -q --python "$FWPY" tensorrt
    uv pip install -q --python "$FWPY" onnx onnxscript torchao
    "$FWPY" -c "import torch, tensorrt, onnx, torchao; print('torch', torch.__version__, 'tensorrt', tensorrt.__version__, 'onnx', onnx.__version__, 'torchao', torchao.__version__)"
  } > "$OUT/frameworks_b1/install.log" 2>&1
  say "frameworks_b1: run"
  "$FWPY" -u -m fc1bench.frameworks --dit-repo "$DIT" --checkpoint "$CK" \
    --output "$OUT/frameworks_b1/frameworks.json" --ref "$REF" --work "$OUT/trt" --batches 1 --psnr-batch 0 \
    --trt-variants fp16 int8 > "$OUT/frameworks_b1_raw.log" 2>&1
  local rc=$?
  quiet "$OUT/frameworks_b1_raw.log" "$OUT/frameworks_b1/frameworks.log"
  say "frameworks_b1 exit $rc"
  done_stage frameworks_b1 "frameworks_b1/frameworks.json frameworks_b1/frameworks.log frameworks_b1/install.log"
}

run_gen() {  # <seed> <images> <label> [<output dir name, default gen_s<seed>>]
  local seed=$1 ns=$2 label=$3 dir=${4:-gen_s$1} args
  local name="${dir}_$label"
  stage_ok "$name" && return 0
  args=$(variant_args "$label")
  [ "$args" = UNKNOWN ] && { say "unknown variant $label"; return 1; }
  local root=$OUT/$dir
  mkdir -p "$root"
  say "generate $label seed $seed ($ns images)"
  # shellcheck disable=SC2086
  python3 -u -m fc1bench.generate --dit-repo "$DIT" --checkpoint "$CK" --output "$root" --label "$label" \
    --image-size 256 --batch-size 32 --steps 50 --cfg 1.5 --seed "$seed" --vae-revision "$VAE" --num-samples "$ns" \
    $args > "$OUT/$name.log" 2>&1
  local rc=$?
  say "generate $label seed $seed exit $rc"
  grep -av "Warning\|warnings.warn" "$OUT/$name.log" | tail -40 > "$root/$label/generate_tail.log" 2>/dev/null
  [ $rc -eq 0 ] || return $rc
  done_stage "$name" "$dir/$label/manifest.json $dir/$label/preview_0.png $dir/$label/preview_1.png \
$dir/$label/generate_tail.log"
}

run_quality() {  # <seed> <baseline> <labels comma-separated> [<dir name, default gen_s<seed>>]
  local seed=$1 base=$2 labels=${3//,/ } dir=${4:-gen_s$1}
  local name="quality_${dir#gen_}"
  stage_ok "$name" && return 0
  local root=$OUT/$dir
  say "quality seed $seed: waiting for ADM environment"
  while [ ! -f /content/ADM_READY ]; do sleep 30; done
  local ns
  ns=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['num_samples'])" "$root/$base/manifest.json")
  local small=""
  [ "$ns" -lt 10000 ] && small="--allow-small-sample"
  say "quality seed $seed ($labels; baseline $base)"
  # shellcheck disable=SC2086
  /content/adm-env/bin/python -m fc1bench.image_quality --output "$root" --adm-repo "$ASSETS/guided-diffusion" \
    --reference "$ASSETS/references/VIRTUAL_imagenet256_labeled.npz" --baseline "$base" --modes $labels $small \
    > "$OUT/$name.log" 2>&1
  local rc=$?
  say "quality seed $seed exit $rc"
  [ $rc -eq 0 ] || return $rc
  done_stage "$name" "$dir/quality/comparison.json $dir/quality/comparison.csv \
$dir/quality/comparison.md $name.log"
}

say "start gpu=$GPU stages=$*"
for st in "$@"; do
  IFS=: read -r kind a b c d <<< "$st"
  case $kind in
    env) run_env ;;
    tests) run_tests ;;
    gptq) run_gptq || say "FAILED gptq" ;;
    paired) run_paired ;;
    latency) run_latency ;;
    memory) run_memory ;;
    frameworks) run_frameworks ;;
    latency_b1) run_latency_b1 ;;
    memory_b1) run_memory_b1 ;;
    frameworks_b1) run_frameworks_b1 ;;
    gen) for label in ${c//,/ }; do run_gen "$a" "$b" "$label" "$d" || say "FAILED gen $label seed $a"; done ;;
    quality) run_quality "$a" "$b" "$c" "$d" || say "FAILED quality seed $a" ;;
    *) say "unknown stage $st" ;;
  esac
done
echo "$(date +%s) $*" >> "$OUT/INVOCATIONS_DONE"
say "all done: $*"
