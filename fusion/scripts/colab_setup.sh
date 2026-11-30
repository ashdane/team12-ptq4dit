#!/usr/bin/env bash
# One-time Colab VM setup for the review experiments (run from fusion/ of an unpacked checkout).
#   bash scripts/colab_setup.sh
# Installs the pinned Python packages, downloads the pretrained DiT-XL/2 checkpoint and the pinned DiT
# and ADM checkouts, clones CUTLASS v4.8.1, and starts two background jobs that the GPU does not wait
# for: the 1.9 GB ImageNet ADM reference batch and the Python 3.11 TensorFlow environment of the ADM
# evaluator (/content/ADM_READY appears when both are done).
set -uo pipefail
cd "$(dirname "$0")/.."
ASSETS=/content/dit_pretrained_eval/assets
LOG=/content/setup.log
echo "[$(date +%T)] setup start" >> "$LOG"
python3 -m pip install -q -r requirements-colab.txt ninja >> "$LOG" 2>&1
python3 scripts/setup_pretrained.py --assets "$ASSETS" --image-size 256 --skip-reference >> "$LOG" 2>&1 \
  || { echo "SETUP_FAILED pretrained" >> "$LOG"; exit 1; }
if [ ! -d /content/cutlass/include ]; then
  git clone -q --depth 1 --branch v4.8.1 https://github.com/NVIDIA/cutlass /content/cutlass >> "$LOG" 2>&1 \
    || { echo "SETUP_FAILED cutlass" >> "$LOG"; exit 1; }
fi
if [ ! -f /content/ADM_READY ] && ! pgrep -f adm_bg_setup > /dev/null; then
  cat > /content/adm_bg_setup.sh <<EOF
set -u
python3 $PWD/scripts/setup_pretrained.py --assets $ASSETS --image-size 256 > /content/adm_reference.log 2>&1 || exit 1
[ -x /content/adm-env/bin/python ] || uv venv -q --python 3.11 /content/adm-env >> /content/adm_reference.log 2>&1
uv pip install -q --python /content/adm-env/bin/python "tensorflow[and-cuda]==2.15.1" numpy==1.23.5 scipy==1.11.4 \
    requests==2.32.4 tqdm==4.67.1 >> /content/adm_reference.log 2>&1 \
  || uv pip install -q --python /content/adm-env/bin/python tensorflow==2.15.1 numpy==1.23.5 scipy==1.11.4 \
    requests==2.32.4 tqdm==4.67.1 >> /content/adm_reference.log 2>&1 || exit 1
date +%s > /content/ADM_READY
EOF
  nohup bash /content/adm_bg_setup.sh > /dev/null 2>&1 < /dev/null &
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> "$LOG" 2>&1
echo "[$(date +%T)] SETUP_DONE" >> "$LOG"
echo SETUP_DONE
