#!/usr/bin/env bash
# Pack the working tree's fusion code (LF line endings) for upload to a Colab VM (run in WSL / Linux).
#   bash scripts/colab_pack.sh <output.tgz>
set -euo pipefail
OUT=${1:?output tgz}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/fusion"
(cd "$ROOT/fusion" && tar --exclude="__pycache__" -cf - src scripts tests csrc requirements-colab.txt) | tar -xf - -C "$TMP/fusion"
find "$TMP" -type f \( -name "*.py" -o -name "*.sh" -o -name "*.cuh" -o -name "*.txt" \) -exec sed -i 's/\r$//' {} +
tar -czf "$OUT" -C "$TMP" fusion
echo "packed $(tar -tzf "$OUT" | wc -l) entries into $OUT"
