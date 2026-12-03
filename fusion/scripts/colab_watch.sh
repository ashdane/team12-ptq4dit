#!/usr/bin/env bash
# Laptop-side keepalive and incremental download for one Colab session (run in WSL / Linux).
#   bash scripts/colab_watch.sh <session> <local-dir> [remote-dir=/content/review]
# Every ~60 s: one trivial kernel execution (keeps the runtime from being reclaimed as idle), then the
# remote STAGES list and run.log, then every finished stage package pkg/<stage>.tgz not yet downloaded
# (unpacked into <local-dir>). Stops when <local-dir>/STOP exists.
set -u
export PATH="$HOME/.local/bin:$PATH"
S=${1:?session}
L=${2:?local dir}
R=${3:-/content/review}
mkdir -p "$L/pkg"
LOG=$L/watch.log
echo "[$(date '+%F %T')] watch start session=$S remote=$R" >> "$LOG"
fails=0
while [ ! -f "$L/STOP" ]; do
  t0=$(date +%s)
  if echo 'print(1)' | timeout 90 colab exec -s "$S" --timeout 60 > /dev/null 2>&1; then ka=ok; fails=0
  else ka=FAIL; fails=$((fails + 1)); fi
  timeout 120 colab download -s "$S" "$R/STAGES" "$L/STAGES.part" > /dev/null 2>&1 && mv -f "$L/STAGES.part" "$L/STAGES"
  timeout 120 colab download -s "$S" "$R/run.log" "$L/run.log.part" > /dev/null 2>&1 && mv -f "$L/run.log.part" "$L/run.log"
  if [ -f "$L/STAGES" ]; then
    for st in $(awk '{print $1}' "$L/STAGES" | sort -u); do
      [ -f "$L/pkg/$st.tgz" ] && continue
      if timeout 900 colab download -s "$S" "$R/pkg/$st.tgz" "$L/pkg/$st.tgz.part" > /dev/null 2>&1; then
        mv -f "$L/pkg/$st.tgz.part" "$L/pkg/$st.tgz"
        tar -xzf "$L/pkg/$st.tgz" -C "$L" 2>> "$LOG"
        echo "[$(date '+%F %T')] downloaded $st" >> "$LOG"
      fi
    done
  fi
  echo "[$(date '+%F %T')] keepalive=$ka fails=$fails last: $(tail -n 1 "$L/run.log" 2>/dev/null)" >> "$LOG"
  el=$(( $(date +%s) - t0 ))
  [ $el -lt 60 ] && sleep $((60 - el))
done
echo "[$(date '+%F %T')] watch stop" >> "$LOG"
