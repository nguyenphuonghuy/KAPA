#!/bin/bash
# Nhom 3 G5 (2026-11-26): chay TREN Pi 4 trong ~/tta_emotion_e5. bash code/run_g5_pi4.sh [N_RUN=7] [COOL=15]
# 3 mang x {1, 4} luong x N_RUN tien trinh doc lap, nghi COOL giay. Ra out_g5/ (khong ghi de). In G5_DONE o cuoi.
set -uo pipefail
cd "$(dirname "$0")/.."
N_RUN=${1:-7}; COOL=${2:-15}
PY=${PY:-python3}
if [ -e out_g5 ]; then echo "out_g5/ da ton tai, dung"; exit 1; fi
mkdir -p out_g5
log() { echo "[$(date '+%F %T')] $*" | tee -a out_g5/run.log; }
log "bat dau N_RUN=$N_RUN COOL=$COOL $(uptime)"
FAIL=0
for th in 1 4; do
  for m in eegnet deepconvnet shallowconvnet; do
    for r in $(seq 1 "$N_RUN"); do
      OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th "$PY" code/pi_bench_g5.py --model $m \
        --ckpt ckpt/$m.pt --threads $th --out out_g5/${m}_t${th}_run${r}.json > out_g5/${m}_t${th}_run${r}.log 2>&1 \
        && log "OK $m t$th run$r $(grep '^B=' out_g5/${m}_t${th}_run${r}.log | tr '\n' ' ')" || { log "FAIL $m t$th run$r"; FAIL=1; }
      log "nhiet $(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null) tai $(cut -d' ' -f1 /proc/loadavg)"
      sleep "$COOL"
    done
  done
done
log "xong FAIL=$FAIL"
echo G5_DONE | tee -a out_g5/run.log
