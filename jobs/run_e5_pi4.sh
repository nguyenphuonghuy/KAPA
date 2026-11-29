#!/bin/bash
# E5 bai bao (2026-11-20): chay TREN Raspberry Pi 4, trong thu muc goi (~/tta_emotion_e5, do e5_prep_pi4.py tao).
#   bash code/run_e5_pi4.sh [N_RUN=7] [COOL=15]
# Phan 1: lan truyen thuan 3 mang x {1, 4} luong x N_RUN tien trinh doc lap, nghi COOL giay giua cac tien trinh.
# Phan 2: phase4_timing.py nguyen ban (1 luong) tren 3 dong da do o HPC, N_RUN tien trinh, nghi 10 giay.
# Ra: out/ (json, csv, log). In E5_DONE o cuoi. Khong ghi de: dung lai neu out/ da co.
set -uo pipefail
cd "$(dirname "$0")/.."
N_RUN=${1:-7}; COOL=${2:-15}; NREP=${NREP:-30}  # 30 lan lap/tien trinh: 100 lan mat ~6 gio tren Pi (do thu 20/11)
PY=${PY:-python3}
if [ -e out ]; then echo "out/ da ton tai, dung"; exit 1; fi
mkdir -p out
log() { echo "[$(date '+%F %T')] $*" | tee -a out/run.log; }
log "bat dau N_RUN=$N_RUN COOL=$COOL NREP=$NREP $(uptime)"
{ vcgencmd measure_temp; vcgencmd get_throttled; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; } 2>/dev/null | tee -a out/run.log
FAIL=0
for th in 1 4; do
  for m in eegnet deepconvnet shallowconvnet; do
    for r in $(seq 1 "$N_RUN"); do
      OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th "$PY" code/pi_bench_seed_e5.py --model $m --ckpt ckpt/$m.pt \
        --threads $th --n_repeats $NREP --out out/${m}_t${th}_run${r}.json > out/${m}_t${th}_run${r}.log 2>&1 \
        && log "OK $m t$th run$r $(grep '^cum_bn' out/${m}_t${th}_run${r}.log)" || { log "FAIL $m t$th run$r"; FAIL=1; }
      log "nhiet $(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null) f=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) tai $(cut -d' ' -f1 /proc/loadavg)"
      sleep "$COOL"
    done
  done
done
DUMPS=$(ls -d dumps/* | paste -sd: -)
for r in $(seq 1 "$N_RUN"); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DUMP_DIRS="$DUMPS" HP_DIRS=hp \
    OUT_CSV=out/timing_run${r}.csv "$PY" code/phase4_timing.py > out/timing_run${r}.log 2>&1 \
    && log "OK timing run$r" || { log "FAIL timing run$r"; FAIL=1; }
  sleep 10
done
log "xong FAIL=$FAIL $(vcgencmd get_throttled 2>/dev/null)"
echo E5_DONE | tee -a out/run.log
