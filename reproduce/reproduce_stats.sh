#!/bin/bash
# Rebuild the summary tables of the paper from the per-subject results and compare them with the released copies.
# Usage, from the repository root, after extracting results/archives/*.tar.xz into results/:
#   PY_A=/path/to/env_a/bin/python PY_B=/path/to/env_b/bin/python bash reproduce/reproduce_stats.sh
# PY_A: Python 3.10 with reproduce/requirements_a.txt. PY_B: Python 3.12 with reproduce/requirements_b.txt.
# Each released table is moved to reproduce/ref/ first, because the analysis scripts refuse to overwrite.
set -uo pipefail
: "${PY_A:?set PY_A}" "${PY_B:?set PY_B}"
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${NCPUS:-2}" OPENBLAS_NUM_THREADS="${NCPUS:-2}" MKL_NUM_THREADS="${NCPUS:-2}"
R=results; P2=$R/phase2; P3=$R/phase3; P5=$R/phase5_e6; B=$R/b5_xsess
L=reproduce/logs; mkdir -p "$L" reproduce/ref
S23() { echo "$P5/s2/$1:$P5/s3/$1"; }

run() {  # run <name> <comma-separated outputs> <command...>
  local name=$1 targets=$2; shift 2
  for t in ${targets//,/ }; do
    mkdir -p "reproduce/ref/$(dirname "$t")"
    [ -f "$t" ] && mv "$t" "reproduce/ref/$t"
  done
  if env "$@" > "$L/$name.log" 2>&1; then echo "ran   $name"; else echo "ERROR $name (see $L/$name.log)"; fi
}

# Environment A (scipy 1.15.3)
run s1_main $P3/holm_main_v4_ci.csv IN_DIR=$P2/filters IN_DIR2=$P2/filters_lds IN_DIR4=$P2/filters_llr IN_DIR6=$P2/filters_kapad \
  PROP_FILT=kapa_momd_n32 CI_BOOT=2000 OUT_CSV=$P3/holm_main_v4_ci.csv "$PY_A" scripts/analysis/phase3_stats.py
run s1_mismatch $P3/holm_mismatch_v3_ci.csv IN_DIR=$P2/filters IN_DIR2=$P2/filters_lds IN_DIR3=$P3/mismatch IN_DIR4=$P2/filters_llr \
  IN_DIR5=$P3/mismatch_llr IN_DIR6=$P2/filters_kapad IN_DIR7=$P3/mismatch_kapad PROP_FILT=kapa_momd_n32 CI_BOOT=2000 MODE=mismatch \
  OUT_CSV=$P3/holm_mismatch_v3_ci.csv "$PY_A" scripts/analysis/phase3_stats.py
run s23_confirm $P5/confirm_acc_bal.csv FILT_DIRS="$(S23 filters):$(S23 filters_kapad):$(S23 filters_lds):$(S23 filters_llr)" \
  MM_DIRS="$(S23 mismatch)" PROBE_DIRS="$(S23 probe)" CI_BOOT=2000 OUT_CSV=$P5/confirm_acc_bal.csv "$PY_A" scripts/analysis/e6_confirm_stats.py
run b5 $B/stats2/b5_confirm.csv FILT_DIRS=$B/filters:$B/filters_lds:$B/filters_llr:$B/filters_kapad MM_DIRS=$B/mismatch_e6list \
  E6_DIRS=$P5/s2/filters_kapad:$P5/s3/filters_kapad OUT_CSV=$B/stats2/b5_confirm.csv "$PY_A" scripts/analysis/b5_stats.py
PD=$R/phase4/probe_real:$R/phase6_e7/X23/s1/probe:$R/phase8_nhom3/G3/s1/probe:$P5/s2/probe:$P5/s3/probe
PD=$PD:$R/phase6_e7/X23/s23/probe:$R/phase8_nhom3/G3/s23/probe:$R/phase9_sua/B1/s23/probe
run b1 $R/phase9_sua/B1stats/b1_components.csv,$R/phase9_sua/B1stats/b1_person.csv PROBE_DIRS=$PD OUT_DIR=$R/phase9_sua/B1stats \
  CI_BOOT=2000 "$PY_A" scripts/analysis/sua_b1_components.py

# Environment B (scipy 1.13.1, Python 3.12)
run vs_notta $P5/vs_notta.csv "$PY_B" scripts/analysis/e6_vs_notta.py
run e7 $R/phase6_e7/e7_stats.csv "$PY_B" scripts/analysis/e7_stats.py
run e7_x5 $R/phase6_e7/X5/x5_stats.csv "$PY_B" scripts/analysis/e7_x5_stats.py
run e7_x6 $R/phase6_e7/X6/x6_stats.csv "$PY_B" scripts/analysis/e7_x6_stats.py
run g2 $R/phase8_nhom3/G2/g2_stats.csv "$PY_B" scripts/analysis/nhom3_g2_stats.py
run g2sel $R/phase8_nhom3/G2/g2sel_stats.csv,$R/phase8_nhom3/G2/g2sel_choice.csv "$PY_B" scripts/analysis/nhom3_g2sel.py
run g3 $R/phase8_nhom3/G3/g3_stats.csv "$PY_B" scripts/analysis/nhom3_g3_stats.py
run b2c1 $R/phase9_sua/summary/b2_safety.csv,$R/phase9_sua/summary/c1_lambda.csv \
  IN_DIRS=$R/phase9_sua/B2C1r/s1:$R/phase9_sua/B2C1r/s23 OUT_DIR=$R/phase9_sua/summary "$PY_B" scripts/analysis/sua_b2c1_summary.py
run pi4 $R/phase5_pi4/backbone_latency.csv,$R/phase5_pi4/filter_latency.csv "$PY_B" scripts/analysis/e5_aggregate_pi4.py

"$PY_B" reproduce/compare.py
