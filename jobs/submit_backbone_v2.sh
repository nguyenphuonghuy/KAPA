#!/bin/bash
# Submit 60 job huan luyen lai backbone (2 model x 6 cau hinh x 5 seed) thanh MOT chuoi,
# noi bang -W depend=afterany (job loi khong chan chuoi; kiem tra Exit status tung log sau).
# Thu tu: seed truoc (xong tron 1 seed som de phan tich duoc ngay), roi dataset, task, model.
# Dung: bash jobs/submit_backbone_v2.sh [JOBID_PHU_THUOC_DAU_TIEN]
# Ghi danh sach job vao logs/submit_backbone_v2_<ngay>.txt
set -euo pipefail
cd "${KAPA_ROOT:-$(pwd)}"
LIST="logs/submit_backbone_v2_$(date +%Y%m%d_%H%M%S).txt"
prev="${1:-}"
for seed in 2025 2026 2027 2028 2029; do
  for ds in deap dreamer amigos; do
    for lt in V A; do
      for m in deepconvnet shallowconvnet; do
        dep=(); [ -n "$prev" ] && dep=(-W "depend=afterany:${prev}")
        jid=$(qsub "${dep[@]}" -v BB_DATASET=$ds,BB_LABEL_TYPE=$lt,BB_MODEL=$m,BB_SEED=$seed jobs/run_tta_backbone_v2.pbs)
        echo "$jid $ds $lt $m $seed" | tee -a "$LIST"
        prev="$jid"
      done
    done
  done
done
echo "Da submit $(wc -l < "$LIST") job -> $LIST"
