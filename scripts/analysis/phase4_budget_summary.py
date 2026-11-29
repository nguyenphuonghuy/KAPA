"""phase4_budget_summary.py -- tom tat E4 (2026-11-19). Doc results/phase4/budget/*_budget.csv.
Moi cau hinh: KaPA (luoi 48 day du) - OATTA-LLR (luoi 288 day du, va tung tap con 48 diem r=0..R-1), Acc nguoi
kiem thu (trung binh seed), kich ban order va xshuf. Wilcoxon chua hieu chinh (mo ta). Bao trung vi va khoang
[min, max] cua delta qua tap con, so tap con p<0.05 theo moi chieu. Bien moi truong: IN_DIR, OUT_CSV."""
import csv, glob, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
IN_DIR, OUT_CSV = os.environ["IN_DIR"], os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
PAT = re.compile(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_budget\.csv$")
D = defaultdict(lambda: defaultdict(dict))  # cfg -> (filter, subset, scen) -> (sid, seed) -> acc
for f in sorted(glob.glob(os.path.join(IN_DIR, "*_budget.csv"))):
    m = PAT.search(os.path.basename(f)); cfg, seed = (m.group(1), m.group(2)), int(m.group(3))
    for r in csv.DictReader(open(f)):
        for sc in ("order", "xshuf"):
            D[cfg][(r["filter"], int(r["subset"]), sc)][(r["subject_id"], seed)] = float(r["acc_" + sc])
def sv(d):
    sids = sorted({k[0] for k in d}); seeds = sorted({k[1] for k in d})
    return np.array([np.mean([d[(s, x)] for x in seeds]) for s in sids])
rows = []
for cfg in sorted(D):
    for sc in ("order", "xshuf"):
        a = sv(D[cfg][("kapa_momd_n32", -1, sc)])
        subs = sorted(k[1] for k in D[cfg] if k[0] == "oatta_llr" and k[2] == sc)
        res = []
        for r in subs:
            d = a - sv(D[cfg][("oatta_llr", r, sc)])
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            res.append((r, d.mean(), p))
        full = [x for x in res if x[0] == -1][0]; sub = np.array([(x[1], x[2]) for x in res if x[0] >= 0])
        rows.append(dict(dataset=cfg[0], backbone=cfg[1], scenario=sc, delta_full=round(full[1], 4),
                         p_full=round(full[2], 4), n_subsets=len(sub), delta_sub_median=round(np.median(sub[:, 0]), 4),
                         delta_sub_min=round(sub[:, 0].min(), 4), delta_sub_max=round(sub[:, 0].max(), 4),
                         n_sub_p05_pos=int(((sub[:, 1] < .05) & (sub[:, 0] > 0)).sum()),
                         n_sub_p05_neg=int(((sub[:, 1] < .05) & (sub[:, 0] < 0)).sum())))
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
