"""e6_s1_check.py -- kiem lai S1 (chan doan BN-Adapt hong tren dong theo trial) tren phien 2-3 (E6, 2026-11-22).

Khong khai bao truoc: day la phan tich bo sung, bao cao nhu vay. Doc *_filters.csv (filter=none) cua
FILT_DIRS (mac dinh results/phase5_e6/s2/filters:results/phase5_e6/s3/filters; them results/phase2/filters de so
phien 1). Moi cau hinh (dataset_s<phien>, mang): Accuracy theo nguoi = trung binh 5 seed.
  A  order: BN-Adapt - No-TTA                (S1: BN-Adapt ha Accuracy tren dong theo trial)
  B  shuf/bn_adapt_shuf - order/bn_adapt     (muc tang khi xao tron dong, cung mo hinh)
Wilcoxon dau-hang hai phia theo nguoi; Holm trong ho gom moi phep so cua phien 2-3 (phien 1 ho rieng);
KTC 95% bootstrap phan vi 2000 lan lay mau lai nguoi, np.random.default_rng(0) moi phep so.
Ra OUT_CSV (mac dinh results/phase5_e6/s1_check.csv, tu choi ghi de).
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DIRS = os.environ.get("FILT_DIRS", "results/phase5_e6/s2/filters:results/phase5_e6/s3/filters").split(":")
OUT = os.path.join(ROOT, os.environ.get("OUT_CSV", "results/phase5_e6/s1_check.csv"))
if os.path.exists(OUT):
    raise FileExistsError(OUT)
PAT = re.compile(r"(SEED(?:_IV)?_s\d)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv$")
KEYS = {("order", "no_tta"): "no_tta", ("order", "bn_adapt"): "bn_adapt", ("shuf", "bn_adapt_shuf"): "bn_adapt_shuf"}
acc = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # cfg -> var -> sid -> seed -> acc
for d in DIRS:
    for f in sorted(glob.glob(os.path.join(ROOT, d, "*_filters.csv"))):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        cfg, seed = (m.group(1), m.group(2)), int(m.group(3))
        for r in csv.DictReader(open(f)):
            k = KEYS.get((r["scenario"], r["input"]))
            if k and r["filter"] == "none":
                if seed in acc[cfg][k][r["subject_id"]]:
                    raise RuntimeError(f"trung {cfg} {k} {r['subject_id']} {seed}")
                acc[cfg][k][r["subject_id"]][seed] = float(r["acc"])


def vec(cfg, k):
    D = acc[cfg][k]
    sids = sorted(D, key=int)
    if len(sids) != 15 or any(len(D[s]) != 5 for s in sids):
        raise RuntimeError(f"thieu du lieu {cfg} {k}: {len(sids)} nguoi")
    return sids, np.array([np.mean(list(D[s].values())) for s in sids])


rows = []
for cfg in sorted(acc):
    s0, nt = vec(cfg, "no_tta"); s1, ba = vec(cfg, "bn_adapt"); s2, bs = vec(cfg, "bn_adapt_shuf")
    if not (s0 == s1 == s2):
        raise RuntimeError(f"tap nguoi lech {cfg}")
    for name, a, b in (("A order: BN-Adapt - No-TTA", ba, nt), ("B BN-Adapt shuf - order", bs, ba)):
        d = a - b
        rng = np.random.default_rng(0)
        bt = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(dataset=cfg[0].rsplit("_s", 1)[0], session=int(cfg[0][-1]), backbone=cfg[1], comparison=name,
                         mean_a=round(a.mean(), 4), mean_b=round(b.mean(), 4), delta=round(d.mean(), 4),
                         ci_lo=round(float(np.percentile(bt, 2.5)), 4), ci_hi=round(float(np.percentile(bt, 97.5)), 4),
                         n_up=int((d > 0).sum()), n_down=int((d < 0).sum()), p=p))
for fam in ({1}, {2, 3}):
    R = [r for r in rows if r["session"] in fam]
    o = sorted(range(len(R)), key=lambda i: R[i]["p"])
    run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(R) - j) * R[i]["p"]))
        R[i]["p_holm"] = run
        R[i]["m_family"] = len(R)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['dataset']:8s} s{r['session']} {r['backbone']:14s} {r['comparison']:28s} {r['mean_b']:.3f}->{r['mean_a']:.3f} "
          f"d={r['delta']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] {r['n_up']}/{r['n_down']} p_holm={r['p_holm']:.4f}")
print(f"[SUCCESS] {OUT}")
