"""phase4_ablation_stats.py -- E3 (2026-11-19): KaPA (kapa_momd_n32) so voi cat bo co kiem soat
chi dung tre 0 va 1 (kapa_lag1_n32), cung luoi 48 diem, cung hang so, cung cach chon tren nguoi kiem dinh.

Don vi = nguoi kiem thu (trung binh qua seed). Wilcoxon hai phia tren hieu theo nguoi.
HO HOLM KHAI BAO TRUOC (2026-11-19, truoc khi co ket qua): moi chi so (acc, bal) mot ho, gom moi cau hinh x 3 kich
ban: order (CumBN theo trial), shuf (CumBN xao tron, chon tren dong kiem dinh xao tron), xshuf (chon tren dong
kiem dinh theo trial, ap len dong kiem thu xao tron). 8 cau hinh -> m = 24.
Bien moi truong: IN_DIRS (':', cac thu muc *_filters.csv cua phase1_filters.py va phase3_mismatch.py), OUT_CSV.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

IN_DIRS = os.environ["IN_DIRS"].replace("+", ":").split(":")
OUT_CSV = os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
PROP, ABL = "kapa_momd_n32", "kapa_lag1_n32"
SCEN = {"order": "bn_cum", "shuf": "bn_cum_shuf", "xshuf": "bn_cum_shuf"}
METRICS = ("acc", "bal")
PAT = re.compile(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv$")
D = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
for d in IN_DIRS:
    for f in sorted(glob.glob(os.path.join(d, "*_filters.csv"))):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        cfg, seed = (m.group(1), m.group(2)), int(m.group(3))
        for r in csv.DictReader(open(f)):
            if r["filter"] not in (PROP, ABL) or SCEN.get(r["scenario"]) != r["input"]:
                continue
            for mt in METRICS:
                k = (r["scenario"], r["filter"], mt)
                if seed in D[cfg][k][r["subject_id"]]:
                    raise RuntimeError(f"trung lap {f} {k} {r['subject_id']}")
                D[cfg][k][r["subject_id"]][seed] = float(r[mt])
rows = []
for cfg in sorted(D):
    for sc in SCEN:
        for mt in METRICS:
            kp, ka = (sc, PROP, mt), (sc, ABL, mt)
            if kp not in D[cfg] or ka not in D[cfg]:
                raise RuntimeError(f"thieu {cfg} {sc}")
            sids = sorted(D[cfg][kp])
            if sids != sorted(D[cfg][ka]):
                raise RuntimeError(f"tap nguoi lech {cfg} {sc}")
            seeds = sorted(next(iter(D[cfg][kp].values())))
            vec = lambda k: np.array([np.mean([D[cfg][k][s][x] for x in seeds]) for s in sids])  # noqa: E731
            if any(sorted(D[cfg][k][s]) != seeds for k in (kp, ka) for s in sids):
                raise RuntimeError(f"thieu seed {cfg} {sc}")
            a, b = vec(kp), vec(ka); dd = a - b
            p = float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0
            rows.append(dict(metric=mt, dataset=cfg[0], backbone=cfg[1], scenario=sc, n_subj=len(sids),
                             n_seed=len(seeds), kapa=round(a.mean(), 4), lag1=round(b.mean(), 4),
                             delta=round(dd.mean(), 4), wins=int((dd > 0).sum()), ties=int((dd == 0).sum()),
                             losses=int((dd < 0).sum()), p=p))
for mt in METRICS:
    idx = [i for i, r in enumerate(rows) if r["metric"] == mt]
    ps = np.array([rows[i]["p"] for i in idx]); order = np.argsort(ps, kind="mergesort"); m = len(ps); run = 0.0
    for j, o in enumerate(order):
        run = max(run, min(1.0, (m - j) * ps[o]))
        rows[idx[o]]["p_holm"] = round(run, 6); rows[idx[o]]["m_family"] = m
for r in rows:
    r["p"] = round(r["p"], 6); r["sig_holm05"] = int(r["p_holm"] < 0.05)
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
for r in rows:
    if r["metric"] == "acc":
        print(f"{r['dataset']:14s} {r['backbone']:14s} {r['scenario']:5s} KaPA={r['kapa']:.4f} lag1={r['lag1']:.4f} "
              f"d={r['delta']:+.4f} w/t/l={r['wins']}/{r['ties']}/{r['losses']} p={r['p']:.4f} holm={r['p_holm']:.4f}")
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong, m = {len(rows) // len(METRICS)} moi chi so)")
