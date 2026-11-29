"""phase1_aggregate.py -- tong hop ket qua phase1_filters.py (r2) theo bo du lieu x mang.
Don vi doc lap = nguoi kiem thu: Acc cua moi nguoi lay trung binh qua cac seed, roi Wilcoxon hai phia
cua dAcc so voi (order, no_tta, none). p chua hieu chinh (tham do). Chi numpy/scipy/csv.
Bien moi truong: IN_DIR (thu muc *_filters.csv), OUT_CSV (tu choi ghi de).
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

IN_DIR = os.environ["IN_DIR"]
OUT_CSV = os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
BASE = ("order", "no_tta", "none")
ROWS = [("order", "no_tta", "oatta"), ("order", "no_tta", "kadapt"), ("order", "bn_adapt", "none"),
        ("order", "bn_cum", "none"), ("order", "bn_cum", "sticky"), ("order", "bn_cum", "oatta"),
        ("order", "bn_cum", "kadapt"),
        ("shuf", "no_tta", "oatta"), ("shuf", "no_tta", "kadapt"), ("shuf", "bn_adapt_shuf", "none"),
        ("shuf", "bn_cum_shuf", "none"), ("shuf", "bn_cum_shuf", "sticky"), ("shuf", "bn_cum_shuf", "oatta"),
        ("shuf", "bn_cum_shuf", "kadapt")]
# Pha 2: baseline khong i.i.d. (co/khong kadapt), ca hai kich ban; dump cu khong co thi bo qua
for _m in ("rotta", "note", "note_iabn", "unmix"):
    for _f in ("none", "kadapt"):
        ROWS += [("order", _m, _f), ("shuf", _m + "_shuf", _f)]
# acc[(ds, bb)][(scen, inp, filt)][sid] -> list qua seed
acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for f in sorted(glob.glob(os.path.join(IN_DIR, "*_filters.csv"))):
    m = re.match(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv", os.path.basename(f))
    if not m:
        raise ValueError(f)
    key = (m.group(1), m.group(2))
    for r in csv.DictReader(open(f)):
        acc[key][(r["scenario"], r["input"], r["filter"])][r["subject_id"]].append(float(r["acc"]))
out = []
for key in sorted(acc):
    A = acc[key]
    sids = sorted(A[BASE])
    nseed = {len(v) for v in A[BASE].values()}
    base = np.array([np.mean(A[BASE][s]) for s in sids])
    print(f"\n### {key[0]} {key[1]}  n_nguoi={len(sids)} seed={sorted(nseed)}  No-TTA acc={base.mean():.3f}")
    for k in ROWS:
        if k not in A:
            continue
        if sorted(A[k]) != sids or {len(v) for v in A[k].values()} != nseed:
            raise RuntimeError(f"{key} {k}: thieu nguoi/seed")
        v = np.array([np.mean(A[k][s]) for s in sids])
        d = v - base
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        print(f"  {k[0]:5s} {k[1]:13s} {k[2]:6s} acc={v.mean():.3f} dAcc={d.mean():+.3f} "
              f"thang={int((d > 0).sum())}/{len(d)} p={p:.4f}")
        out.append(dict(dataset=key[0], backbone=key[1], n_subj=len(sids), n_seed=max(nseed), scenario=k[0],
                        input=k[1], filter=k[2], acc=round(v.mean(), 4), base_acc=round(base.mean(), 4),
                        dacc=round(d.mean(), 4), wins=int((d > 0).sum()), p=round(p, 5)))
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(out[0].keys()))
    w.writeheader(); w.writerows(out)
print(f"[SUCCESS] {OUT_CSV}")
