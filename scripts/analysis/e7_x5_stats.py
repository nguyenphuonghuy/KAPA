"""e7_x5_stats.py -- E7 X5 (2026-11-23): Accuracy theo co batch B (phien 1 SEED/SEED-IV, 6 cau hinh x 5 seed).
B = 8, 16, 64: results/phase6_e7/X5/filt_b{B}/filters/*_filters.csv (chon lai tren nguoi kiem dinh voi cung B; scenario order).
B = 32: results/phase2/{filters,filters_kapad,filters_llr} (dump goc).
Du doan ghi truoc: KaPA - CumBN va KaPA - No-TTA giu dau duong o moi B; BN-Adapt kem hon khi B nho.
Bao: theo B va cau hinh, Accuracy trung binh (qua seed roi qua nguoi) cua No-TTA, BN-Adapt, CumBN, HMM co dinh, OATTA-LLR, KaPA;
KaPA - CumBN, KaPA - No-TTA voi KTC bootstrap 2000 lan rng(0) va Wilcoxon (Holm trong ho du doan: 4 B x 6 cau hinh x 2 = 48);
do nhin truoc toi da (B - 1) x 4 s. Ra results/phase6_e7/X5/x5_stats.csv (tu choi ghi de). Chi numpy/scipy."""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(R, "results/phase6_e7/X5/x5_stats.csv")
if os.path.exists(OUT):
    raise FileExistsError(OUT)
SRC = {8: ["results/phase6_e7/X5/filt_b8/filters"], 16: ["results/phase6_e7/X5/filt_b16/filters"],
       64: ["results/phase6_e7/X5/filt_b64/filters"],
       32: ["results/phase2/filters", "results/phase2/filters_kapad", "results/phase2/filters_llr"]}
WANT = {("no_tta", "none"): "No-TTA", ("bn_adapt", "none"): "BN-Adapt", ("bn_cum", "none"): "CumBN",
        ("bn_cum", "sticky"): "HMM co dinh", ("bn_cum", "oatta_llr"): "OATTA-LLR", ("bn_cum", "kapa_momd_n32"): "KaPA"}
PAT = re.compile(r"^(SEED(?:_IV)?_s1_(?:eegnet|deepconvnet|shallowconvnet))_seed(\d+)_filters\.csv$")
V = defaultdict(lambda: defaultdict(list))  # (B, cfg, method) -> sid -> [acc]
for B, dirs in SRC.items():
    seen = set()
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(R, d, "*_filters.csv"))):
            m = PAT.match(os.path.basename(f))
            if not m:
                continue
            cfg, seed = m.group(1), int(m.group(2))
            for r in csv.DictReader(open(f)):
                k = (r["input"], r["filter"])
                if r["scenario"] == "order" and k in WANT:
                    key = (B, cfg, WANT[k], r["subject_id"], seed)
                    if key in seen:
                        continue
                    seen.add(key)
                    V[(B, cfg, WANT[k])][r["subject_id"]].append(float(r["acc"]))
cfgs = sorted({k[1] for k in V})
assert len(cfgs) == 6, cfgs
for B in SRC:
    for cfg in cfgs:
        for meth in WANT.values():
            L = V[(B, cfg, meth)]
            assert len(L) == 15 and all(len(x) == 5 for x in L.values()), (B, cfg, meth, len(L), [len(x) for x in L.values()])
mean = lambda B, c, m: {s: float(np.mean(v)) for s, v in V[(B, c, m)].items()}
rows = []
for B in sorted(SRC):
    for cfg in cfgs:
        acc = {m: float(np.mean(list(mean(B, cfg, m).values()))) for m in WANT.values()}
        for a, b in (("KaPA", "CumBN"), ("KaPA", "No-TTA"), ("CumBN", "No-TTA"), ("BN-Adapt", "No-TTA")):
            A, Bb = mean(B, cfg, a), mean(B, cfg, b)
            sids = sorted(A, key=int)
            d = np.array([A[s] - Bb[s] for s in sids])
            rng = np.random.default_rng(0)
            bt = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            rows.append(dict(B=B, lookahead_s=(B - 1) * 4, cfg=cfg, comparison=f"{a} - {b}",
                             pred=1 if (a, b) in (("KaPA", "CumBN"), ("KaPA", "No-TTA")) else 0,
                             delta=round(float(d.mean()), 4), ci_lo=round(float(np.percentile(bt, 2.5)), 4),
                             ci_hi=round(float(np.percentile(bt, 97.5)), 4), wins=int((d > 0).sum()),
                             p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0, **{f"acc_{m}": round(v, 4) for m, v in acc.items()}))
F = [r for r in rows if r["pred"] == 1]
o = sorted(range(len(F)), key=lambda i: F[i]["p"])
run = 0.0
for j, i in enumerate(o):
    run = max(run, min(1.0, (len(F) - j) * F[i]["p"]))
    F[i]["p_holm"] = run
    F[i]["m_family"] = len(F)
keys = list(rows[0].keys()) + ["p_holm", "m_family"]
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in keys})
for c in ("KaPA - CumBN", "KaPA - No-TTA", "CumBN - No-TTA", "BN-Adapt - No-TTA"):
    for B in sorted(SRC):
        Q = [r for r in rows if r["B"] == B and r["comparison"] == c]
        print(f"{c:18s} B={B:2d} (nhin truoc {(B - 1) * 4:3d}s) d {min(r['delta'] for r in Q):+.3f}..{max(r['delta'] for r in Q):+.3f} "
              f"duong {sum(r['delta'] > 0 for r in Q)}/6 CI>0 {sum(r['ci_lo'] > 0 for r in Q)}/6 CI<0 {sum(r['ci_hi'] < 0 for r in Q)}/6"
              + (f" Holm {sum(r['p_holm'] < 0.05 for r in Q)}/6" if Q[0]["pred"] else ""))
for B in sorted(SRC):
    Q = [r for r in rows if r["B"] == B and r["comparison"] == "KaPA - CumBN"]
    print(f"B={B:2d} Acc TB 6 cau hinh: " + ", ".join(f"{m} {np.mean([r['acc_' + m] for r in Q]):.3f}" for m in WANT.values()))
print("[SUCCESS]", OUT)
