"""e7_x6_stats.py -- E7 X6 (2026-11-23): KaPA - No-TTA, KaPA - CumBN tren dong hoan vi thu tu trial (trung binh 3 hoan vi,
5 seed, theo nguoi) so voi dong goc (hang order cua *_filters.csv). Du doan ghi truoc: hai chenh lech van duong o moi cau hinh
va lech khoi gia tri tren dong goc khong qua 0,01. Them HMM co dinh va OATTA-LLR (bao kem). Wilcoxon theo nguoi, KTC bootstrap
2000 lan rng(0), Holm trong ho du doan (36 phep so: 18 cau hinh x 2). Ra results/phase6_e7/X6/x6_stats.csv (tu choi ghi de)."""
import csv, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(R, "results/phase6_e7/X6/x6_stats.csv")
if os.path.exists(OUT):
    raise FileExistsError(OUT)
T = defaultdict(lambda: defaultdict(list))  # (cfg, filt) -> sid -> [acc...]
for r in csv.DictReader(open(os.path.join(R, "results/phase6_e7/X6/x6_eval.csv"))):
    T[(r["cfg"], r["filter"])][r["subject_id"]].append(float(r["acc"]))
O = defaultdict(lambda: defaultdict(list))  # dong goc
DIRS = {1: ["results/phase2/filters", "results/phase2/filters_kapad", "results/phase2/filters_llr"]}
for s in (2, 3):
    DIRS[s] = [f"results/phase5_e6/s{s}/{d}" for d in ("filters", "filters_kapad", "filters_llr")]
cfgs = sorted({k[0] for k in T})
assert len(cfgs) == 18
for cfg in cfgs:
    s = int(re.search(r"_s(\d)_", cfg).group(1))
    for d in DIRS[s]:
        for seed in range(2025, 2030):
            for r in csv.DictReader(open(os.path.join(R, d, f"{cfg}_seed{seed}_filters.csv"))):
                if r["scenario"] != "order":
                    continue
                if r["input"] == "bn_cum" and r["filter"] in ("none", "sticky", "oatta_llr", "kapa_momd_n32"):
                    O[(cfg, r["filter"])][(r["subject_id"], seed)] = float(r["acc"])
m = lambda D: {k: float(np.mean(v)) for k, v in D.items()}
def orig(cfg, f):
    by = defaultdict(list)
    for (sid, seed), v in O[(cfg, f)].items():
        by[sid].append(v)
    return m(by)
rows = []
for cfg in cfgs:
    K = m(T[(cfg, "kapa_momd_n32")])
    for b, fb in (("No-TTA", "no_tta"), ("CumBN", "none"), ("HMM co dinh", "sticky"), ("OATTA-LLR", "oatta_llr")):
        B = m(T[(cfg, fb)])
        sids = sorted(K, key=int)
        d = np.array([K[x] - B[x] for x in sids])
        Ko = orig(cfg, "kapa_momd_n32")
        Bo = m(T[(cfg, "no_tta")]) if fb == "no_tta" else orig(cfg, fb)
        do = np.array([Ko[x] - Bo[x] for x in sids])
        rng = np.random.default_rng(0)
        bt = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        rows.append(dict(cfg=cfg, comparison=f"KaPA - {b}", pred=1 if fb in ("no_tta", "none") else 0, delta=round(float(d.mean()), 4),
                         ci_lo=round(float(np.percentile(bt, 2.5)), 4), ci_hi=round(float(np.percentile(bt, 97.5)), 4),
                         wins=int((d > 0).sum()), p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
                         delta_orig=round(float(do.mean()), 4), shift=round(float(d.mean() - do.mean()), 4)))
F = [r for r in rows if r["pred"] == 1]
o = sorted(range(len(F)), key=lambda i: F[i]["p"]); run = 0.0
for j, i in enumerate(o):
    run = max(run, min(1.0, (len(F) - j) * F[i]["p"])); F[i]["p_holm"] = run; F[i]["m_family"] = len(F)
with open(OUT, "w", newline="") as fo:
    keys = ["cfg", "comparison", "pred", "delta", "ci_lo", "ci_hi", "wins", "p", "p_holm", "m_family", "delta_orig", "shift"]
    w = csv.DictWriter(fo, fieldnames=keys); w.writeheader(); [w.writerow({k: r.get(k, "") for k in keys}) for r in rows]
for c in ("KaPA - No-TTA", "KaPA - CumBN", "KaPA - HMM co dinh", "KaPA - OATTA-LLR"):
    Q = [r for r in rows if r["comparison"] == c]
    print(f"{c:20s} d {min(r['delta'] for r in Q):+.3f}..{max(r['delta'] for r in Q):+.3f} duong {sum(r['delta']>0 for r in Q)}/18 "
          f"CI>0 {sum(r['ci_lo']>0 for r in Q)}/18 CI<0 {sum(r['ci_hi']<0 for r in Q)}/18 "
          + (f"Holm {sum(r['p_holm']<0.05 for r in Q)}/18 " if Q[0]['pred'] else "")
          + f"|lech so voi goc| max {max(abs(r['shift']) for r in Q):.4f} tb {np.mean([r['shift'] for r in Q]):+.4f} (<=0.01: {sum(abs(r['shift'])<=0.01 for r in Q)}/18)")
print("[SUCCESS]", OUT)
