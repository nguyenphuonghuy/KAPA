"""nhom3_g2_stats.py -- nhom 3 G1 + G2 (2026-11-26). Chi numpy/scipy.

Nguon (Accuracy theo nguoi, trung binh qua 5 seed; cau hinh = dataset_phien_mang, 18 cau hinh SEED/SEED-IV):
  results/phase8_nhom3/G2b/s{1,2,3}/{filters,mismatch,revmismatch}/*.csv  (dau vao no_tta, bn_cum, bn_ema05, bn_ema20, bn_cum_b1)
  results/phase8_nhom3/G2/tp_eval.csv (hoan vi trial: bn_adapt, bn_ema05, bn_ema20, bn_cum_b1; scripts/analysis/nhom3_tp_eval.py)
  results/phase6_e7/X6/x6_eval.csv (hoan vi trial: CumBN none va KaPA)
  BN-Adapt dong theo trial: results/phase2/filters, results/phase5_e6/s{2,3}/filters (order, input bn_adapt, none)
Dong: order, shuf, xshuf (khong khop), xorder (chieu nguoc), tperm (trung binh 3 hoan vi trial).
Phep so co du doan chieu (ho Holm rieng, ghi truoc):
  G1  tperm  KaPA(CumBN) - BN-Adapt                (+1)
  G2  order  CumBN - EMA0,05, CumBN - EMA0,2         (+1)
  G2  order  KaPA(X) - X voi X = EMA0,05, EMA0,2, CumBN B=1 (+1)
Mo ta (khong vao ho): CumBN B=1 - CumBN (du doan |chenh| <= 0,01), cac dau vao tren cac dong khac, KaPA(X) - CumBN.
Wilcoxon hai phia theo nguoi, KTC 95% bootstrap phan vi 2000 lan rng(0). Ra results/phase8_nhom3/G2/g2_stats.csv, tu choi ghi de.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(R, "results/phase8_nhom3/G2/g2_stats.csv")
if os.path.exists(OUT):
    raise FileExistsError(OUT)
NAME = re.compile(r"^(SEED.*?_(?:eegnet|deepconvnet|shallowconvnet))_seed(\d+)_filters\.csv$")
D = defaultdict(dict)  # (cfg, stream, input, filter) -> {(sid, seed): acc}
K = "kapa_momd_n32"


def put(cfg, stream, inp, filt, sid, seed, v):
    k, key = (cfg, stream, inp, filt), (sid, seed)
    if key in D[k] and abs(D[k][key] - v) > 1e-6:
        raise RuntimeError(f"mau thuan {k} {key}")
    D[k][key] = v


for s in (1, 2, 3):
    base = os.path.join(R, f"results/phase8_nhom3/G2b/s{s}")
    for sub, stream_of in (("filters", None), ("mismatch", "xshuf"), ("revmismatch", "xorder")):
        for f in glob.glob(os.path.join(base, sub, "*_filters.csv")):
            m = NAME.match(os.path.basename(f))
            if not m:
                continue
            for r in csv.DictReader(open(f)):
                st = r["scenario"] if stream_of is None else stream_of
                put(m.group(1), st, r["input"].replace("_shuf", ""), r["filter"], r["subject_id"], int(m.group(2)), float(r["acc"]))
    for d in ([f"results/phase2/filters"] if s == 1 else [f"results/phase5_e6/s{s}/filters"]):
        for f in glob.glob(os.path.join(R, d, f"SEED*_s{s}_*_filters.csv")):
            m = NAME.match(os.path.basename(f))
            for r in csv.DictReader(open(f)):
                if r["scenario"] == "order" and r["input"] == "bn_adapt" and r["filter"] == "none":
                    put(m.group(1), "order", "bn_adapt", "none", r["subject_id"], int(m.group(2)), float(r["acc"]))
for r in csv.DictReader(open(os.path.join(R, "results/phase8_nhom3/G2/tp_eval.csv"))):
    put(r["cfg"], "tp_" + r["perm"], r["input"], r["filter"], r["subject_id"], int(r["seed"]), float(r["acc"]))
for r in csv.DictReader(open(os.path.join(R, "results/phase6_e7/X6/x6_eval.csv"))):
    if r["perm"] != "any" and r["filter"] in ("none", K):
        put(r["cfg"], "tp_" + r["perm"], "bn_cum", r["filter"], r["subject_id"], int(r["seed"]), float(r["acc"]))


def subj(cfg, stream, inp, filt):
    if stream == "tperm":
        parts = [subj(cfg, f"tp_tperm{k}", inp, filt) for k in (1, 2, 3)]
        if any(p is None for p in parts):
            return None
        return {s: float(np.mean([p[s] for p in parts])) for s in parts[0]}
    X = D.get((cfg, stream, inp, filt))
    if not X:
        return None
    by = defaultdict(list)
    for (sid, seed), v in X.items():
        by[sid].append(v)
    assert all(len(v) == 5 for v in by.values()), (cfg, stream, inp, filt)
    return {s: float(np.mean(v)) for s, v in by.items()}


CFG = sorted({k[0] for k in D if k[1] == "order" and k[2] == "bn_ema05"})
assert len(CFG) == 18, CFG
rows = []


def comp(exp, stream, a, b, pred):
    """a, b = (input, filter)."""
    for cfg in CFG:
        A, B = subj(cfg, stream, *a), subj(cfg, stream, *b)
        lab = dict(exp=exp, stream=stream, a="/".join(a), b="/".join(b), cfg=cfg, pred=pred)
        if A is None or B is None:
            rows.append(dict(lab, note="THIEU")); continue
        sids = sorted(set(A) & set(B), key=int)
        assert len(sids) == 15, (cfg, stream, a, b, len(sids))
        d = np.array([A[s] - B[s] for s in sids])
        rng = np.random.default_rng(0)
        bt = [d[rng.integers(0, 15, 15)].mean() for _ in range(2000)]
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        rows.append(dict(lab, n=15, delta=round(float(d.mean()), 4), ci_lo=round(float(np.percentile(bt, 2.5)), 4),
                         ci_hi=round(float(np.percentile(bt, 97.5)), 4), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=p,
                         note=""))


CB, BA = ("bn_cum", "none"), ("bn_adapt", "none")
NEW = ("bn_ema05", "bn_ema20", "bn_cum_b1")
comp("G1", "tperm", ("bn_cum", K), BA, +1)
comp("G1", "tperm", CB, BA, 0)
comp("G1", "order", ("bn_cum", K), BA, 0)
for x in ("bn_ema05", "bn_ema20"):
    comp("G2", "order", CB, (x, "none"), +1)
for x in NEW:
    comp("G2", "order", (x, K), (x, "none"), +1)
comp("G2", "order", ("bn_cum_b1", "none"), CB, 0)
for st in ("shuf", "xshuf", "xorder", "tperm"):
    for x in NEW:
        comp("G2", st, CB, (x, "none"), 0)
        comp("G2", st, (x, K), (x, "none"), 0)
for st in ("order", "shuf", "xshuf", "xorder", "tperm"):
    for x in NEW:
        comp("G2", st, (x, K), ("bn_cum", K), 0)
for x in NEW:
    comp("G2", "order", (x, "none"), BA, 0)
    comp("G2", "tperm", (x, "none"), BA, 0)


def holm(ps):
    o = np.argsort(ps, kind="mergesort"); adj = np.empty(len(ps)); run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - j) * ps[i])); adj[i] = run
    return adj


for exp in ("G1", "G2"):
    fam = [r for r in rows if r["exp"] == exp and r["pred"] != 0 and "p" in r]
    for r, a in zip(fam, holm(np.array([r["p"] for r in fam]))):
        r["p_holm"] = round(float(a), 6); r["m_family"] = len(fam)
for r in rows:
    if "p" in r:
        r["p"] = round(r["p"], 6)
cols = ["exp", "stream", "a", "b", "cfg", "pred", "n", "delta", "ci_lo", "ci_hi", "wins", "losses", "p", "p_holm", "m_family", "note"]
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT} ({len(rows)} dong, THIEU {sum(r['note'] == 'THIEU' for r in rows)})")
