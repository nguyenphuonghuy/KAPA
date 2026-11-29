"""nhom3_g3_stats.py -- nhom 3 G3 (2026-11-26): EM truc tuyen (hmm_oem) va HMM
oracle (s tu nhan that, can tren khong kha thi) so voi KaPA va CumBN. Bo nap va ham comp() chep tu e7_stats.py (cung Wilcoxon,
bootstrap phan vi rng(0)), them nguon results/phase8_nhom3/G3/ va dong hoan vi trial (X6, trung binh 3 hoan vi = 'tperm').
Holm trong ho G3 gom cac phep so co du doan chieu. Chi numpy/scipy. Tu choi ghi de.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(R, os.environ.get("OUT_CSV", "results/phase8_nhom3/G3/g3_stats.csv"))
if os.path.exists(OUT):
    raise FileExistsError(OUT)
E = "results/phase6_e7"
SRC = {
    "filters": ["results/phase2/filters", "results/phase2/filters_kapad", "results/phase2/filters_lds", "results/phase2/filters_llr",
                "results/phase2/filters_kapa_lag1"]
               + [f"results/phase5_e6/s{s}/{d}" for s in (2, 3) for d in ("filters", "filters_kapad", "filters_lds", "filters_llr")]
               + [f"{E}/X23/{s}/filters" for s in ("s1", "s23")] + [f"{E}/X4/{s}/filters" for s in ("s1", "s23")],
    "mismatch": ["results/phase3/mismatch", "results/phase3/mismatch_kapad", "results/phase3/mismatch_llr",
                 "results/phase3/mismatch_kapa_lag1"] + [f"results/phase5_e6/s{s}/mismatch" for s in (2, 3)]
                + [f"{E}/X23/{s}/mismatch" for s in ("s1", "s23")] + [f"{E}/X4/{s}/mismatch" for s in ("s1", "s23")],
    "rev": [f"{E}/X1/s{s}" for s in (1, 2, 3)] + [f"{E}/X23/{s}/revmismatch" for s in ("s1", "s23")]
           + [f"{E}/X4/{s}/revmismatch" for s in ("s1", "s23")],
    "probe": ["results/phase4/probe_real"] + [f"results/phase5_e6/s{s}/probe" for s in (2, 3)] + [f"{E}/X23/{s}/probe" for s in ("s1", "s23")],
}
for _k, _sub in (("filters", "filters"), ("mismatch", "mismatch"), ("rev", "revmismatch"), ("probe", "probe")):
    SRC[_k] += [f"results/phase8_nhom3/G3/{s}/{_sub}" for s in ("s1", "s23")]  # nhom 3 G3: hmm_oem
NAME = re.compile(r"^(.+?)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_(filters|probe)\.csv$")
D = defaultdict(dict)  # (cfg, stream, filter, metric) -> {(sid, seed): value}


def put(cfg, stream, filt, sid, seed, r):
    for m in ("acc", "bal"):
        k = (cfg, stream, filt, m)
        key = (sid, seed)
        v = float(r[m])
        if key in D[k] and abs(D[k][key] - v) > 1e-6:
            raise RuntimeError(f"mau thuan {k} {key} {D[k][key]} {v}")
        D[k][key] = v


for kind, dirs in SRC.items():
    for d in dirs:
        for f in glob.glob(os.path.join(R, d, "*.csv")):
            m = NAME.match(os.path.basename(f))
            if not m:
                continue
            cfg, seed = f"{m.group(1)}_{m.group(2)}", int(m.group(3))
            for r in csv.DictReader(open(f)):
                sid = r["subject_id"]
                if kind == "filters":
                    if r["scenario"] == "order" and r["input"] == "bn_cum":
                        put(cfg, "order", r["filter"], sid, seed, r)
                    elif r["scenario"] == "order" and r["input"] == "no_tta" and r["filter"] == "none":
                        put(cfg, "order", "no_tta", sid, seed, r)
                    elif r["scenario"] == "shuf" and r["input"] == "bn_cum_shuf":
                        put(cfg, "shuf", r["filter"], sid, seed, r)
                elif kind == "mismatch" and r["input"] == "bn_cum_shuf":
                    put(cfg, "xshuf", r["filter"], sid, seed, r)
                elif kind == "rev" and r["input"] == "bn_cum":
                    put(cfg, "xorder", r["filter"], sid, seed, r)
                elif kind == "probe" and r["input"] == "bn_cum" and r["hp"] == "sel":
                    v = r["variant"]
                    if v in ("prefix32", "trunc8", "o2s") or v in ("block2", "block4", "block8", "block16"):
                        put(cfg, v, r["filter"], sid, seed, r)

for r in csv.DictReader(open(os.path.join(R, "results/phase8_nhom3/G3/oracle_eval.csv"))):
    st = r["stream"] if r["stream"] in ("order", "xshuf") else "tp_" + r["stream"]
    put(r["cfg"], st, "hmm_oracle", r["subject_id"], int(r["seed"]), r)
for r in csv.DictReader(open(os.path.join(R, "results/phase6_e7/X6/x6_eval.csv"))):
    if r["perm"] != "any":
        put(r["cfg"], "tp_" + r["perm"], r["filter"], r["subject_id"], int(r["seed"]), r)


def subj(cfg, stream, filt, m="acc"):
    if stream == "tperm":
        parts = [subj(cfg, f"tp_tperm{k}", filt, m) for k in (1, 2, 3)]
        if any(p is None for p in parts):
            return None
        return {s: np.mean([p[s] for p in parts]) for s in parts[0]}
    if stream == "blocks":
        parts = [subj(cfg, f"block{b}", filt, m) for b in (2, 4, 8, 16)]
        if any(p is None for p in parts):
            return None
        return {s: np.mean([p[s] for p in parts]) for s in parts[0]}
    X = D.get((cfg, stream, filt, m))
    if not X:
        return None
    by = defaultdict(list)
    for (sid, seed), v in X.items():
        by[sid].append(v)
    return {s: float(np.mean(v)) for s, v in by.items()}


SEEDCFG = sorted({k[0] for k in D if k[0].startswith("SEED")})
assert len(SEEDCFG) == 18, SEEDCFG
ALLCFG = sorted({k[0] for k in D})
rows = []


def comp(exp, stream, a, b, sign, cfgs, note=""):
    for cfg in cfgs:
        for m in ("acc", "bal"):
            A, B = subj(cfg, stream, a, m), subj(cfg, stream, b, m)
            if A is None or B is None:
                rows.append(dict(exp=exp, stream=stream, a=a, b=b, cfg=cfg, metric=m, pred=sign, note="THIEU"))
                continue
            sids = sorted(set(A) & set(B), key=lambda x: int(x))
            d = np.array([A[s] - B[s] for s in sids])
            rng = np.random.default_rng(0)
            bt = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            rows.append(dict(exp=exp, stream=stream, a=a, b=b, cfg=cfg, metric=m, pred=sign, n=len(d),
                             delta=round(float(d.mean()), 4), ci_lo=round(float(np.percentile(bt, 2.5)), 4),
                             ci_hi=round(float(np.percentile(bt, 97.5)), 4), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                             p=p, note=note))


K = "kapa_momd_n32"
SEEDCFG = [c for c in SEEDCFG]
# du doan ghi truoc: oracle >= KaPA tren dong theo trial; oem kem KaPA o 32 cua so dau
comp("G3", "order", "hmm_oracle", K, +1, SEEDCFG)
comp("G3", "prefix32", K, "hmm_oem", +1, SEEDCFG)
# xshuf: oem khong kem CumBN qua 0,01 (kiem bang KTC, khong vao Holm); con lai mo ta
for st in ("order", "shuf", "xshuf", "xorder", "blocks", "trunc8", "o2s", "prefix32"):
    comp("G3", st, K, "hmm_oem", 0, SEEDCFG)
    comp("G3", st, "hmm_oem", "none", 0, SEEDCFG)
for st in ("xshuf", "tperm"):
    comp("G3", st, "hmm_oracle", K, 0, SEEDCFG)
    comp("G3", st, "hmm_oracle", "none", 0, SEEDCFG)
comp("G3", "order", "hmm_oracle", "none", 0, SEEDCFG)
comp("G3", "order", "hmm_oracle", "sticky", 0, SEEDCFG)


def holm(ps):
    o = np.argsort(ps, kind="mergesort"); adj = np.empty(len(ps)); run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - j) * ps[i])); adj[i] = run
    return adj


fam = [r for r in rows if r.get("pred") not in (0, None) and r["metric"] == "acc" and "p" in r]
for r, a in zip(fam, holm(np.array([r["p"] for r in fam]))):
    r["p_holm"] = round(float(a), 6)
for r in rows:
    if "p" in r:
        r["p"] = round(float(r["p"]), 6)
cols = ["exp", "stream", "a", "b", "cfg", "metric", "pred", "n", "delta", "ci_lo", "ci_hi", "wins", "losses", "p", "p_holm", "note"]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT} ({len(rows)} dong, ho Holm m = {len(fam)})")
