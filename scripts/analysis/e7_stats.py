"""e7_stats.py -- E7 (2026-11-23): thong ke X1-X4, X6 theo du doan ghi lai truoc.
X5 xu ly rieng (e7_x5_stats.py) vi can chon lai theo tung B. Chi numpy/scipy.

Nguon (Accuracy, Balanced Accuracy theo nguoi; moi cau hinh = dataset_phien_mang; trung binh qua seed theo nguoi):
  order / shuf : *_filters.csv (scenario order, input bn_cum | scenario shuf, input bn_cum_shuf; No-TTA = order/no_tta/none)
  xshuf        : mismatch (chon tren dong theo trial, kiem thu xao tron), input bn_cum_shuf
  xorder       : revmismatch X1 (chon tren dong xao tron, kiem thu theo trial), input bn_cum
  prefix32, blocks (trung binh block2/4/8/16), trunc8, o2s : *_probe.csv (kind variant/prefix, input bn_cum, CumBN that)
Phep so A - B: Wilcoxon dau-hang hai phia theo nguoi; KTC 95% bootstrap phan vi 2000 lan, rng(0); Holm trong ho cua tung
thi nghiem (chi cac phep so CO du doan chieu). Phep so khong du doan chieu: bao kem, khong vao ho.
Ra OUT_CSV (mac dinh results/phase6_e7/e7_stats.csv), tu choi ghi de.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(R, os.environ.get("OUT_CSV", "results/phase6_e7/e7_stats.csv"))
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


def subj(cfg, stream, filt, m="acc"):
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
SIV = [c for c in SEEDCFG if c.startswith("SEED_IV")]
# X1 chieu nguoc
for b in ("sticky", "lds", "oatta", "none"):
    comp("X1", "xorder", K, b, +1, SEEDCFG)
for b in ("oatta_llr", "hmm_bma", "kadapt"):
    comp("X1", "xorder", K, b, 0, ALLCFG)
# X2 doi thu HMM thich nghi
comp("X2", "prefix32", K, "hmm_bma", -1, SIV)
for st in ("order", "shuf", "xshuf", "xorder", "blocks", "trunc8", "o2s", "prefix32"):
    comp("X2", st, K, "hmm_bma", 0, ALLCFG if st != "prefix32" else [c for c in ALLCFG if c not in SIV])
for st in ("order", "xshuf", "xorder", "blocks", "trunc8", "o2s", "prefix32"):
    comp("X2", st, "hmm_bma", "oatta_llr", 0, ALLCFG)
# X3 cat bo
comp("X3", "xshuf", K, "kapa_abl_noc", +1, SEEDCFG)
comp("X3", "prefix32", K, "kapa_abl_nopr", +1, SEEDCFG)
comp("X3", "order", K, "kapa_abl_k1", +1, [c for c in SIV if "eegnet" in c])
comp("X3", "shuf", K, "kapa_abl_noz", 0, SEEDCFG, note="du doan KaPA >= ban cat bo, khong du doan y nghia")
for ab in ("kapa_abl_noc", "kapa_abl_noz", "kapa_abl_nopr", "kapa_abl_k1"):
    for st in ("order", "shuf", "xshuf", "xorder", "blocks", "trunc8", "o2s", "prefix32"):
        comp("X3", st, K, ab, 0, ALLCFG, note="bao kem")
# X4 do nhay (chi bao kem; du doan la nguong do lon, xu ly o phan tom tat)
for v in ("kapa_s_eta001", "kapa_s_eta005", "kapa_s_n016", "kapa_s_n064", "kapa_s_d005", "kapa_s_d02", "kapa_s_z1", "kapa_s_z3"):
    for st in ("order", "shuf", "xshuf", "xorder"):
        comp("X4", st, v, K, 0, SEEDCFG, note="bien the - KaPA goc")
    comp("X4", "order", v, "no_tta", 0, SEEDCFG, note="bien the - No-TTA")
    comp("X4", "xshuf", v, "sticky", 0, SEEDCFG, note="bien the - HMM co dinh, khong khop")
for st in ("order", "xshuf"):
    comp("X4", st, K, "no_tta" if st == "order" else "sticky", 0, SEEDCFG, note="KaPA goc (moc)")
# Holm theo ho (chi phep so co du doan, metric acc)
for exp in ("X1", "X2", "X3"):
    F = [r for r in rows if r["exp"] == exp and r["metric"] == "acc" and r["pred"] != 0 and "p" in r]
    o = sorted(range(len(F)), key=lambda i: F[i]["p"])
    run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(F) - j) * F[i]["p"]))
        F[i]["p_holm"] = run
        F[i]["m_family"] = len(F)
        ok = run < 0.05 and np.sign(F[i]["delta"]) == F[i]["pred"]
        wrong = run < 0.05 and np.sign(F[i]["delta"]) == -F[i]["pred"]
        F[i]["outcome"] = "xac_nhan" if ok else ("sai_chieu" if wrong else "chua_phan_dinh")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
keys = ["exp", "stream", "a", "b", "cfg", "metric", "pred", "n", "delta", "ci_lo", "ci_hi", "wins", "losses", "p", "p_holm",
        "m_family", "outcome", "note"]
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in keys})
miss = [r for r in rows if r.get("note") == "THIEU"]
print(f"[INFO] {len(rows)} dong, thieu {len(miss)}", sorted({(r['exp'], r['stream'], r['a'], r['b'], r['cfg']) for r in miss})[:8])
print(f"[SUCCESS] {OUT}")
