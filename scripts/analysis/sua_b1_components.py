"""sua_b1_components.py -- B1: bang thanh phan cua KaPA.

Phan tich SAU khi thay ket qua (mo ta, khong goi la xac nhan). Nguon: *_probe.csv cua phase4_probe.py chay voi CumBN that
(REAL_DIR) trong PROBE_DIRS (':'). Cac lan chay khac nhau duoc ghep theo khoa (dump, bien the, bo loc, nguoi); cung khoa
phai cung gia tri, lech la dung. Chi dau vao bn_cum, kind=variant/prefix, sieu tham so da chon tren dong kiem dinh theo trial.
Dong: order, shuf0 (= khong khop, xshuf), block16/8/4/2, trunc8, o2s, prefix32.
Doi thu: kadapt (bien the khuech dai), kapa_lag1_n32 (bo tre hai), kapa_abl_k1 (kappa tre mot), kapa_abl_noc (khong tru muc
ngau nhien), kapa_abl_noz (khong dieu chuan nhieu), kapa_abl_nopr (khong tien nghiem), hmm_oem (EM truc tuyen), none (CumBN),
oatta_llr, hmm_bma. Cau hinh: SEED, SEED-IV x phien 1-3 x 3 mang = 18.
Don vi = nguoi (trung binh qua seed). Delta = KaPA - doi thu; KTC 95% bootstrap theo nguoi (CI_BOOT lan,
np.random.default_rng(0)); Wilcoxon hai phia; Holm trong moi ho (doi thu x dong, 18 cau hinh). Them muc theo nguoi: gop
6 hoac 9 cau hinh cua mot bo du lieu, Wilcoxon tren 15 nguoi, Holm trong moi ho (doi thu x dong, 2 bo du lieu).
Ra OUT_DIR/b1_components.csv, OUT_DIR/b1_person.csv (tu choi ghi de). numpy/scipy.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

PROBE_DIRS = [d for d in os.environ["PROBE_DIRS"].split(":") if d]
OUT = os.environ["OUT_DIR"]
CI_BOOT = int(os.environ.get("CI_BOOT", "2000"))
os.makedirs(OUT, exist_ok=True)
for f in ("b1_components.csv", "b1_person.csv"):
    if os.path.exists(os.path.join(OUT, f)):
        raise FileExistsError(os.path.join(OUT, f))
PROP = "kapa_momd_n32"
COMPS = ["kadapt", "kapa_lag1_n32", "kapa_abl_k1", "kapa_abl_noc", "kapa_abl_noz", "kapa_abl_nopr", "hmm_oem",
         "none", "oatta_llr", "hmm_bma"]
STREAMS = ["order", "shuf0", "block16", "block8", "block4", "block2", "trunc8", "o2s", "prefix32"]
SEEDS = [2025, 2026, 2027, 2028, 2029]
PAT = re.compile(r"(SEED_IV|SEED)_s([123])_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_probe\.csv")
EXPECTED = {(ds, s, bb) for ds in ("SEED", "SEED_IV") for s in "123" for bb in ("eegnet", "deepconvnet", "shallowconvnet")}

V = {}
IDX = defaultdict(lambda: defaultdict(dict))  # (cfg, stream, filter) -> sid -> seed -> acc
for d in PROBE_DIRS:
    fs = glob.glob(os.path.join(d, "*_probe.csv"))
    if not fs:
        raise FileNotFoundError(f"khong co *_probe.csv trong {d}")
    for f in fs:
        m = PAT.fullmatch(os.path.basename(f))
        if not m:
            continue
        cfg, seed = (m.group(1), m.group(2), m.group(3)), int(m.group(4))
        for r in csv.DictReader(open(f)):
            if r["input"] != "bn_cum" or r["kind"] not in ("variant", "prefix") or r["variant"] not in STREAMS:
                continue
            if r["filter"] not in COMPS + [PROP]:
                continue
            if r["hp"] != "sel":
                raise RuntimeError(f"hp != sel: {f}")
            k = (cfg, r["variant"], r["filter"], r["subject_id"], seed)
            x = (float(r["acc"]), float(r["bal"]))
            if not all(np.isfinite(x)):
                raise RuntimeError(f"khong huu han: {k} ({f})")
            if k in V and max(abs(V[k][0] - x[0]), abs(V[k][1] - x[1])) > 1e-9:
                raise RuntimeError(f"lech giua cac lan chay: {k} {V[k]} {x} ({f})")
            V[k] = x
            IDX[(cfg, r["variant"], r["filter"])][r["subject_id"]][seed] = x[0]


def subj(cfg, st, flt):
    D = IDX.get((cfg, st, flt))
    if not D:
        raise RuntimeError(f"thieu {cfg} {st} {flt}")
    out = {}
    for sid, d in D.items():
        if sorted(d) != SEEDS:
            raise RuntimeError(f"{cfg} {st} {flt} nguoi {sid}: seed {sorted(d)}")
        out[sid] = float(np.mean([d[s] for s in SEEDS]))
    return out


def boot(d):
    bi = np.random.default_rng(0).integers(0, len(d), size=(CI_BOOT, len(d)))
    bm = d[bi].mean(axis=1)
    return float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


def holm(ps):
    order = np.argsort(ps, kind="mergesort")
    adj, run = np.empty(len(ps)), 0.0
    for j, o in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[o]))
        adj[o] = run
    return adj


CFGS = sorted({k[0] for k in V})
if set(CFGS) != EXPECTED:
    raise RuntimeError(f"tap cau hinh khac 18 cau hinh du kien: {sorted(set(CFGS) ^ EXPECTED)}")
CANON = {}
rows, prow = [], []
for comp in COMPS:
    for st in STREAMS:
        fam, pfam = [], []
        per_ds = defaultdict(lambda: defaultdict(list))
        for cfg in CFGS:
            a, b = subj(cfg, st, PROP), subj(cfg, st, comp)
            sids = sorted(a, key=int)
            if len(sids) != 15 or set(a) != set(b) or CANON.setdefault(cfg[0], set(sids)) != set(sids):
                raise RuntimeError(f"{cfg} {st} {comp}: tap nguoi lech")
            d = np.array([a[s] - b[s] for s in sids])
            for s, x in zip(sids, d):
                per_ds[cfg[0]][s].append(x)
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            if not np.isfinite(p):
                raise RuntimeError(f"p khong huu han {cfg} {st} {comp}")
            lo, hi = boot(d)
            fam.append(len(rows))
            rows.append(dict(comparator=comp, stream=st, dataset=cfg[0], session=cfg[1], backbone=cfg[2],
                             kapa=round(float(np.mean([a[s] for s in sids])), 4), delta=round(float(d.mean()), 4),
                             ci_lo=round(lo, 4), ci_hi=round(hi, 4), wins=int((d > 0).sum()),
                             losses=int((d < 0).sum()), p=p))
        if len(fam) != 18:
            raise RuntimeError(f"ho {comp} {st} co {len(fam)} phep so")
        if fam:
            adj = holm(np.array([rows[i]["p"] for i in fam]))
            for i, q in zip(fam, adj):
                rows[i]["sig"] = int(q < 0.05)
                rows[i]["p_holm"], rows[i]["m_family"] = round(float(q), 6), len(fam)
                rows[i]["p"] = round(rows[i]["p"], 6)
        for ds, D in sorted(per_ds.items()):
            if len({len(v) for v in D.values()}) != 1 or set(D) != CANON[ds]:
                raise RuntimeError(f"gop theo nguoi lech {comp} {st} {ds}")
            d = np.array([np.mean(v) for _, v in sorted(D.items(), key=lambda t: int(t[0]))])
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            lo, hi = boot(d)
            pfam.append(len(prow))
            prow.append(dict(comparator=comp, stream=st, dataset=ds, n_cfg=len(next(iter(D.values()))),
                             delta=round(float(d.mean()), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                             wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=p))
        if pfam:
            adj = holm(np.array([prow[i]["p"] for i in pfam]))
            for i, q in zip(pfam, adj):
                prow[i]["sig"] = int(q < 0.05)
                prow[i]["p_holm"], prow[i]["m_family"] = round(float(q), 6), len(pfam)
                prow[i]["p"] = round(prow[i]["p"], 6)

for name, R in (("b1_components.csv", rows), ("b1_person.csv", prow)):
    with open(os.path.join(OUT, name), "x", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(R[0].keys()))
        w.writeheader()
        w.writerows(R)
for comp in COMPS:
    line = []
    for st in STREAMS:
        q = [r for r in rows if r["comparator"] == comp and r["stream"] == st]
        if q:
            line.append(f"{st}:{min(r['delta'] for r in q):+.3f}..{max(r['delta'] for r in q):+.3f}"
                        f"(+{sum(r['sig'] and r['delta'] > 0 for r in q)}/-"
                        f"{sum(r['sig'] and r['delta'] < 0 for r in q)})")
    print(comp, " ".join(line))
print(f"[SUCCESS] {OUT} ({len(rows)} + {len(prow)} dong)")
