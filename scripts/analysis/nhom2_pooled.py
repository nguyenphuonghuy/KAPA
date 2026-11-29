"""nhom2_pooled.py -- nhom 2 (2026-11-26). Chi numpy/scipy.

P5 pooled_person.csv: 12 hoac 18 cau hinh dung chung 15 nguoi moi bo du lieu, nen khong doc lap. Voi moi phep so,
   lay vecto chenh lech theo nguoi d cua tung cau hinh (results/phase7_nhom2/dvec_*.npz, ghi boi nhom2_bca.py, da kiem trung file
   goc), trung binh qua cac cau hinh cua cung bo du lieu (mang x phien) -> 15 so moi nguoi -> Wilcoxon hai phia, KTC 95% BCa.
   Holm trong tung ho: xac nhan phien 2-3 (7 phep so x 2 bo du lieu, m = 14), No-TTA phien 2-3 (4 x 2, m = 8),
   hoan vi trial X6 (2 phep so co du doan x 2, m = 4). Nguoi xep theo int(id) o moi script nguon nen ghep theo vi tri.
P6 x6_composition.csv: moi thu tu trial (goc + 3 hoan vi) cua tung bo du lieu x phien: nhan ba trial dau (giong nhau
   cho moi nguoi), so lop khac nhau, va trung binh theo nguoi (qua mang, seed) cua CumBN - No-TTA, KaPA - No-TTA, KaPA - CumBN.
   Spearman giua so lop khac nhau cua ba trial dau va CumBN - No-TTA qua cac thu tu (don vi = thu tu x bo du lieu x phien).
Ra results/phase7_nhom2/, tu choi ghi de.
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr, wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(R, "scripts", "common"))
sys.path.insert(0, os.path.join(R, "scripts", "analysis"))
from stream_variants import trial_perms  # noqa: E402

OUTD = os.path.join(R, "results/phase7_nhom2")
from scipy.special import ndtr, ndtri  # noqa: E402,F401 (dung trong bca)
src = open(os.path.join(R, "scripts/analysis/nhom2_bca.py")).read()
exec(compile(src[src.index("def bca("):src.index("summary = []")], "nhom2_bca_fn", "exec"))  # bca(), status() dung chung


def out(name):
    p = os.path.join(OUTD, name)
    if os.path.exists(p):
        raise FileExistsError(p)
    return p


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps, kind="mergesort"); adj = np.empty(len(ps)); run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - j) * ps[i])); adj[i] = run
    return adj


def pooled(tag, rows_csv, npz, sel, key, nexp):
    Rw = list(csv.DictReader(open(os.path.join(OUTD, rows_csv))))
    D = np.load(os.path.join(OUTD, npz))
    G = defaultdict(list)
    for r in Rw:
        if sel(r):
            G[key(r)].append(D[f"r{r['row']}"])
    res = []
    for k, vs in sorted(G.items()):
        assert len(vs) == nexp and all(len(v) == 15 for v in vs), (tag, k, len(vs))
        d = np.mean(vs, axis=0)
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        (_, _), (lo, hi) = bca(d)
        res.append(dict(family=tag, dataset=k[0], comparison=k[1], n_cfg=len(vs), n_people=15, delta=round(float(d.mean()), 4),
                        bca_lo=round(lo, 4), bca_hi=round(hi, 4), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=p,
                        cfg_pos=sum(float(v.mean()) > 0 for v in vs)))
    for x, a in zip(res, holm([x["p"] for x in res])):
        x["p_holm"] = round(float(a), 6); x["m_family"] = len(res); x["p"] = round(x["p"], 6)
    return res


fam = lambda ds: "SEED_IV" if ds.startswith("SEED_IV") else "SEED"  # noqa: E731
P5 = pooled("confirm_s23", "bca_s23_confirm.csv", "dvec_s23_confirm.npz",
            lambda r: r["metric"] == "acc" and r["predicted_sign"] != "0",
            lambda r: (fam(r["dataset"]), f"{r['hyp']} {r['scenario']} KaPA - {r['comparator']} (pred {r['predicted_sign']})"), 6)
P5 += pooled("notta_s23", "bca_s23_vs_notta.csv", "dvec_s23_vs_notta.npz", lambda r: r["metric"] == "acc",
             lambda r: (r["dataset"], f"{r['scenario']} {r['comparison']}"), 6)
P5 += pooled("x6_s123", "bca_e7_x6.csv", "dvec_e7_x6.npz", lambda r: r["pred"] == "1",
             lambda r: (fam(r["cfg"]), f"trialperm {r['comparison']}"), 9)
p = out("pooled_person.csv")
with open(p, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(P5[0])); w.writeheader(); w.writerows(P5)
for x in P5:
    print(f"{x['family']:12s} {x['dataset']:8s} {x['comparison']:52s} d={x['delta']:+.4f} [{x['bca_lo']:+.4f},{x['bca_hi']:+.4f}] "
          f"{x['wins']}/{x['losses']} p={x['p']:.2g} holm={x['p_holm']:.2g} cfg+={x['cfg_pos']}/{x['n_cfg']}")

# ---------- P6
X = defaultdict(list)  # (cfg, sid, order, filt) -> [acc qua seed]
for r in csv.DictReader(open(os.path.join(R, "results/phase6_e7/X6/x6_eval.csv"))):
    X[(r["cfg"], r["subject_id"], r["perm"], r["filter"])].append(float(r["acc"]))
DIRS = {1: ["results/phase2/filters", "results/phase2/filters_kapad"]}
for s in (2, 3):
    DIRS[s] = [f"results/phase5_e6/s{s}/{d}" for d in ("filters", "filters_kapad")]
cfgs = sorted({k[0] for k in X})
for cfg in cfgs:
    s = int(re.search(r"_s(\d)_", cfg).group(1))
    for d in DIRS[s]:
        for seed in range(2025, 2030):
            for r in csv.DictReader(open(os.path.join(R, d, f"{cfg}_seed{seed}_filters.csv"))):
                if r["scenario"] == "order" and (r["input"], r["filter"]) in (("bn_cum", "none"), ("bn_cum", "kapa_momd_n32"),
                                                                                ("no_tta", "none")):
                    f = "no_tta" if r["input"] == "no_tta" else r["filter"]
                    if f == "none" and r["input"] == "bn_cum" or f != "none":
                        lst = X[(cfg, r["subject_id"], "orig", f)]
                        if len(lst) < 5:
                            lst.append(float(r["acc"]))
LAB = {}
for cfg in cfgs:
    s = int(re.search(r"_s(\d)_", cfg).group(1))
    root = "results/phase2_dump" if s == 1 else "results/phase5_e6/dump"
    f = sorted(glob.glob(os.path.join(R, root, cfg + "_seed2025", "fold*_test_*.npz")))[0]
    z = np.load(f, allow_pickle=False)
    tr, y = z["trial"], z["y"]
    T = list(dict.fromkeys(tr.tolist()))
    lab = {t: int(y[tr == t][0]) for t in T}
    orders = [("orig", np.arange(len(y)))] + [(k.replace("tperm", "tperm"), idx) for k, idx in trial_perms(tr)]
    LAB[cfg] = {}
    for k, idx in orders:
        seen = list(dict.fromkeys(tr[idx].tolist()))[:3]
        LAB[cfg][k] = [lab[t] for t in seen]
rows6 = []
agg = defaultdict(lambda: defaultdict(list))
for cfg in cfgs:
    ds = "SEED_IV" if cfg.startswith("SEED_IV") else "SEED"
    s = int(re.search(r"_s(\d)_", cfg).group(1))
    sids = sorted({k[1] for k in X if k[0] == cfg}, key=int)
    for o in ("orig", "tperm1", "tperm2", "tperm3"):
        m = lambda f: np.array([np.mean(X[(cfg, x, o, f)]) for x in sids])  # noqa: E731
        for f in (("no_tta", "none", "kapa_momd_n32") if o == "orig" else ("none", "kapa_momd_n32")):
            assert all(len(X[(cfg, x, o, f)]) == 5 for x in sids), (cfg, o, f)
        nt = m("no_tta") if o == "orig" else np.array([np.mean(X[(cfg, x, "orig", "no_tta")]) for x in sids])
        cb, kp = m("none"), m("kapa_momd_n32")
        agg[(ds, s, o)]["cb"].append(cb - nt); agg[(ds, s, o)]["kp"].append(kp - nt); agg[(ds, s, o)]["kc"].append(kp - cb)
        agg[(ds, s, o)]["lab"] = LAB[cfg][o]
for (ds, s, o), A in sorted(agg.items()):
    rows6.append(dict(dataset=ds, session=s, order=o, first3=" ".join(map(str, A["lab"])), n_distinct=len(set(A["lab"])),
                      cumbn_minus_notta=round(float(np.mean(A["cb"])), 4), kapa_minus_notta=round(float(np.mean(A["kp"])), 4),
                      kapa_minus_cumbn=round(float(np.mean(A["kc"])), 4), n_cfg=len(A["cb"])))
p = out("x6_composition.csv")
with open(p, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows6[0])); w.writeheader(); w.writerows(rows6)
for x in rows6:
    print(x)
for ds in ("SEED", "SEED_IV", None):
    Q = [x for x in rows6 if ds is None or x["dataset"] == ds]
    rho, pv = spearmanr([x["n_distinct"] for x in Q], [x["cumbn_minus_notta"] for x in Q])
    print(f"Spearman n_distinct vs CumBN-NoTTA {ds or 'ca hai'}: rho={rho:+.2f} p={pv:.3f} (n={len(Q)})")
print("[SUCCESS]")
