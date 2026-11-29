"""phase4_real_summary.py -- tong hop E1/E2/E3 (2026-11-19) tu output phase4_probe.py chay voi REAL_DIR.

Don vi = nguoi kiem thu (trung binh qua seed mo hinh). Moi (cau hinh, bien the, doi thu): delta Acc/BalAcc
= KaPA - doi thu (dau vao CumBN), CI 95% bootstrap phan vi theo nguoi (2000 lan, seed 0), thang/hoa/thua,
Wilcoxon hai phia CHUA hieu chinh (mo ta), va delta cua lan tham do xap xi (APPROX_DIR) de doi chieu.
Bien the 'shufmean' (E2): trung binh 5 hoan vi shuf0..shuf4 cho tung nguoi va seed truoc khi lay trung binh seed.
HO HOLM KHAI BAO TRUOC (2026-11-19, truoc khi xem ket qua): chi 'shufmean', moi chi so (acc, bal) mot ho,
gom moi cau hinh x doi thu trong COMPS. Cac bien the khac chi mo ta (khong hieu chinh).

Bien moi truong: IN_DIR (probe that), OUT_CSV, APPROX_DIR (tuy chon), PROP (kapa_momd_n32),
COMPS (mac dinh none,sticky,oatta,lds,oatta_llr,kapa_lag1_n32; 'none' = CumBN khong loc).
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
APPROX_DIR = os.environ.get("APPROX_DIR", "")
PROP = os.environ.get("PROP", "kapa_momd_n32")
COMPS = os.environ.get("COMPS", "none,sticky,oatta,lds,oatta_llr,kapa_lag1_n32").replace("+", ",").split(",")
METRICS = ("acc", "bal")
SHUFS = [f"shuf{s}" for s in range(5)]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
PAT = re.compile(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_probe\.csv$")


def load(d):
    D = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # cfg -> (var, filt, mt) -> sid -> seed
    for f in sorted(glob.glob(os.path.join(d, "*_probe.csv"))):
        m = PAT.search(os.path.basename(f))
        cfg, seed = (m.group(1), m.group(2)), int(m.group(3))
        for r in csv.DictReader(open(f)):
            if r["kind"] != "variant" or r["input"] != "bn_cum":
                continue
            for mt in METRICS:
                k = (r["variant"], r["filter"], mt)
                if seed in D[cfg][k][r["subject_id"]]:
                    raise RuntimeError(f"trung lap {f} {k}")
                D[cfg][k][r["subject_id"]][seed] = float(r[mt])
    for cfg in D:  # bien the trung binh 5 hoan vi
        for flt in {k[1] for k in D[cfg]}:
            for mt in METRICS:
                ks = [(v, flt, mt) for v in SHUFS]
                if all(k in D[cfg] for k in ks):
                    for sid in D[cfg][ks[0]]:
                        for sd in D[cfg][ks[0]][sid]:
                            D[cfg][("shufmean", flt, mt)][sid][sd] = float(np.mean([D[cfg][k][sid][sd] for k in ks]))
    return D


def svec(Dc, k, sids, seeds):
    out = []
    for s in sids:
        if sorted(Dc[k][s]) != seeds:
            raise RuntimeError(f"thieu seed {k} nguoi {s}")
        out.append(np.mean([Dc[k][s][x] for x in seeds]))
    return np.array(out)


def boot(d, B=2000):
    rng = np.random.RandomState(0)
    m = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(B)])
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


D = load(IN_DIR)
A = load(APPROX_DIR) if APPROX_DIR else {}
rows = []
for cfg in sorted(D):
    Dc = D[cfg]
    variants = sorted({k[0] for k in Dc})
    for var in variants:
        for mt in METRICS:
            kp = (var, PROP, mt)
            if kp not in Dc:
                continue
            sids = sorted(Dc[kp]); seeds = sorted(next(iter(Dc[kp].values())))
            a = svec(Dc, kp, sids, seeds)
            for c in COMPS:
                kc = (var, c, mt)
                if kc not in Dc:
                    continue
                d = a - svec(Dc, kc, sids, seeds)
                lo, hi = boot(d)
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                da = ""
                if cfg in A and kp in A[cfg] and kc in A[cfg]:
                    da = round(float((svec(A[cfg], kp, sids, seeds) - svec(A[cfg], kc, sids, seeds)).mean()), 4)
                rows.append(dict(metric=mt, dataset=cfg[0], backbone=cfg[1], variant=var, comparator=c,
                                 n_subj=len(sids), n_seed=len(seeds), prop=round(a.mean(), 4),
                                 delta=round(d.mean(), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                                 wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                                 p=round(p, 6), delta_approx=da, m_family="", p_holm=""))
for mt in METRICS:
    idx = [i for i, r in enumerate(rows) if r["metric"] == mt and r["variant"] == "shufmean"]
    ps = np.array([rows[i]["p"] for i in idx]); order = np.argsort(ps, kind="mergesort"); m = len(ps); run = 0.0
    for j, o in enumerate(order):
        run = max(run, min(1.0, (m - j) * ps[o]))
        rows[idx[o]]["p_holm"] = round(run, 6); rows[idx[o]]["m_family"] = m
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
for r in rows:
    if r["metric"] == "acc" and r["comparator"] in ("oatta_llr", "kapa_lag1_n32", "none"):
        print(f"{r['dataset']:14s} {r['backbone']:14s} {r['variant']:9s} vs {r['comparator']:13s} "
              f"d={r['delta']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] approx={r['delta_approx']} "
              f"w/l={r['wins']}/{r['losses']} p={r['p']:.4f} holm={r['p_holm']}")
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong)")
