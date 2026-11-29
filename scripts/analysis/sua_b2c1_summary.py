"""sua_b2c1_summary.py -- tong hop B2, C1. Chi thu vien chuan.

Vao: IN_DIRS (':'), cac *_b2c1.csv cua scripts/analysis/sua_b2_c1.py. Ra: OUT_DIR/b2_safety.csv, OUT_DIR/c1_lambda.csv
(tu choi ghi de). Don vi = nguoi: trung binh qua seed (va qua 5 hoan vi voi B2), roi trung binh theo nguoi trong cau hinh.
B2: moi cau hinh (bo du lieu, phien, mang) x do dai N x bo loc: Acc(bo loc) - Acc(CumBN) trung binh theo nguoi,
    KTC 95% bootstrap theo nguoi (2000 lan, random.Random(0)), so nguoi thap hon CumBN qua 0,02.
C1: moi cau hinh x dong: do ben that (thang lambda), lambda nua sau cua KaPA va kappa tre mot, Acc KaPA - kappa tre mot,
    Acc KaPA - CumBN, so nguoi co lambda KaPA > do ben that.
"""
import csv
import glob
import os
import random
import re
from collections import defaultdict

IN_DIRS = [d for d in os.environ["IN_DIRS"].split(":") if d]
OUT = os.environ["OUT_DIR"]
os.makedirs(OUT, exist_ok=True)
for f in ("b2_safety.csv", "c1_lambda.csv"):
    if os.path.exists(os.path.join(OUT, f)):
        raise FileExistsError(os.path.join(OUT, f))
PAT = re.compile(r"(SEED_IV|SEED)_s(\d)_(\w+?)_seed(\d+)_b2c1\.csv$")
B2 = defaultdict(lambda: defaultdict(list))   # (ds,s,bb,N,flt) -> sid -> [acc qua seed x hoan vi]
C1 = defaultdict(lambda: defaultdict(list))   # (ds,s,bb,variant,flt,field) -> sid -> [..]
files = [f for d in IN_DIRS for f in glob.glob(os.path.join(d, "*_b2c1.csv"))]
if not files:
    raise FileNotFoundError(IN_DIRS)
for f in files:
    m = PAT.search(os.path.basename(f))
    ds, s, bb = m.group(1), m.group(2), m.group(3)
    for r in csv.DictReader(open(f)):
        sid = r["subject_id"]
        if r["kind"] == "prefix_shuf":
            B2[(ds, s, bb, r["n"], r["filter"])][sid].append(float(r["acc"]))
        else:
            C1[(ds, s, bb, r["variant"], r["filter"], "acc")][sid].append(float(r["acc"]))
            C1[(ds, s, bb, r["variant"], "-", "lam_true")][sid].append(float(r["lam_true"]))
            if r["lam_half2"] != "":
                C1[(ds, s, bb, r["variant"], r["filter"], "lam")][sid].append(float(r["lam_half2"]))


def pm(D):
    return {k: sum(v) / len(v) for k, v in D.items()}


def boot(d):
    rng = random.Random(0)
    n = len(d)
    bm = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    return bm[49], bm[1949]  # 2,5% va 97,5%


cfgs = sorted({k[:3] for k in B2})
rows = []
for c in cfgs:
    for N in ("32", "64", "128", "256", "full"):
        base = pm(B2.get(c + (N, "none"), {}))
        for flt in ("kapa_momd_n32", "oatta_llr", "hmm_bma", "hmm_oem"):
            a = pm(B2.get(c + (N, flt), {}))
            sids = sorted(set(a) & set(base), key=int)
            if not sids:
                continue
            d = [a[x] - base[x] for x in sids]
            lo, hi = boot(d)
            rows.append(dict(dataset=c[0], session=c[1], backbone=c[2], N=N, filter=flt, n_subj=len(d),
                             delta_vs_cumbn=round(sum(d) / len(d), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                             n_below_002=sum(x < -0.02 for x in d)))
with open(os.path.join(OUT, "b2_safety.csv"), "x", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

rows = []
for c in sorted({k[:3] for k in C1}):
    for v in ("order", "block16", "block8", "block4", "block2", "block1", "shuf0"):
        lt = pm(C1[c + (v, "-", "lam_true")])
        lk, l1 = pm(C1[c + (v, "kapa_momd_n32", "lam")]), pm(C1[c + (v, "kapa_abl_k1", "lam")])
        ak, a1, an = (pm(C1[c + (v, f, "acc")]) for f in ("kapa_momd_n32", "kapa_abl_k1", "none"))
        sids = sorted(set(lt) & set(lk) & set(l1) & set(ak) & set(a1) & set(an), key=int)
        if not sids:
            continue
        mean = lambda D: round(sum(D[x] for x in sids) / len(sids), 4)
        dk1 = [ak[x] - a1[x] for x in sids]
        dcb = [ak[x] - an[x] for x in sids]
        lo1, hi1 = boot(dk1)
        rows.append(dict(dataset=c[0], session=c[1], backbone=c[2], stream=v, n_subj=len(sids),
                         lam_true=mean(lt), lam_kapa=mean(lk), lam_k1=mean(l1),
                         n_kapa_over_true=sum(lk[x] > lt[x] for x in sids),
                         acc_kapa_minus_k1=round(sum(dk1) / len(dk1), 4), ci_lo=round(lo1, 4), ci_hi=round(hi1, 4),
                         acc_kapa_minus_cumbn=round(sum(dcb) / len(dcb), 4)))
with open(os.path.join(OUT, "c1_lambda.csv"), "x", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT} ({len(files)} tep)")
