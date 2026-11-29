"""lambda_oracle.py -- kiem bo uoc luong do ben cua KaPA (2026-11-22). Chi numpy/scipy.

Voi moi nguoi kiem thu (dump test cua phase2_dump = phien 1, phase5_e6/dump = phien 2-3), tren dong theo trial
(P_bn_cum) va dong xao tron (P_bn_cum_shuf[perm], perm = RandomState(shuffle_seed), giong phase4_lambda.py):
  oracle_k1   do ben tu NHAN THAT, kappa tre 1: (a1 - c)/(1 - c), a_l = P(y_j = y_{j-l}), c = sum_k f_k^2
  oracle_r21  do ben tu nhan that, ti so hai tre: (a2 - c)/(a1 - c)
  pred_r21    ti so hai tre CHUA DIEU CHUAN tren du doan ca dong: (A2 - c)/(A1 - c), A_l = mean <v_j, v_{j-l}>,
              c = ||mean v||^2 (gia tri quan the ma eq_moment noi toi, khong co trung binh truot/dieu chuan/tien nghiem)
  lam_hat     lambda_j cua KaPA (trung binh nua sau dong), lay tu lambda CSV (phase4/lambda, phase5_e6/lambda_s2/s3)
  ci_ratio    (chi dong theo trial) muc trung du doan cua hai cua so KE NHAU CUNG TRIAL chia cho muc trung cua hai cua so
              CUNG NHAN KHAC TRIAL; = 1 neu du doan doc lap co dieu kien khi biet nhan (gia dinh cua eq_moment)
  acc_cum     Accuracy cua CumBN (argmax P_bn_cum) tren dong theo trial -- do tach lop
Ra OUT_CSV (mac dinh results/phase4/lambda/lambda_oracle.csv, tu choi ghi de) + in tom tat theo cau hinh.
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, os.environ.get("OUT_CSV", "results/phase4/lambda/lambda_oracle.csv"))
if os.path.exists(OUT):
    raise FileExistsError(OUT)
LAM = {}
for f in ("results/phase4/lambda/lambda_kapad.csv", "results/phase5_e6/lambda_s2.csv", "results/phase5_e6/lambda_s3.csv"):
    for r in csv.DictReader(open(os.path.join(ROOT, f))):
        LAM[(r["dump"], r["subject_id"], r["stream"])] = float(r["lam_2nd_half"])


def sdiv(a, b):
    return a / b if abs(b) > 1e-9 else float("nan")


def agree_lab(y, lag):
    return float(np.mean(y[lag:] == y[:-lag]))


def chance_lab(y):
    _, n = np.unique(y, return_counts=True)
    return float(np.sum((n / n.sum()) ** 2))


def pred_ratio(V):
    A1 = np.mean(np.sum(V[1:] * V[:-1], 1))
    A2 = np.mean(np.sum(V[2:] * V[:-2], 1))
    c = float(np.sum(V.mean(0) ** 2))
    return (A2 - c) / (A1 - c) if A1 - c > 1e-9 else float("nan")


def ci_ratio(V, y, tr):
    same = (tr[1:] == tr[:-1])
    within = np.mean(np.sum(V[1:] * V[:-1], 1)[same])
    num, cnt = 0.0, 0.0
    for k in np.unique(y):
        mk = y == k
        T = V[mk].sum(0)
        tot, cn = float(T @ T), float(mk.sum()) ** 2
        for t in np.unique(tr[mk]):
            U = V[mk & (tr == t)].sum(0)
            tot -= float(U @ U)
            cn -= float((mk & (tr == t)).sum()) ** 2
        num += tot
        cnt += cn
    return within / (num / cnt) if cnt > 0 else float("nan")


rows = []
for root in ("results/phase2_dump", "results/phase5_e6/dump"):
    for d in sorted(glob.glob(os.path.join(ROOT, root, "*_seed20*"))):
        name = os.path.basename(d)
        for f in sorted(glob.glob(os.path.join(d, "fold*_test_*.npz"))):
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            if meta["role"] != "test":
                continue
            sid, y, tr = meta["subject_id"], z["y"], z["trial"]
            n = len(y)
            perm = np.random.RandomState(meta["shuffle_seed"]).permutation(n)
            for stream, V, yy in (("order", z["P_bn_cum"].astype(np.float64), y),
                                  ("xshuf", z["P_bn_cum_shuf"][perm].astype(np.float64), y[perm])):
                c = chance_lab(yy)
                a1, a2 = agree_lab(yy, 1), agree_lab(yy, 2)
                key = (name, sid, stream)
                if key not in LAM:
                    raise RuntimeError(f"thieu lambda {key}")
                rows.append(dict(dump=name, subject_id=sid, stream=stream, n=n,
                                 oracle_k1=round(sdiv(a1 - c, 1 - c), 4), oracle_r21=round(sdiv(a2 - c, a1 - c), 4),
                                 pred_r21=round(pred_ratio(V), 4), lam_hat=LAM[key],
                                 ci_ratio=round(ci_ratio(V, y, tr), 4) if stream == "order" else "",
                                 acc_cum=round(float(np.mean(z["P_bn_cum"].argmax(1) == y)), 4)))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# tom tat: trung binh qua seed theo nguoi, roi qua nguoi, theo cau hinh
G = defaultdict(lambda: defaultdict(list))
for r in rows:
    cfg = re.sub(r"_seed\d+$", "", r["dump"])
    G[(cfg, r["stream"])][r["subject_id"]].append(r)
print(f"{'cau hinh':28s} {'dong':5s} {'oracle_k1':>9s} {'oracle_r21':>10s} {'pred_r21':>8s} {'lam_hat':>7s} {'ci_ratio':>8s} {'acc_cum':>7s}")
S = []
for (cfg, st), P in sorted(G.items()):
    def m(k):
        v = [np.nanmean([float(x[k]) for x in L]) for L in P.values() if L[0][k] != ""]
        return float(np.nanmean(v)) if v else float("nan")
    s = dict(cfg=cfg, stream=st, **{k: m(k) for k in ("oracle_k1", "oracle_r21", "pred_r21", "lam_hat", "ci_ratio", "acc_cum")})
    S.append(s)
    print(f"{cfg:28s} {st:5s} {s['oracle_k1']:9.3f} {s['oracle_r21']:10.3f} {s['pred_r21']:8.3f} {s['lam_hat']:7.3f} "
          f"{s['ci_ratio']:8.3f} {s['acc_cum']:7.3f}")
o = [s for s in S if s["stream"] == "order"]
for lab, sel in (("SEED/SEED-IV", [s for s in o if s["cfg"].startswith("SEED")]), ("tat ca", o)):
    print(f"[{lab}] Spearman qua cau hinh: lam_hat~acc_cum rho={spearmanr([s['lam_hat'] for s in sel], [s['acc_cum'] for s in sel])[0]:+.2f}, "
          f"pred_r21~acc_cum rho={spearmanr([s['pred_r21'] for s in sel], [s['acc_cum'] for s in sel])[0]:+.2f}, "
          f"ci_ratio~acc_cum rho={spearmanr([s['ci_ratio'] for s in sel], [s['acc_cum'] for s in sel])[0]:+.2f} (n={len(sel)})")
print(f"[SUCCESS] {OUT} ({len(rows)} dong)")
