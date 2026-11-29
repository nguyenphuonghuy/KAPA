"""sua_b2_c1.py -- bo sung (2026-11-28, B2, C1).

Mot dump (DUMP_DIR) -> mot CSV (OUT_CSV, tu choi ghi de). Chi dau vao bn_cum, sieu tham so DA CHON o kich ban 'order'
(dong kiem dinh theo trial; cot hp cua *_filters.csv trong HP_DIRS), KHONG chon lai gi. CumBN chay that tren tung dong
lay tu REAL_DIR/<ten dump>/<fold>.npz (giong phase4_probe.py; kiem idx va nhan khop).

B2 (kind=prefix_shuf): kich ban khong khop. Dong xao tron shuf0 (= xshuf, P_bn_cum_shuf cua dump) va shuf1..4
   (RandomState(1..4), CumBN that). Acc tren N cua so dau, N in {32, 64, 128, 256, n}, cho FILTERS_B2.
C1 (kind=lam): dong order, block{1,2,4,8,16}, shuf0. Voi kapa_momd_n32 va kapa_abl_k1 (kappa tre mot): Acc, do ben that
   cua dong (ti le cap cua so ke nhau cung nhan), lambda_j trung binh tren nua sau dong. CumBN (none) chi co Acc.

Bien moi truong: DUMP_DIR, REAL_DIR (thu muc goc), HP_DIRS (':' hoac '+'), OUT_CSV,
  FILTERS_B2 (mac dinh none,kapa_momd_n32,oatta_llr,hmm_bma,hmm_oem). Chi numpy.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import FUNCS, metrics  # noqa: E402
from stream_variants import extra_shuffles, variants  # noqa: E402

DUMP_DIR = os.environ["DUMP_DIR"].rstrip("/")
REAL_DIR = os.environ["REAL_DIR"].rstrip("/")
HP_DIRS = [d for d in os.environ["HP_DIRS"].replace("+", ":").split(":") if d]
OUT_CSV = os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
FB2 = os.environ.get("FILTERS_B2", "none,kapa_momd_n32,oatta_llr,hmm_bma,hmm_oem").replace("+", ",").split(",")
FC1 = ["kapa_momd_n32", "kapa_abl_k1"]
LAM_VARIANTS = ("order", "block1", "block2", "block4", "block8", "block16", "shuf0")
PREFIX = (32, 64, 128, 256)
name = os.path.basename(DUMP_DIR)

need = set(FB2) | set(FC1)
hp = {}
for d in HP_DIRS:
    f = os.path.join(d, f"{name}_filters.csv")
    if not os.path.exists(f):
        continue
    for r in csv.DictReader(open(f)):
        if r["scenario"] == "order" and r["input"] == "bn_cum" and r["filter"] in need:
            k = (r["filter"], r["subject_id"])
            v = json.loads(r["hp"])
            if k in hp and hp[k] != v:
                raise RuntimeError(f"hp mau thuan {k} giua cac HP_DIRS")
            hp[k] = v


def run(flt, P, sid, lam=False):
    h = hp.get((flt, sid))
    if h is None:
        raise RuntimeError(f"thieu hp {flt} nguoi {sid} trong {HP_DIRS}")
    if lam:
        return FUNCS[flt](P, **h, return_lam=True)
    return FUNCS[flt](P, **h)


def persist(yy):
    return float(np.mean(yy[1:] == yy[:-1]))


rows = []
n_test = 0
for f in sorted(glob.glob(os.path.join(DUMP_DIR, "fold*_test_*.npz"))):
    z = np.load(f, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta["role"] != "test":
        continue
    n_test += 1
    sid, y, tr = meta["subject_id"], z["y"], z["trial"]
    n, K = len(y), z["P_no_tta"].shape[1]
    Pc, Pcs = z["P_bn_cum"].astype(np.float64), z["P_bn_cum_shuf"].astype(np.float64)
    R = np.load(os.path.join(REAL_DIR, name, os.path.basename(f)), allow_pickle=False)
    if not np.array_equal(R["y"], y):
        raise RuntimeError(f"REAL_DIR lech nhan: {f}")
    if meta["shuffle_seed"] != 0:
        raise RuntimeError(f"shuffle_seed != 0 (phase3 xshuf dung seed 0): {f}")
    sperm = np.random.RandomState(meta["shuffle_seed"]).permutation(n)
    streams = {"order": (np.arange(n), Pc), "shuf0": (sperm, Pcs[sperm])}
    for vn, idx, _ in variants(n, tr, meta["shuffle_seed"]):
        if vn in LAM_VARIANTS and vn.startswith("block"):
            if not np.array_equal(R["idx_" + vn], idx):
                raise RuntimeError(f"idx lech {vn}: {f}")
            streams[vn] = (idx, R["P_" + vn].astype(np.float64))
    for vn, idx in extra_shuffles(n):
        if not np.array_equal(R["idx_" + vn], idx):
            raise RuntimeError(f"idx lech {vn}: {f}")
        streams[vn] = (idx, R["P_" + vn].astype(np.float64))

    # B2: khong khop theo do dai dong
    for vn in ("shuf0", "shuf1", "shuf2", "shuf3", "shuf4"):
        idx, P = streams[vn]
        yy = y[idx]
        for flt in FB2:
            out = P if flt == "none" else run(flt, P, sid)
            for N in [x for x in PREFIX if x < n] + [n]:
                a, b, _ = metrics(out[:N], yy[:N], K)
                rows.append(dict(kind="prefix_shuf", variant=vn, filter=flt, subject_id=sid, n=("full" if N == n else N),
                                 acc=round(a, 4), bal=round(b, 4), true_persist="", lam_true="", lam_half2=""))
    # C1: lambda tren dong khoi
    for vn in LAM_VARIANTS:
        idx, P = streams[vn]
        yy = y[idx]
        tp = round(persist(yy), 4)
        lt = round((K * persist(yy) - 1) / (K - 1), 4)  # do ben that tren cung thang do lambda: s = (1+(K-1)lam)/K
        a, b, _ = metrics(P, yy, K)
        rows.append(dict(kind="lam", variant=vn, filter="none", subject_id=sid, n=n, acc=round(a, 4),
                         bal=round(b, 4), true_persist=tp, lam_true=lt, lam_half2=""))
        for flt in FC1:
            out, lams = run(flt, P, sid, lam=True)
            a, b, _ = metrics(out, yy, K)
            rows.append(dict(kind="lam", variant=vn, filter=flt, subject_id=sid, n=n, acc=round(a, 4),
                             bal=round(b, 4), true_persist=tp, lam_true=lt, lam_half2=round(float(np.mean(lams[n // 2:])), 4)))

if n_test == 0:
    raise RuntimeError(f"khong co npz test trong {DUMP_DIR}")
with open(OUT_CSV, "x", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong, {n_test} nguoi)")
