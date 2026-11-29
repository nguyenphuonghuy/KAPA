"""nhom3_oracle.py -- nhom 3 G3 (2026-11-26): HMM oracle, CAN TREN KHONG KHA THI.
Chi numpy. Bo loc HMM tien doi xung (f_sticky) voi xac suat o lai s* = ty le cap cua so lien tiep cung nhan, tinh tu NHAN THAT
cua chinh dong kiem thu theo dung thu tu dong do (khong chon tren nguoi kiem dinh). Dau vao CumBN.
Dong: order (P_bn_cum, thu tu trial), xshuf (P_bn_cum_shuf theo hoan vi RandomState(0)), tperm1..3 (X6, CumBN that tren
hoan vi thu tu trial). s* bi chan trong [1/K, 0.9999]; s* = 1/K tuong duong khong loc.
Ra results/phase8_nhom3/G3/oracle_eval.csv (cau hinh, phien, seed, nguoi, dong, s*, acc, bal, auc), tu choi ghi de.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(R, "scripts", "common"))
from temporal_filters import f_sticky, metrics  # noqa: E402

OUT = os.path.join(R, "results/phase8_nhom3/G3/oracle_eval.csv")
if os.path.exists(OUT):
    raise FileExistsError(OUT)
BASE = {1: "results/phase2_dump", 2: "results/phase5_e6/dump", 3: "results/phase5_e6/dump"}


def oracle(Q, y, K):
    s = float(np.mean(y[1:] == y[:-1]))
    s = min(max(s, 1.0 / K), 0.9999)
    P = Q if s <= 1.0 / K + 1e-12 else f_sticky(Q, s=s)
    return s, metrics(P, y, K)


rows = []
for ses in (1, 2, 3):
    for d in sorted(glob.glob(os.path.join(R, BASE[ses], f"SEED*_s{ses}_*_seed20*"))):
        name = os.path.basename(d)
        cfg, seed = re.sub(r"_seed\d+$", "", name), int(name[-4:])
        x6 = os.path.join(R, f"results/phase6_e7/X6/s{ses}", name)
        files = sorted(glob.glob(os.path.join(d, "fold*_test_*.npz")))
        assert len(files) == 15, (name, len(files))
        for f in files:
            z = np.load(f, allow_pickle=False)
            sid = json.loads(str(z["meta"]))["subject_id"]
            y = z["y"]; K = z["P_bn_cum"].shape[1]
            perm = np.random.RandomState(0).permutation(len(y))
            streams = [("order", z["P_bn_cum"], y), ("xshuf", z["P_bn_cum_shuf"][perm], y[perm])]
            zx = np.load(os.path.join(x6, os.path.basename(f)), allow_pickle=False)
            assert np.array_equal(zx["y"], y)
            for v in json.loads(str(zx["meta"]))["variants"]:
                streams.append((v, zx["P_" + v], y[zx["idx_" + v]]))
            for st, Q, yy in streams:
                s, (a, b, c) = oracle(Q.astype(np.float64), yy, K)
                rows.append(dict(session=ses, cfg=cfg, seed=seed, subject_id=sid, stream=st, s_oracle=round(s, 5),
                                 acc=round(a, 4), bal=round(b, 4), auc=round(c, 4)))
        print(f"[OK] s{ses} {name}", flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT} ({len(rows)} dong)")
