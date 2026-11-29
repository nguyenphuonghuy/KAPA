"""nhom3_tp_eval.py -- nhom 3 G1 + G2 (2026-11-26): dong kiem thu HOAN VI THU TU TRIAL.
Chi numpy. Vao: results/phase8_nhom3/G2/s{1,2,3}/<cau hinh>/fold*_test_*.npz (P_tperm{k}__<bien the>, idx_tperm{k};
scripts/phase8_dump_bnvariants.py), kiem check.csv (sai lech <= 1e-3).
  G1: bn_adapt (batch 32, khong loc) tren 3 hoan vi.
  G2: bn_ema05, bn_ema20, bn_cum_b1: none va KaPA (kapa_momd_n32), sieu tham so KHONG chon lai, lay hang 'order' cung
      dau vao trong results/phase8_nhom3/G2b/s{k}/filters/<cau hinh>_filters.csv (chon tren dong kiem dinh goc), nhu X6.
CumBN (bn_cum) tren cung hoan vi da co o results/phase6_e7/X6/x6_eval.csv (khong tinh lai).
Ra results/phase8_nhom3/G2/tp_eval.csv, tu choi ghi de.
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
from temporal_filters import FUNCS, metrics  # noqa: E402

OUT = os.path.join(R, "results/phase8_nhom3/G2/tp_eval.csv")
if os.path.exists(OUT):
    raise FileExistsError(OUT)
rows = []
for s in (1, 2, 3):
    for d in sorted(glob.glob(os.path.join(R, f"results/phase8_nhom3/G2/s{s}/SEED*_seed20*"))):
        name = os.path.basename(d)
        for r in csv.DictReader(open(os.path.join(d, "check.csv"))):
            if max(float(r[k]) for k in ("maxdiff_no_tta", "maxdiff_bn_cum", "maxdiff_bn_cum_shuf")) > 1e-3:
                raise RuntimeError(f"check lech {name} {r}")
        hp = {}
        for r in csv.DictReader(open(os.path.join(R, f"results/phase8_nhom3/G2b/s{s}/filters/{name}_filters.csv"))):
            if r["scenario"] == "order" and r["filter"] == "kapa_momd_n32":
                hp[(r["input"], r["subject_id"])] = json.loads(r["hp"])
        files = sorted(glob.glob(os.path.join(d, "fold*_test_*.npz")))
        assert len(files) == 15, (name, len(files))
        for f in files:
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            sid, y = meta["subject_id"], z["y"]
            for v in meta["tperms"]:
                yy = y[z["idx_" + v]]
                for kind in ("bn_adapt", "bn_ema05", "bn_ema20", "bn_cum_b1"):
                    Q = z[f"P_{v}__{kind}"].astype(np.float64)
                    K = Q.shape[1]
                    for filt in (("none",) if kind == "bn_adapt" else ("none", "kapa_momd_n32")):
                        P = Q if filt == "none" else FUNCS[filt](Q, **hp[(kind, sid)])
                        a, b, c = metrics(P, yy, K)
                        rows.append(dict(session=s, cfg=re.sub(r"_seed\d+$", "", name), seed=meta["seed"], subject_id=sid,
                                         perm=v, input=kind, filter=filt, acc=round(a, 4), bal=round(b, 4), auc=round(c, 4)))
        print(f"[OK] s{s} {name}", flush=True)
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT} ({len(rows)} dong)")
