"""e7_x6_eval.py -- E7 X6 (2026-11-23): danh gia dong kiem thu HOAN VI THU TU TRIAL (giu thu tu trong trial).

Vao: results/phase6_e7/X6/s{1,2,3}/<cau hinh>/fold*_test_*.npz (y, P_tperm{k}, idx_tperm{k}; CumBN chay THAT tren
dong hoan vi, scripts/phase4_dump_variants.py VARIANT_MODE=trialperm). Kiem check.csv: maxdiff_order, maxdiff_shuf0 <= 1e-3.
Sieu tham so bo loc: KHONG chon lai, lay hang 'order', input bn_cum trong *_filters.csv (chon tren dong kiem dinh goc):
  phien 1: results/phase2/{filters,filters_kapad,filters_llr};  phien 2-3: results/phase5_e6/s<k>/{filters,filters_kapad,filters_llr}
Bo loc: none (= CumBN), sticky (HMM co dinh), oatta_llr, kapa_momd_n32. No-TTA: Accuracy khong phu thuoc thu tu nen lay hang
order/no_tta/none cua *_filters.csv (kiem lai bang P_no_tta cua dump goc tren nguoi dau tien moi cau hinh).
Ra OUT_CSV (mac dinh results/phase6_e7/X6/x6_eval.csv; moi dong: cau hinh, seed, nguoi, hoan vi, bo loc, acc, bal, auc),
tu choi ghi de. Chi numpy.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "common"))
from temporal_filters import FUNCS, metrics  # noqa: E402

OUT = os.path.join(ROOT, os.environ.get("OUT_CSV", "results/phase6_e7/X6/x6_eval.csv"))
if os.path.exists(OUT):
    raise FileExistsError(OUT)
FILTS = ["none", "sticky", "oatta_llr", "kapa_momd_n32"]
HP = {1: ["results/phase2/filters", "results/phase2/filters_kapad", "results/phase2/filters_llr"]}
for s in (2, 3):
    HP[s] = [f"results/phase5_e6/s{s}/filters", f"results/phase5_e6/s{s}/filters_kapad", f"results/phase5_e6/s{s}/filters_llr"]
BASE = {1: "results/phase2_dump", 2: "results/phase5_e6/dump", 3: "results/phase5_e6/dump"}

rows = []
for s in (1, 2, 3):
    for d in sorted(glob.glob(os.path.join(ROOT, f"results/phase6_e7/X6/s{s}/*_seed20*"))):
        name = os.path.basename(d)
        for r in csv.DictReader(open(os.path.join(d, "check.csv"))):
            if float(r["maxdiff_order"]) > 1e-3 or float(r["maxdiff_shuf0"]) > 1e-3:
                raise RuntimeError(f"check lech {name} {r}")
        hp, notta = {}, {}
        for hd in HP[s]:
            for r in csv.DictReader(open(os.path.join(ROOT, hd, f"{name}_filters.csv"))):
                if r["scenario"] != "order":
                    continue
                if r["input"] == "bn_cum" and r["filter"] in FILTS:
                    hp[(r["filter"], r["subject_id"])] = json.loads(r["hp"])
                if r["input"] == "no_tta" and r["filter"] == "none":
                    notta[r["subject_id"]] = (float(r["acc"]), float(r["bal"]), float(r["auc"]))
        files = sorted(glob.glob(os.path.join(d, "fold*_test_*.npz")))
        assert len(files) >= 15, (name, len(files))
        for k, f in enumerate(files):
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            sid, y = meta["subject_id"], z["y"]
            K = z["P_tperm1"].shape[1]
            if k == 0:  # kiem No-TTA bat bien theo thu tu
                b = np.load(os.path.join(ROOT, BASE[s], name, os.path.basename(f)), allow_pickle=False)
                a0 = metrics(b["P_no_tta"].astype(np.float64), b["y"], K)[0]
                assert abs(a0 - notta[sid][0]) < 1e-3, (name, sid, a0, notta[sid])
            for v in meta["variants"]:
                Q, idx = z["P_" + v].astype(np.float64), z["idx_" + v]
                for filt in FILTS:
                    a, bb, c = metrics(FUNCS[filt](Q, **hp[(filt, sid)]) if filt != "none" else Q, y[idx], K)
                    rows.append(dict(session=s, cfg=re.sub(r"_seed\d+$", "", name), seed=meta["seed"], subject_id=sid,
                                     perm=v, filter=filt, acc=round(a, 4), bal=round(bb, 4), auc=round(c, 4)))
            for m, val in zip(("acc", "bal", "auc"), notta[sid]):
                pass
            rows.append(dict(session=s, cfg=re.sub(r"_seed\d+$", "", name), seed=meta["seed"], subject_id=sid,
                             perm="any", filter="no_tta", acc=notta[sid][0], bal=notta[sid][1], auc=notta[sid][2]))
        print(f"[OK] s{s} {name} {len(files)} nguoi", flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"[SUCCESS] {OUT} ({len(rows)} dong)")
