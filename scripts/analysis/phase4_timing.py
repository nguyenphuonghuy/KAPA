"""phase4_timing.py -- E4b (2026-11-19): do thoi gian moi cua so cua cac bo loc (numpy, 1 luong).

Lay dong kiem thu dau tien (theo thu tu file) cua moi DUMP_DIR, dau vao CumBN theo trial, sieu tham so = diem
luoi pho bien nhat da chon (cot hp cua HP_DIRS, scenario order, input bn_cum). Moi bo loc chay REPEAT lan, bao
trung vi micro giay / cua so. Day la ban cai dat tham chieu bang Python thuan (vong lap theo cua so), khong toi uu.
Bien moi truong: DUMP_DIRS (':'), HP_DIRS (':'), OUT_CSV, REPEAT (7), FILTERS.
"""
import csv
import glob
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import FUNCS  # noqa: E402

DUMP_DIRS = os.environ["DUMP_DIRS"].replace("+", ":").split(":")
HP_DIRS = os.environ["HP_DIRS"].replace("+", ":").split(":")
OUT_CSV = os.environ["OUT_CSV"]
REPEAT = int(os.environ.get("REPEAT", "7"))
FILTS = os.environ.get("FILTERS", "none,sticky,oatta,oatta_llr,lds,kadapt,kapa_momd_n32,kapa_lag1_n32").replace(
    "+", ",").split(",")
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
rows = []
for D in DUMP_DIRS:
    name = os.path.basename(D.rstrip("/"))
    hp = {}
    for d in HP_DIRS:
        p = os.path.join(d, f"{name}_filters.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                if r["scenario"] == "order" and r["input"] == "bn_cum" and r["filter"] in FILTS:
                    hp.setdefault(r["filter"], []).append(r["hp"])
    f = sorted(f for f in glob.glob(os.path.join(D, "fold*_test_*.npz")))[0]
    Q = np.load(f)["P_bn_cum"].astype(np.float64)
    for flt in FILTS:
        h = json.loads(Counter(hp[flt]).most_common(1)[0][0])
        FUNCS[flt](Q[:64], **h)  # khoi dong
        ts = []
        for _ in range(REPEAT):
            t0 = time.perf_counter(); FUNCS[flt](Q, **h); ts.append(time.perf_counter() - t0)
        us = float(np.median(ts)) / len(Q) * 1e6
        rows.append(dict(dump=name, K=Q.shape[1], n=len(Q), filter=flt, hp=json.dumps(h, sort_keys=True),
                         us_per_window=round(us, 2)))
        print(f"{name} K={Q.shape[1]} {flt:14s} {us:8.2f} us/cua so", flush=True)
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT_CSV}")
