"""phase5_revmismatch.py -- E7 X1 (2026-11-23): kiem KHONG KHOP theo CHIEU NGUOC.

Doi xung voi phase3_mismatch.py: KHONG chon lai. Lay sieu tham so ma phase1_filters.py da chon cho tung nguoi kiem thu
o kich ban 'shuf' (chon tren dong kiem dinh XAO TRON; cot hp, input <x>_shuf), ap len dong kiem thu THEO TRIAL
(P_<x> giu thu tu goc). Mo phong nguoi trien khai chon tham so tren du lieu khong co thu tu roi gap dong co thu tu.

Bien moi truong: DUMP_DIR (mot thu muc dump), HP_DIRS (cac thu muc *_filters.csv, ngan bang ':' hoac '+'),
OUT_CSV (tu choi ghi de), RM_FILTERS (mac dinh none,sticky,oatta,kadapt,lds,oatta_llr,kapa_momd_n32).
Output: cung cot voi phase1_filters.py, scenario = 'xorder', input = ten dau vao tren dong kiem thu (no_tta, bn_cum).
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import FUNCS, metrics  # noqa: E402

DUMP_DIR = os.environ["DUMP_DIR"].rstrip("/")
OUT_CSV = os.environ["OUT_CSV"]
HP_DIRS = os.environ["HP_DIRS"].replace("+", ":").split(":")
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
# (dau vao luc chon o kich ban shuf, dau vao tren dong kiem thu theo trial)
PAIRS = [("no_tta", "no_tta"), ("bn_cum_shuf", "bn_cum")]
PAIRS += [(x + "_shuf", x) for x in os.environ.get("EXTRA_INPUTS", "").replace("+", ",").split(",") if x]  # nhom 3 G2
FILTS = os.environ.get("RM_FILTERS", "none,sticky,oatta,kadapt,lds,oatta_llr,kapa_momd_n32").replace("+", ",").split(",")

name = os.path.basename(DUMP_DIR)
hp = {}  # (input_shuf, filter, sid) -> (hp dict, val_bal)
for d in HP_DIRS:
    f = os.path.join(d, f"{name}_filters.csv")
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    with open(f) as fh:
        for r in csv.DictReader(fh):
            if r["scenario"] != "shuf":
                continue
            k = (r["input"], r["filter"], r["subject_id"])
            v = (json.loads(r["hp"]), r["val_bal"])
            if k in hp and hp[k] != v:
                raise RuntimeError(f"hp mau thuan giua cac thu muc: {k}")
            hp[k] = v

rows = []
n_test = 0
for f in sorted(glob.glob(os.path.join(DUMP_DIR, "fold*_*.npz"))):
    z = np.load(f, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta["role"] != "test":
        continue
    n_test += 1
    sid = meta["subject_id"]
    y = z["y"]
    K = z["P_no_tta"].shape[1]
    for inp_s, inp_t in PAIRS:
        Q = z["P_" + inp_t].astype(np.float64)  # thu tu goc = theo trial
        for filt in FILTS:
            if (inp_s, filt, sid) not in hp:
                raise RuntimeError(f"thieu hp: {name} {inp_s} {filt} nguoi {sid}")
            h, vb = hp[(inp_s, filt, sid)]
            a, b, c = metrics(FUNCS[filt](Q, **h), y, K)
            rows.append(dict(scenario="xorder", input=inp_t, filter=filt, hp=json.dumps(h, sort_keys=True),
                             val_bal=vb, subject_id=sid, acc=round(a, 4), bal=round(b, 4), auc=round(c, 4)))
if n_test == 0:
    raise FileNotFoundError(DUMP_DIR)
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for inp_s, inp_t in PAIRS:
    for filt in FILTS:
        v = [r["acc"] for r in rows if r["input"] == inp_t and r["filter"] == filt]
        print(f"xorder {inp_t:8s} {filt:14s} acc={np.mean(v):.3f}")
print(f"[SUCCESS] {OUT_CSV} ({n_test} nguoi)")
