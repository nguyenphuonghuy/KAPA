"""phase3_mismatch.py -- kiem KHONG KHOP kich ban (2026-11-18).

Cau hoi: khi trien khai, ta khong biet dong kiem thu co thu tu (theo trial) hay khong. Neu sieu tham so cua
bo loc duoc chon tren dong kiem dinh THEO TRIAL, roi bo loc gap dong kiem thu XAO TRON, bo loc nao van an toan?
Thiet ke KaPA (kadapt) du doan: tu nhan ra dong khong ben va tu tat; sticky/LDS voi muc lam muot co dinh thi hai.

Cach lam: KHONG chon lai. Lay dung sieu tham so ma phase1_filters.py da chon cho tung nguoi kiem thu o kich
ban 'order' (cot hp, chon tren nguoi kiem dinh cua fold do, dong theo trial), ap len dong kiem thu xao tron
(hoan vi RandomState(shuffle_seed), giong phase1_filters.py). Dau vao xac suat cua dong xao tron la ban
da chay TTA tren dong xao tron (vd bn_cum_shuf), vi CumBN cung chay theo thu tu dong.

Bien moi truong: DUMP_DIR (mot thu muc dump), HP_DIRS (cac thu muc *_filters.csv, ngan bang ':'),
OUT_CSV (tu choi ghi de). Output: cung cot voi phase1_filters.py, scenario = 'xshuf'.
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
HP_DIRS = os.environ["HP_DIRS"].split(":")
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
# (dau vao luc chon o kich ban order, dau vao tren dong kiem thu xao tron)
PAIRS = [("no_tta", "no_tta"), ("bn_cum", "bn_cum_shuf")]
PAIRS += [(x, x + "_shuf") for x in os.environ.get("EXTRA_INPUTS", "").replace("+", ",").split(",") if x]  # nhom 3 G2
FILTS = os.environ.get("MM_FILTERS", "none,sticky,oatta,kadapt,lds,lds_rts").replace("+", ",").split(",")  # them oatta_llr (2026-11-18)

name = os.path.basename(DUMP_DIR)
hp = {}  # (input_order, filter, sid) -> (hp dict, val_bal)
for d in HP_DIRS:
    f = os.path.join(d, f"{name}_filters.csv")
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    with open(f) as fh:
        for r in csv.DictReader(fh):
            if r["scenario"] != "order":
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
    if meta["shuffle_seed"] != 0:
        raise ValueError(f"shuffle_seed {meta['shuffle_seed']} != 0")
    sid = meta["subject_id"]
    y = z["y"]
    K = z["P_no_tta"].shape[1]
    perm = np.random.RandomState(meta["shuffle_seed"]).permutation(len(y))
    for inp_o, inp_t in PAIRS:
        Q = z["P_" + inp_t].astype(np.float64)[perm]
        for filt in FILTS:
            if (inp_o, filt, sid) not in hp:
                raise RuntimeError(f"thieu hp: {name} {inp_o} {filt} nguoi {sid}")
            h, vb = hp[(inp_o, filt, sid)]
            a, b, c = metrics(FUNCS[filt](Q, **h), y[perm], K)
            rows.append(dict(scenario="xshuf", input=inp_t, filter=filt, hp=json.dumps(h, sort_keys=True),
                             val_bal=vb, subject_id=sid, acc=round(a, 4), bal=round(b, 4), auc=round(c, 4)))
if n_test == 0:
    raise FileNotFoundError(DUMP_DIR)
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for inp_o, inp_t in PAIRS:
    for filt in FILTS:
        v = [r["acc"] for r in rows if r["input"] == inp_t and r["filter"] == filt]
        print(f"xshuf {inp_t:12s} {filt:8s} acc={np.mean(v):.3f}")
print(f"[SUCCESS] {OUT_CSV} ({n_test} nguoi)")
