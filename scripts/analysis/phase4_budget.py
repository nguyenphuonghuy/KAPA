"""phase4_budget.py -- E4 (2026-11-19): luoi can bang ngan sach cho OATTA-LLR.

KaPA chon trong 48 diem luoi, OATTA-LLR trong 288. O day: danh gia MOI diem luoi cua hai bo loc tren dau vao CumBN
(dong kiem dinh theo trial -> BalAcc de chon; nguoi kiem thu theo trial va xshuf -> bao cao), roi lap R tap con
ngau nhien 48 diem cua luoi OATTA-LLR (RandomState(SUBSET_SEED)), chon RIENG TUNG FOLD nhu phase1_filters.py
(toi da hoa trung binh BalAcc tren dong kiem dinh cua fold, hoa thi lay diem dau theo thu tu luoi) va ghi Acc nguoi
kiem thu. Khong chon gi tren nguoi kiem thu.
Kiem chung: lua chon tren luoi day du (subset=-1) phai trung Acc trong HP_DIRS (*_filters.csv, scenario order,
input bn_cum) va mismatch (xshuf); sai thi dung.

Bien moi truong: DUMP_DIR, OUT_CSV, R (100), SUBSET_SEED (0), HP_DIRS (':'), MM_DIRS (':', *_filters.csv xshuf).
Output: 1 dong / (filter, subset, nguoi kiem thu): acc_order, bal_order, acc_xshuf, bal_xshuf, val_bal, hp.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import FUNCS, GRIDS, metrics  # noqa: E402

DUMP_DIR = os.environ["DUMP_DIR"].rstrip("/")
OUT_CSV = os.environ["OUT_CSV"]
R = int(os.environ.get("R", "100"))
SUBSET_SEED = int(os.environ.get("SUBSET_SEED", "0"))
HP_DIRS = os.environ["HP_DIRS"].replace("+", ":").split(":")
MM_DIRS = os.environ["MM_DIRS"].replace("+", ":").split(":")
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
name = os.path.basename(DUMP_DIR)
FILTS = ("kapa_momd_n32", "oatta_llr")
SUB = 48

S = []
for f in sorted(glob.glob(os.path.join(DUMP_DIR, "fold*_*.npz"))):
    z = np.load(f, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta["shuffle_seed"] != 0:
        raise ValueError(f)
    S.append(dict(role=meta["role"], sid=meta["subject_id"], fold=meta["fold"], y=z["y"],
                  Pc=z["P_bn_cum"].astype(np.float64), Pcs=z["P_bn_cum_shuf"].astype(np.float64)))
K = S[0]["Pc"].shape[1]
test = sorted([s for s in S if s["role"] == "test"], key=lambda s: s["sid"])
val = [s for s in S if s["role"] == "val"]

# tham chieu: Acc da bao cao (luoi day du)
ref = {}
for dirs, scen in ((HP_DIRS, "order"), (MM_DIRS, "xshuf")):
    for d in dirs:
        p = os.path.join(d, f"{name}_filters.csv")
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            if r["scenario"] == scen and r["input"] in ("bn_cum", "bn_cum_shuf") and r["filter"] in FILTS:
                ref[(scen, r["filter"], r["subject_id"])] = float(r["acc"])

rows = []
rng = np.random.RandomState(SUBSET_SEED)
subsets = {"oatta_llr": [np.sort(rng.choice(len(GRIDS["oatta_llr"]), SUB, replace=False)) for _ in range(R)]}
for flt in FILTS:
    G = GRIDS[flt]
    vb = {}  # (fold) -> array (len G) trung binh BalAcc kiem dinh
    for fo in sorted({s["fold"] for s in test}):
        vs = [v for v in val if v["fold"] == fo]
        if not vs:
            raise RuntimeError(f"fold {fo} khong co dong kiem dinh")
        vb[fo] = np.array([np.mean([metrics(FUNCS[flt](v["Pc"], **g), v["y"], K)[1] for v in vs]) for g in G])
    for s in test:
        perm = np.random.RandomState(0).permutation(len(s["y"]))
        res = np.array([metrics(FUNCS[flt](s["Pc"], **g), s["y"], K)[:2] +
                        metrics(FUNCS[flt](s["Pcs"][perm], **g), s["y"][perm], K)[:2] for g in G])
        v = vb[s["fold"]]
        sets = [(-1, np.arange(len(G)))] + list(enumerate(subsets.get(flt, [])))
        for r_i, idx in sets:
            j = idx[int(np.argmax(v[idx]))]  # argmax lay diem dau khi hoa, giong '>' trong phase1_filters
            ao, bo, ax, bx = res[j]
            if r_i == -1:
                for scen, a in (("order", ao), ("xshuf", ax)):
                    k = (scen, flt, s["sid"])
                    if k not in ref:
                        raise RuntimeError(f"thieu tham chieu {k}")
                    if abs(round(a, 4) - ref[k]) > 1e-4:
                        raise RuntimeError(f"lech tham chieu {k}: {a:.4f} vs {ref[k]}")
            rows.append(dict(filter=flt, subset=r_i, subject_id=s["sid"], acc_order=round(ao, 4),
                             bal_order=round(bo, 4), acc_xshuf=round(ax, 4), bal_xshuf=round(bx, 4),
                             val_bal=round(float(v[j]), 4), hp=json.dumps(G[j], sort_keys=True)))
    print(f"[INFO] {name} {flt} xong", flush=True)
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong)")
