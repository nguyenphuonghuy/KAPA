"""phase4_dev.py -- danh gia PHAT TRIEN cho ban sua KaPA, CHI tren nguoi kiem dinh (2026-11-19).

Khong doc file role=test (kiem tra ten file va meta). Moi fold LOSO co 3 nguoi kiem dinh. Kiem dinh cheo ben trong:
voi moi nguoi kiem dinh v, sieu tham so cua tung bo loc duoc chon tren 2 nguoi kiem dinh con lai cua fold
(Balanced Accuracy, dong theo trial, giong giao thuc chinh), roi danh gia tren v voi moi bien the dong.
Bien the dong va dau vao giong scripts/analysis/phase4_probe.py (order, prefixN, blockB, truncL, o2s, s2o;
no_tta chinh xac, bn_cum xap xi voi block/trunc/s2o/nua sau o2s).
Bien moi truong: DUMP_DIR, OUT_CSV, FILTERS (mac dinh none,kadapt,kapa_mom,oatta_llr). Chi numpy.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import FUNCS, GRIDS, metrics  # noqa: E402

DUMP_DIR = os.environ["DUMP_DIR"].rstrip("/")
OUT_CSV = os.environ["OUT_CSV"]
FILTS = os.environ.get("FILTERS", "none,kadapt,kapa_mom,oatta_llr").replace("+", ",").split(",")
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)


def block_perm(n, b, seed=1):
    blocks = [np.arange(i, min(i + b, n)) for i in range(0, n, b)]
    order = np.random.RandomState(seed).permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def variants(z, meta):
    y, tr = z["y"], z["trial"]
    n = len(y)
    Pc, Pcs = z["P_bn_cum"].astype(np.float64), z["P_bn_cum_shuf"].astype(np.float64)
    sperm = np.random.RandomState(meta["shuffle_seed"]).permutation(n)
    half = (n // 2 // 32) * 32
    V = [("order", np.arange(n), Pc)]
    for b in (1, 2, 4, 8, 16, 64):
        idx = block_perm(n, b); V.append((f"block{b}", idx, Pcs[idx]))
    for L in (4, 8, 16):
        idx = np.concatenate([np.where(tr == t)[0][:L] for t in dict.fromkeys(tr.tolist())])
        V.append((f"trunc{L}", idx, Pc[idx]))
    rest = np.setdiff1d(np.arange(n), np.arange(half))
    rs = rest[np.random.RandomState(2).permutation(len(rest))]
    V.append(("o2s", np.concatenate([np.arange(half), rs]), np.concatenate([Pc[:half], Pcs[rs]])))
    first = sperm[:half]; second = np.sort(np.setdiff1d(np.arange(n), first))
    V.append(("s2o", np.concatenate([first, second]), Pcs[np.concatenate([first, second])]))
    return V


# nap chi nguoi kiem dinh
folds = defaultdict(list)
for f in sorted(glob.glob(os.path.join(DUMP_DIR, "fold*_val_*.npz"))):
    z = np.load(f, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta["role"] != "val":
        raise RuntimeError(f"khong phai val: {f}")
    folds[meta["fold"]].append((meta, {k: z[k] for k in ("y", "trial", "P_no_tta", "P_bn_cum", "P_bn_cum_shuf")}))
if not folds:
    raise FileNotFoundError(DUMP_DIR)
K = next(iter(folds.values()))[0][1]["P_no_tta"].shape[1]

rows = []
for fold, vs in sorted(folds.items()):
    if len(vs) < 2:
        raise RuntimeError(f"fold {fold} co {len(vs)} nguoi kiem dinh")
    for inp, key in (("bn_cum", "P_bn_cum"), ("no_tta", "P_no_tta")):
        # bang BalAcc (dong theo trial) cua moi diem luoi tren moi nguoi kiem dinh cua fold
        tab = {flt: np.array([[metrics(FUNCS[flt](d[key].astype(np.float64), **g), d["y"], K)[1]
                               for g in GRIDS[flt]] for _, d in vs]) for flt in FILTS}
        for i, (meta, d) in enumerate(vs):
            others = [j for j in range(len(vs)) if j != i]
            for flt in FILTS:
                gi = int(np.argmax(tab[flt][others].mean(0)))
                g = GRIDS[flt][gi]
                for vname, idx, PcV in variants(d, meta):
                    PV = PcV if inp == "bn_cum" else d["P_no_tta"].astype(np.float64)[idx]
                    out = FUNCS[flt](PV, **g)
                    yy = d["y"][idx]
                    a, b, au = metrics(out, yy, K)
                    rows.append(dict(fold=fold, val_sid=meta["subject_id"], input=inp, filter=flt, variant=vname,
                                     hp=json.dumps(g, sort_keys=True), acc=round(a, 4), bal=round(b, 4),
                                     auc=round(au, 4)))
                    if vname == "order":
                        for N in (32, 64, 128, 256):
                            a2, b2, _ = metrics(out[:N], yy[:N], K)
                            rows.append(dict(fold=fold, val_sid=meta["subject_id"], input=inp, filter=flt,
                                             variant=f"prefix{N}", hp=json.dumps(g, sort_keys=True),
                                             acc=round(a2, 4), bal=round(b2, 4), auc=""))
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong, {len(folds)} fold)")
