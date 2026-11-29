"""
phase1_filters.py -- Pha 1b: thu offline cac bo loc theo thoi gian tren xac suat da luu (phase1_dump_stream.py).
Chi numpy/scipy (chay duoc tren login node; khong import torch).

Kich ban dong (moi dong = mot nguoi, thu tu cua so):
  order : thu tu trial (thu tu goc cua bo nap) -- dau vao xac suat: no_tta, bn_adapt, bn_cum, bn_prior8
  shuf  : hoan vi RandomState(0) (dung hoan vi cua luc dump) -- dau vao: no_tta, bn_adapt_shuf
Bo loc (nhan qua, tung cua so):
  none     : argmax xac suat dau vao
  sticky   : HMM loc tien, ma tran chuyen co dinh A = s*I + (1-s)/(K-1)*(1-I); sieu tham so s
  oatta    : Kim et al. 2026 (arXiv 2601.21012): C_0 = kappa*I; w_t = exp(-H(q_t)/tau);
             C_t = (1-gamma*w_t) C_{t-1} + gamma*w_t q_{t-1} q_t^T; A_t = chuan hoa hang C_t;
             pi_t = A_{t-1}^T p_{t-1}; p_t ∝ q_t * pi_t (tien nghiem lop deu). Khong co cong LLR.
  kadapt   : nhu adapt nhung do lien tuc tru muc trung ngau nhien ||EMA(q)||^2 (xem f_kadapt).
  lds      : baseline LDS nhan qua (loc Kalman tren log-xac suat, xem f_lds); lds_rts: ban lam tron RTS,
             KHONG nhan qua, chi de tham chieu voi cach dung LDS offline tren SEED.
  adapt    : HMM voi s_t uoc luong truc tuyen: a_t = EMA_beta(1[argmax q_t == argmax q_{t-1}]),
             s_t = clip((a_t - 1/K)/(1 - 1/K), 0, smax) chuyen ve xac suat giu trang thai tren muc ngau nhien.
Chon sieu tham so: luoi, RIENG TUNG FOLD: toi da hoa trung binh Balanced Accuracy tren cac dong kiem dinh
(role=val) CUA CHINH FOLD do (2026-11-18: gop val moi fold se de nguoi kiem thu, von la val o fold
khac, anh huong lua chon), roi bao cao tren nguoi kiem thu cua fold. Cot hp ghi lua chon cua tung fold.

Bien moi truong: DUMP_DIR (thu muc {DATASET}_{task}_{bb}_seed{S} cua phase1_dump_stream.py)  OUT_CSV
Output (tu choi ghi de): OUT_CSV, 1 dong / (kich ban, dau vao, bo loc, nguoi kiem thu) + dong sieu tham so.
"""
import csv
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))

DUMP_DIR = os.environ["DUMP_DIR"]
OUT_CSV = os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(f"Tu choi ghi de: {OUT_CSV}")
from temporal_filters import EPS, FUNCS, GRIDS, auc_ovr, metrics  # noqa: E402,F401
GRIDS = dict(GRIDS)

def load():
    S = []
    for f in sorted(glob.glob(os.path.join(DUMP_DIR, "fold*_*.npz"))):
        d = np.load(f, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        S.append(dict(role=meta["role"], sid=meta["subject_id"], fold=meta["fold"], y=d["y"],
                      shuffle_seed=meta["shuffle_seed"],
                      P={k[2:]: d[k].astype(np.float64) for k in d.files if k.startswith("P_")}))
    if not S:
        raise FileNotFoundError(DUMP_DIR)
    return S


_FS = os.environ.get("FILTERS")  # vd "none,sticky,kadapt" de chay mot phan; mac dinh tat ca
if _FS:
    GRIDS = {k: GRIDS[k] for k in _FS.split(",")}
    if "none" not in GRIDS:
        raise ValueError("FILTERS phai co none (moc so sanh)")
SCEN = {"order": ["no_tta", "bn_adapt", "bn_cum", "bn_prior8", "rotta", "note", "note_iabn", "unmix"],
        "shuf": ["no_tta", "bn_adapt_shuf", "bn_cum_shuf", "rotta_shuf", "note_shuf", "note_iabn_shuf", "unmix_shuf"]}
_EX = [x for x in os.environ.get("EXTRA_INPUTS", "").replace("+", ",").split(",") if x]  # nhom 3 G2 (2026-11-26)
SCEN["order"] += _EX; SCEN["shuf"] += [x + "_shuf" for x in _EX]
if os.environ.get("INPUTS"):  # vd "no_tta,bn_cum,rotta" (ap cho ca hai kich ban, ten _shuf tu them)
    _w = os.environ["INPUTS"].split(",")
    SCEN = {k: [i for i in v if i.replace("_shuf", "") in _w] for k, v in SCEN.items()}

S = load()
K = S[0]["P"]["no_tta"].shape[1]
for s in S:
    if s["shuffle_seed"] != 0:
        raise ValueError(f"shuffle_seed {s['shuffle_seed']} != 0 (dump khac phien ban)")
    n = len(s["y"])
    s["perm"] = np.random.RandomState(s["shuffle_seed"]).permutation(n)
_have = set.intersection(*[set(s["P"]) for s in S])
SCEN = {k: [i for i in v if i in _have] for k, v in SCEN.items()}  # dump cu (r1) khong co bn_cum_shuf
if "no_tta" not in _have:
    raise ValueError("dump thieu no_tta")
val = [s for s in S if s["role"] == "val"]
test = sorted([s for s in S if s["role"] == "test"], key=lambda s: s["sid"])
print(f"[INFO] K={K} test={len(test)} val_streams={len(val)}")


def run(s, scen, inp, filt, hp):
    Q = s["P"][inp]
    y = s["y"]
    if scen == "shuf":
        Q, y = Q[s["perm"]], y[s["perm"]]
    return metrics(FUNCS[filt](Q, **hp), y, K)


rows = []
ref = {}
for scen, inps in SCEN.items():
    for inp in inps:
        for filt, grid in GRIDS.items():
            res, hps = [], []
            for s in test:
                vs = [v for v in val if v["fold"] == s["fold"]]
                if not vs:
                    raise RuntimeError(f"fold {s['fold']} khong co dong kiem dinh")
                best, best_hp = -1, None
                for hp in grid:
                    v = np.mean([run(x, scen, inp, filt, hp)[1] for x in vs])
                    if v > best:
                        best, best_hp = v, hp
                a, b, c = run(s, scen, inp, filt, best_hp)
                res.append((a, b, c)); hps.append(json.dumps(best_hp, sort_keys=True))
                rows.append(dict(scenario=scen, input=inp, filter=filt, hp=hps[-1], val_bal=round(best, 4),
                                 subject_id=s["sid"], acc=round(a, 4), bal=round(b, 4), auc=round(c, 4)))
            ref[(scen, inp, filt)] = np.array(res)
            top = max(set(hps), key=hps.count)
            print(f"{scen:5s} {inp:13s} {filt:6s} hp(pho bien)={top:44s} "
                  f"test acc={np.mean([r[0] for r in res]):.3f} bal={np.mean([r[1] for r in res]):.3f} "
                  f"auc={np.nanmean([r[2] for r in res]):.3f}", flush=True)

print("\n=== so voi no_tta (order, none): Acc, ban tang/tong, Wilcoxon hai phia ===")
base = ref[("order", "no_tta", "none")][:, 0]
for k, v in ref.items():
    if k == ("order", "no_tta", "none"):
        continue
    d = v[:, 0] - base
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    print(f"  {k[0]:5s} {k[1]:13s} {k[2]:6s} dAcc={d.mean():+.3f} wins={int((d > 0).sum())}/{len(d)} p={p:.4f}")

with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT_CSV}")
