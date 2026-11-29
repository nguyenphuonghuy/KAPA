"""
phase8_dump_bnvariants.py -- nhom 3 (2026-11-26, G1 + G2).
Sinh tu phase1_dump_stream.py (giu nguyen RNG, tach tap kiem dinh theo nguoi, kiem val_bal), chi doi cac bien the BN.
Chi DANH GIA lai checkpoint (khong huan luyen).

Bien the (dong theo trial va hoan vi RandomState(0) tra ve THU TU GOC, nhu dump cu), cho nguoi kiem thu va kiem dinh:
  no_tta, bn_cum, bn_cum_shuf  (chay lai, kiem khop dump goc REF_ROOT: max |chenh| <= TOL, mac dinh 1e-3)
  bn_ema05[_shuf]  EMA thong ke batch, xuat phat tu thong ke nguon, dong luong 0,05 (= RBN cua RoTTA), batch 32
  bn_ema20[_shuf]  nhu tren, dong luong 0,2
  bn_cum_b1[_shuf] CumBN cap nhat tung cua so (batch 1, nhan qua hoan toan)
Rieng nguoi kiem thu, tren 3 hoan vi THU TU TRIAL (stream_variants.trial_perms, nhu X6), theo THU TU DONG cua hoan vi:
  P_<tpermk>__<bien the> voi bien the bn_adapt (batch 32), bn_ema05, bn_ema20, bn_cum_b1; idx_<tpermk>.
Bien moi truong: nhu phase1_dump_stream.py (DATASET SESSION BACKBONE SEED MAX_FOLDS OUT_DIR SEED_E4_ROOT) + REF_ROOT TOL.
Output (tu choi ghi de): $OUT_DIR/<tag>/fold{fi:02d}_{role}_{sid}.npz (y, trial, meta, P_*, idx_*), check.csv
"""
import copy
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "common"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "external", "eegain"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
from tta_methods import apply_bn_adapt, model_fn  # noqa: E402
from stream_variants import trial_perms  # noqa: E402
import eegain  # noqa: E402
from eegain.data import EEGDataloader  # noqa: E402

DATASET = os.environ.get("DATASET", "").upper()
if DATASET not in ("SEED", "SEED_IV", "DREAMER", "AMIGOS"):
    raise ValueError("DATASET phai la SEED|SEED_IV|DREAMER|AMIGOS")
IS_SEED = DATASET in ("SEED", "SEED_IV")
LABEL_TYPE = os.environ.get("LABEL_TYPE", "V").upper()
if not IS_SEED and LABEL_TYPE not in ("V", "A"):
    raise ValueError("LABEL_TYPE phai la V|A")
SESSION = int(os.environ.get("SESSION", "1"))
BACKBONE = os.environ.get("BACKBONE", "eegnet")
SEED = int(os.environ.get("SEED", "2025"))
MAX_FOLDS = int(os.environ.get("MAX_FOLDS", "0"))
USER = os.environ.get("USER", "unknown")
OUT_ROOT = os.environ.get("OUT_DIR", os.path.join(PROJECT_ROOT, "dumps", "phase1"))
SEED_E4_ROOT = os.environ.get("SEED_E4_ROOT", os.path.join(PROJECT_ROOT, "checkpoints", "seed"))
BATCH = int(os.environ.get("BATCH", "32"))  # E7 X5 (2026-11-23): mac dinh 32 nhu cu
SHUF_SEED = 0
PRIOR_N = 8
REF_ROOT = os.environ["REF_ROOT"]
TOL = float(os.environ.get("TOL", "1e-3"))
if BATCH != 32:
    raise ValueError("nhom 3 G2 chi dung BATCH=32 (so voi dump goc)")
task = f"s{SESSION}" if IS_SEED else ("valence" if LABEL_TYPE == "V" else "arousal")
tag = f"{DATASET}_{task}_{BACKBONE}_seed{SEED}"
out_dir = os.path.join(OUT_ROOT, tag)
if os.path.exists(out_dir):
    raise FileExistsError(f"Tu choi ghi de: {out_dir}")
ref_dir = os.path.join(REF_ROOT, tag)
if not os.path.isdir(ref_dir):
    raise FileNotFoundError(ref_dir)

# RNG: DUNG thu tu cua run_tta_*.py -- seed truoc khi nap du lieu va truoc loso().
torch.set_num_threads(int(os.environ.get("NCPUS", "4")))
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] {tag} device={device}", flush=True)

if IS_SEED:
    from seed_dataset import DEFAULT_ROOT, N_CHANNELS, N_CLASSES, SEEDRaw
    dataset = SEEDRaw(DEFAULT_ROOT[DATASET], session=SESSION, dataset=DATASET)
    CH, K = N_CHANNELS, N_CLASSES[DATASET]
else:
    from eegain.data.datasets import AMIGOS, DREAMER
    K, CH = 2, 14
    if DATASET == "DREAMER":
        tf = eegain.transforms.Construct([eegain.transforms.Segment(duration=4, overlap=0)])
        dataset = DREAMER(root=os.path.join(os.environ.get("KAPA_DATA", "data"), "DREAMER.mat"), transform=tf,
                          label_type=LABEL_TYPE, ground_truth_threshold=3)
    else:
        tf = eegain.transforms.Construct([
            eegain.transforms.DropChannels(["ECG_Right", "ECG_Left", "GSR"]),
            eegain.transforms.NotchFilter(freq=50),
            eegain.transforms.Segment(duration=4, overlap=0)])
        dataset = AMIGOS(root=os.path.join(os.environ.get("KAPA_DATA", "data"), "AMIGOS"), transform=tf, label_type=LABEL_TYPE,
                         ground_truth_threshold=4.5, preprocessed=True)
print("[INFO] dataset loaded", flush=True)


def ckpt_path(sid):
    if IS_SEED:
        return os.path.join(SEED_E4_ROOT, "checkpoints", f"{DATASET}_{task}_{BACKBONE}_seed{SEED}", f"subject_{sid}_best.pt")
    suf_m = "" if BACKBONE == "eegnet" else f"_{BACKBONE}"
    suf_s = "" if SEED == 2025 else f"_seed{SEED}"
    return os.path.join(PROJECT_ROOT, "checkpoints", f"{DATASET}_{task}{suf_m}{suf_s}", f"subject_{sid}_best.pt")


_ids = list(dataset.__get_subject_ids__())
_check_ids = _ids[:MAX_FOLDS] if MAX_FOLDS else _ids
_missing = [ckpt_path(i) for i in _check_ids if not os.path.exists(ckpt_path(i))]
if _missing:
    raise FileNotFoundError(f"Thieu {len(_missing)} checkpoint, vd {_missing[:3]}")

# So cua so moi nguoi (de tach tap kiem dinh gop thanh tung nguoi). Doc mot lan; KHONG dung RNG.
_state = np.random.get_state()
n_win = {}
for i in _ids:
    d = dataset.__get_subject__(i)
    n_win[i] = int(sum(v.shape[0] for v in d[0].values()))
if not all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
           for a, b in zip(_state, np.random.get_state())):
    raise RuntimeError("Doc so cua so da lam doi RNG numpy -> tap kiem dinh se lech voi luc huan luyen")


# bien the BN (giong diagnose_stream_purity.py, E6)
class CumBN(nn.Module):
    def __init__(self, bn):
        super().__init__()
        self.bn = bn
        C = bn.num_features
        self.register_buffer("s1", torch.zeros(C, dtype=torch.float64))
        self.register_buffer("s2", torch.zeros(C, dtype=torch.float64))
        self.cnt = 0

    def forward(self, x):
        dims = [0] + list(range(2, x.dim()))
        xd = x.double()
        self.s1 += xd.sum(dims)
        self.s2 += (xd * xd).sum(dims)
        self.cnt += x.numel() // x.shape[1]
        mu = self.s1 / self.cnt
        var = (self.s2 / self.cnt - mu * mu).clamp_min(0)
        shape = [1, -1] + [1] * (x.dim() - 2)
        y = (x - mu.float().view(shape)) / torch.sqrt(var.float().view(shape) + self.bn.eps)
        if self.bn.affine:
            y = y * self.bn.weight.view(shape) + self.bn.bias.view(shape)
        return y


class EMABN(nn.Module):
    """RBN kieu RoTTA: thong ke chay xuat phat tu thong ke nguon, moi batch cap nhat (1-m)*cu + m*batch roi chuan hoa
    bang thong ke DA cap nhat (gom batch hien tai)."""
    def __init__(self, bn, m):
        super().__init__()
        self.bn, self.m = bn, float(m)
        self.register_buffer("mu", bn.running_mean.detach().clone())
        self.register_buffer("var", bn.running_var.detach().clone())

    def forward(self, x):
        dims = [0] + list(range(2, x.dim()))
        self.mu = (1 - self.m) * self.mu + self.m * x.mean(dims)
        self.var = (1 - self.m) * self.var + self.m * x.var(dims, unbiased=False)
        shape = [1, -1] + [1] * (x.dim() - 2)
        y = (x - self.mu.view(shape)) / torch.sqrt(self.var.view(shape) + self.bn.eps)
        if self.bn.affine:
            y = y * self.bn.weight.view(shape) + self.bn.bias.view(shape)
        return y


def replace_bn(model, make):
    n = 0
    for mod in list(model.modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d)):
                setattr(mod, cname, make(child))
                n += 1
    if n == 0:
        raise RuntimeError("Khong tim thay lop BN")


def fresh(state):
    m = model_fn(device, CH, K, model_name=BACKBONE)
    m.load_state_dict(copy.deepcopy(state))
    m.eval()
    return m


def probs(model, dl):
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(F.softmax(model(x.to(device)), dim=1).cpu())
    return torch.cat(out).numpy()


def make(state, kind):
    m = fresh(state)
    if kind == "bn_adapt":
        apply_bn_adapt(m)
    elif kind in ("bn_cum", "bn_cum_b1"):
        replace_bn(m, lambda bn: CumBN(bn).to(device)); m.eval()
    elif kind in ("bn_ema05", "bn_ema20"):
        mom = 0.05 if kind == "bn_ema05" else 0.2
        replace_bn(m, lambda bn: EMABN(bn, mom).to(device)); m.eval()
    elif kind != "no_tta":
        raise ValueError(kind)
    return m


def run_on(state, kind, X):
    """Mo hinh MOI cho moi lan chay; X theo thu tu dong; tra P theo thu tu dong."""
    b = 1 if kind == "bn_cum_b1" else BATCH
    dl = DataLoader(TensorDataset(X, torch.zeros(len(X))), batch_size=b, shuffle=False)
    return probs(make(state, kind), dl)


STREAM_KINDS = ["bn_cum", "bn_ema05", "bn_ema20", "bn_cum_b1"]
TP_KINDS = ["bn_adapt", "bn_ema05", "bn_ema20", "bn_cum_b1"]


def run_stream(state, X, tt, role):
    n = len(X)
    perm = np.random.RandomState(SHUF_SEED).permutation(n)
    Xp = X[torch.as_tensor(perm)]
    out = {"no_tta": run_on(state, "no_tta", X)}
    for kd in STREAM_KINDS:
        out[kd] = run_on(state, kd, X)
        Ps = run_on(state, kd, Xp)
        P = np.empty_like(Ps); P[perm] = Ps
        out[kd + "_shuf"] = P
    idx = {}
    if role == "test":
        for vn, ix in trial_perms(tt):
            idx[vn] = ix
            for kd in TP_KINDS:
                out[f"{vn}__{kd}"] = run_on(state, kd, X[torch.as_tensor(ix)])
    return out, idx


def metr(P, y):
    pred = P.argmax(1)
    if K == 2:
        auc = roc_auc_score(y, P[:, 1]) if len(np.unique(y)) == 2 else float("nan")
    else:
        v = [roc_auc_score((y == c).astype(int), P[:, c]) for c in range(K) if 0 < (y == c).sum() < len(y)]
        auc = float(np.mean(v)) if v else float("nan")
    return accuracy_score(y, pred), balanced_accuracy_score(y, pred), auc


os.makedirs(out_dir)
VARS = ["no_tta"] + [k + s for k in STREAM_KINDS for s in ("", "_shuf")]
fc = open(os.path.join(out_dir, "check.csv"), "w", newline="")
wc = csv.writer(fc)
wc.writerow(["fold", "role", "subject_id", "maxdiff_no_tta", "maxdiff_bn_cum", "maxdiff_bn_cum_shuf", "sec"])
fs = open(os.path.join(out_dir, "summary.csv"), "w", newline="")
ws = csv.writer(fs)
ws.writerow(["fold", "role", "subject_id", "variant", "n", "acc", "bal", "auc"])
fv = open(os.path.join(out_dir, "valcheck.csv"), "w", newline="")
wv = csv.writer(fv)
wv.writerow(["fold", "test_sid", "val_sids", "train_sids", "n_val", "val_bal_ckpt"])
t0 = time.time()
n_done = 0
for fi, fold in enumerate(EEGDataloader(dataset, batch_size=BATCH).loso()):
    if MAX_FOLDS and fi >= MAX_FOLDS:
        break
    sid = fold["test_subject_indexes"][0]
    val_ids = list(fold["val_subject_indexes"])
    state = torch.load(ckpt_path(sid), map_location=device)

    # Kiem chung tap kiem dinh: BalAcc cua checkpoint tren tap kiem dinh gop (eval mode).
    m = fresh(state)
    Pv, Yv = [], []
    with torch.no_grad():
        for x, y in fold["val"]:
            Pv.append(m(x.to(device)).argmax(1).cpu())
            Yv.append(y)
    Pv, Yv = torch.cat(Pv).numpy(), torch.cat(Yv).numpy()
    val_bal = balanced_accuracy_score(Yv, Pv)
    if len(Yv) != sum(n_win[i] for i in val_ids):
        raise RuntimeError(f"fold {fi}: so cua so kiem dinh {len(Yv)} != tong theo nguoi")
    wv.writerow([fi, sid, ":".join(map(str, val_ids)), ":".join(map(str, fold["train_subject_indexes"])),
                 len(Yv), f"{val_bal:.6f}"])

    # Dong: nguoi kiem thu + tung nguoi kiem dinh.
    Xt = torch.cat([x for x, _ in fold["test"]]); Yt = torch.cat([y for _, y in fold["test"]])
    Xv = torch.cat([x for x, _ in fold["val"]]); Yv_t = torch.cat([y for _, y in fold["val"]])
    tv = np.asarray(fold["val_videos"]); tt = np.asarray(fold["test_videos"])
    if len(tt) != len(Yt) or len(tv) != len(Yv_t):
        raise RuntimeError(f"fold {fi}: do dai trial id khong khop")
    streams = [("test", sid, Xt, Yt, tt)]
    off = 0
    for i in val_ids:
        n = n_win[i]
        streams.append(("val", i, Xv[off:off + n], Yv_t[off:off + n], tv[off:off + n]))
        off += n
    for role, s_id, X, Y, trial in streams:
        t1 = time.time()
        Ps, IDX = run_stream(state, X, trial, role)
        y = Y.numpy().astype(int)
        ref = np.load(os.path.join(ref_dir, f"fold{fi:02d}_{role}_{s_id}.npz"), allow_pickle=False)
        if not (np.array_equal(y, ref["y"]) and np.array_equal(trial, ref["trial"])):
            raise RuntimeError(f"fold {fi} {role} {s_id}: y/trial lech dump goc")
        dif = [float(np.abs(Ps[v] - ref["P_" + v]).max()) for v in ("no_tta", "bn_cum", "bn_cum_shuf")]
        if max(dif) > TOL:
            raise RuntimeError(f"fold {fi} {role} {s_id}: lech dump goc {dif}")
        wc.writerow([fi, role, s_id] + [f"{d:.3e}" for d in dif] + [f"{time.time() - t1:.1f}"]); fc.flush()
        for v in VARS:
            a, b, c = metr(Ps[v], y)
            ws.writerow([fi, role, s_id, v, len(y), f"{a:.6f}", f"{b:.6f}", f"{c:.6f}"])
        meta = dict(dataset=DATASET, task=task, backbone=BACKBONE, seed=SEED, fold=fi, role=role,
                    subject_id=str(s_id), test_sid=str(sid), batch=BATCH, shuffle_seed=SHUF_SEED,
                    variants=sorted(Ps), tperms=sorted(IDX))
        np.savez_compressed(os.path.join(out_dir, f"fold{fi:02d}_{role}_{s_id}.npz"), y=y, trial=trial,
                            meta=json.dumps(meta), **{f"P_{v}": P.astype(np.float32) for v, P in Ps.items()},
                            **{f"idx_{v}": ix.astype(np.int64) for v, ix in IDX.items()})
    fs.flush(); fv.flush()
    n_done += 1
    print(f"[fold {fi + 1}] test={sid} val={val_ids} val_bal_ckpt={val_bal:.4f} ({time.time() - t0:.0f}s)", flush=True)

fs.close(); fv.close(); fc.close()
exp = len(_check_ids)
if n_done != exp:
    raise RuntimeError(f"Chi xong {n_done}/{exp} fold")
print(f"[SUCCESS] {n_done} fold -> {out_dir}")
