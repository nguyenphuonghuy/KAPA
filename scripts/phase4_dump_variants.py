"""
phase4_dump_variants.py -- E1/E2 (2026-11-19): chay BN tich luy nhan qua (CumBN) THAT tren tung
bien the dong tham do cua NGUOI KIEM THU, thay cho dau vao xap xi cua phase4_probe.py.

Chi DANH GIA lai checkpoint (khong huan luyen, khong chon gi). Thiet ke KaPA da co dinh; sieu tham so bo loc lay tu
dong 'order' cua *_filters.csv (chon tren nguoi kiem dinh) khi chay phase4_probe.py voi REAL_DIR.

Bien the (chi so tu scripts/common/stream_variants.py, dung chung voi phase4_probe.py):
  block{1,2,4,8,16,64}, trunc{4,8,16}, o2s, s2o  (E1)   va   shuf1..shuf4 (hoan vi RandomState(1..4), E2)
Voi moi bien the: P_<ten> (len(idx), K) = xac suat CumBN theo THU TU DONG cua bien the, va idx_<ten>.

Kiem chung voi dump goc (REF_ROOT, mac dinh results/phase2_dump): y, trial trung khop; CumBN chay lai tren dong
theo trial va tren hoan vi RandomState(0) khop P_bn_cum / P_bn_cum_shuf (max |chenh| ghi vao check.csv, dung neu
> TOL, mac dinh 1e-3).

Bien moi truong: DATASET LABEL_TYPE SESSION BACKBONE SEED MAX_FOLDS (nhu phase1_dump_stream.py)
                 OUT_DIR (bat buoc)  REF_ROOT  TOL
Output (tu choi ghi de): $OUT_DIR/{tag}/fold{fi:02d}_test_{sid}.npz (keys y, P_<ten>, idx_<ten>, meta), check.csv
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
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "common"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "external", "eegain"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
from tta_methods import model_fn  # noqa: E402
from stream_variants import extra_shuffles, trial_perms, variants  # noqa: E402
import eegain  # noqa: E402
from eegain.data import EEGDataloader  # noqa: E402

DATASET = os.environ.get("DATASET", "").upper()
if DATASET not in ("SEED", "SEED_IV", "DREAMER", "AMIGOS"):
    raise ValueError("DATASET phai la SEED|SEED_IV|DREAMER|AMIGOS")
IS_SEED = DATASET in ("SEED", "SEED_IV")
LABEL_TYPE = os.environ.get("LABEL_TYPE", "V").upper()
SESSION = int(os.environ.get("SESSION", "1"))
BACKBONE = os.environ.get("BACKBONE", "eegnet")
SEED = int(os.environ.get("SEED", "2025"))
MAX_FOLDS = int(os.environ.get("MAX_FOLDS", "0"))
OUT_ROOT = os.environ["OUT_DIR"]
REF_ROOT = os.environ.get("REF_ROOT", os.path.join(PROJECT_ROOT, "results", "phase2_dump"))
TOL = float(os.environ.get("TOL", "1e-3"))
SEED_E4_ROOT = os.environ.get("SEED_E4_ROOT", os.path.join(PROJECT_ROOT, "checkpoints", "seed"))
BATCH = int(os.environ.get("BATCH", "32"))  # E7 (2026-11-23): mac dinh 32 nhu cu
VARIANT_MODE = os.environ.get("VARIANT_MODE", "default")  # E7 X6: "trialperm" = chi hoan vi thu tu trial
SHUF_SEED = 0
task = f"s{SESSION}" if IS_SEED else ("valence" if LABEL_TYPE == "V" else "arousal")
tag = f"{DATASET}_{task}_{BACKBONE}_seed{SEED}"
out_dir = os.path.join(OUT_ROOT, tag)
ref_dir = os.path.join(REF_ROOT, tag)
if os.path.exists(out_dir):
    raise FileExistsError(f"Tu choi ghi de: {out_dir}")
if not os.path.isdir(ref_dir):
    raise FileNotFoundError(ref_dir)

# RNG: cung thu tu voi phase1_dump_stream.py (seed truoc khi nap du lieu va truoc loso()).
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


class CumBN(nn.Module):  # chep nguyen tu phase1_dump_stream.py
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


def replace_bn(model, make):
    n = 0
    for mod in list(model.modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d)):
                setattr(mod, cname, make(child))
                n += 1
    if n == 0:
        raise RuntimeError("Khong tim thay lop BN")


def cumbn_probs(state, X):
    """Mo hinh MOI (trang thai CumBN rong), chay dong X theo thu tu, batch 32; tra P theo thu tu dong."""
    m = model_fn(device, CH, K, model_name=BACKBONE)
    m.load_state_dict(copy.deepcopy(state))
    m.eval()
    replace_bn(m, lambda bn: CumBN(bn).to(device))
    m.eval()
    dl = DataLoader(TensorDataset(X, torch.zeros(len(X))), batch_size=BATCH, shuffle=False)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(F.softmax(m(x.to(device)), dim=1).cpu())
    return torch.cat(out).numpy()


os.makedirs(out_dir)
fc = open(os.path.join(out_dir, "check.csv"), "w", newline="")
wc = csv.writer(fc)
wc.writerow(["fold", "test_sid", "n", "maxdiff_order", "maxdiff_shuf0", "sec"])
t0 = time.time()
n_done = 0
n_exp = None
for fi, fold in enumerate(EEGDataloader(dataset, batch_size=BATCH).loso()):
    if MAX_FOLDS and fi >= MAX_FOLDS:
        break
    t1 = time.time()
    sid = fold["test_subject_indexes"][0]
    ref = np.load(os.path.join(ref_dir, f"fold{fi:02d}_test_{sid}.npz"), allow_pickle=False)
    state = torch.load(ckpt_path(sid), map_location=device)
    Xt = torch.cat([x for x, _ in fold["test"]]); Yt = torch.cat([y for _, y in fold["test"]])
    tt = np.asarray(fold["test_videos"])
    y = Yt.numpy().astype(int)
    if not (np.array_equal(y, ref["y"]) and np.array_equal(tt, ref["trial"])):
        raise RuntimeError(f"fold {fi}: y/trial lech dump goc")
    n = len(y)
    # kiem chung: CumBN theo trial va tren hoan vi RandomState(0) phai khop dump goc
    d_order = float(np.abs(cumbn_probs(state, Xt) - ref["P_bn_cum"]).max())
    perm0 = np.random.RandomState(SHUF_SEED).permutation(n)
    d_shuf = float(np.abs(cumbn_probs(state, Xt[torch.as_tensor(perm0)]) - ref["P_bn_cum_shuf"][perm0]).max())
    if max(d_order, d_shuf) > TOL:
        raise RuntimeError(f"fold {fi}: CumBN chay lai lech dump goc ({d_order:.2e}, {d_shuf:.2e})")
    if VARIANT_MODE == "trialperm":
        V = trial_perms(tt)
    else:
        V = [(vn, idx) for vn, idx, _ in variants(n, tt, SHUF_SEED) if vn != "order"] + extra_shuffles(n)
    save = {}
    for vn, idx in V:
        save["P_" + vn] = cumbn_probs(state, Xt[torch.as_tensor(idx)]).astype(np.float32)
        save["idx_" + vn] = idx.astype(np.int64)
    meta = dict(dataset=DATASET, task=task, backbone=BACKBONE, seed=SEED, fold=fi, role="test",
                subject_id=str(sid), batch=BATCH, shuffle_seed=SHUF_SEED, variants=[v for v, _ in V])
    np.savez_compressed(os.path.join(out_dir, f"fold{fi:02d}_test_{sid}.npz"), y=y, meta=json.dumps(meta), **save)
    wc.writerow([fi, sid, n, f"{d_order:.3e}", f"{d_shuf:.3e}", f"{time.time() - t1:.1f}"]); fc.flush()
    n_done += 1
    print(f"[fold {fi + 1}] test={sid} n={n} diff={d_order:.1e}/{d_shuf:.1e} ({time.time() - t0:.0f}s)", flush=True)
fc.close()
n_ref = len([f for f in os.listdir(ref_dir) if "_test_" in f])
exp = min(MAX_FOLDS, n_ref) if MAX_FOLDS else n_ref
if n_done != exp:
    raise RuntimeError(f"Chi xong {n_done}/{exp} fold")
print(f"[SUCCESS] {n_done} fold -> {out_dir}")
