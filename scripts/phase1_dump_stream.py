"""
phase1_dump_stream.py -- Pha 1: luu xac suat / dac trung THEO TUNG CUA SO
de thu offline cac bo loc theo thoi gian (OATTA, phuong phap moi) ma khong phai chay lai mang.

Chi DANH GIA lai checkpoint da luu (khong huan luyen). Moi fold LOSO, moi "dong" la MOT nguoi:
  - nguoi kiem thu (role=test)
  - tung nguoi kiem dinh nguon cua fold do (role=val) -- dung de CHON sieu tham so, khong dung nguoi kiem thu.
Tap kiem dinh duoc dung lai bang dung RNG cua lan huan luyen: np.random.seed(SEED) TRUOC khi nap du lieu,
roi lap EEGDataloader.loso() nhu run_tta_*.py (split_subjects la noi duy nhat dung RNG numpy toan cuc).
Kiem chung: Balanced Accuracy cua checkpoint tren tap kiem dinh gop (eval mode, nhu luc chon checkpoint) duoc
ghi vao log; script phan tich doi chieu voi "val_bal" trong log huan luyen.

Bien the (batch 32, cua so giu thu tu goc cua bo nap = thu tu trial):
  no_tta        eval mode (khong phu thuoc thu tu)
  bn_adapt      BN theo batch, thu tu trial
  bn_adapt_shuf BN theo batch, hoan vi co dinh RandomState(0); xac suat duoc tra ve THU TU GOC
  bn_cum        BN tich luy nhan qua (E6), thu tu trial
  bn_cum_shuf   BN tich luy nhan qua tren hoan vi RandomState(0) (r2, 2026-11-18); xac suat tra ve THU TU GOC
  bn_prior8     BN tron nguon N=8 (Schneider et al. 2020), thu tu trial
Dac trung: Z = dau ra _t3a_featurize cua mo hinh no_tta (dau vao lop phan loai).

Bien moi truong: DATASET=SEED|SEED_IV|DREAMER|AMIGOS  LABEL_TYPE=V|A (bo qua voi SEED)  SESSION (SEED, mac dinh 1)
                 BACKBONE (eegnet)  SEED (2025)  MAX_FOLDS (0 = tat ca)
                 OUT_DIR (mac dinh dumps/phase1 trong du an)
                 SEED_E4_ROOT (checkpoint SEED; mac dinh checkpoints/seed trong du an)
Output (tu choi ghi de thu muc da co):
  $OUT_DIR/{DATASET}_{task}_{BACKBONE}_seed{SEED}/fold{fi:02d}_{role}_{sid}.npz
      keys: y (n,), trial (n,), P_<bien the> (n,K), Z (n,d), meta (json)
  $OUT_DIR/.../summary.csv : 1 dong / (fold, role, nguoi, bien the): acc, bal, auc, n
  $OUT_DIR/.../valcheck.csv: 1 dong / fold: test_sid, val_sids, val_bal_ckpt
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
from tta_methods import _t3a_featurize, apply_bn_adapt, model_fn  # noqa: E402
from noniid_tta import run_note, run_rotta, run_unmix  # noqa: E402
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
# B5 (2026-11-28): CKPT_SESSION = phien cua checkpoint (mac dinh = SESSION). Khac SESSION -> chuyen phien:
# checkpoint phien CKPT_SESSION, du lieu phien SESSION. ROLES=test chi dump dong kiem thu.
CKPT_SESSION = int(os.environ.get("CKPT_SESSION", str(SESSION)))
ROLES = set(os.environ.get("ROLES", "test,val").replace("+", ",").split(","))
BACKBONE = os.environ.get("BACKBONE", "eegnet")
SEED = int(os.environ.get("SEED", "2025"))
MAX_FOLDS = int(os.environ.get("MAX_FOLDS", "0"))
USER = os.environ.get("USER", "unknown")
OUT_ROOT = os.environ.get("OUT_DIR", os.path.join(PROJECT_ROOT, "dumps", "phase1"))
SEED_E4_ROOT = os.environ.get("SEED_E4_ROOT", os.path.join(PROJECT_ROOT, "checkpoints", "seed"))
BATCH = int(os.environ.get("BATCH", "32"))  # E7 X5 (2026-11-23): mac dinh 32 nhu cu
SHUF_SEED = 0
PRIOR_N = 8
VARIANT_SET = os.environ.get("VARIANT_SET", "base")  # base | full (them RoTTA/NOTE/NOTE-IABN/UnMix-TNS, Pha 2)
if VARIANT_SET not in ("base", "full"):
    raise ValueError("VARIANT_SET phai la base|full")
task = f"s{SESSION}" if IS_SEED else ("valence" if LABEL_TYPE == "V" else "arousal")
ckpt_task = f"s{CKPT_SESSION}" if IS_SEED else task
if CKPT_SESSION != SESSION and not IS_SEED:
    raise ValueError("CKPT_SESSION chi dung cho SEED/SEED_IV")
tag = (f"{DATASET}_s{CKPT_SESSION}to{SESSION}_{BACKBONE}_seed{SEED}" if CKPT_SESSION != SESSION
       else f"{DATASET}_{task}_{BACKBONE}_seed{SEED}")
out_dir = os.path.join(OUT_ROOT, tag)
if os.path.exists(out_dir):
    raise FileExistsError(f"Tu choi ghi de: {out_dir}")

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
        return os.path.join(SEED_E4_ROOT, "checkpoints", f"{DATASET}_{ckpt_task}_{BACKBONE}_seed{SEED}", f"subject_{sid}_best.pt")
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


class PriorBN(nn.Module):
    def __init__(self, bn, N):
        super().__init__()
        self.bn, self.N = bn, float(N)

    def forward(self, x):
        dims = [0] + list(range(2, x.dim()))
        mu_b = x.mean(dims)
        var_b = x.var(dims, unbiased=False)
        mu = (self.N * self.bn.running_mean + mu_b) / (self.N + 1)
        var = (self.N * self.bn.running_var + var_b) / (self.N + 1)
        shape = [1, -1] + [1] * (x.dim() - 2)
        y = (x - mu.view(shape)) / torch.sqrt(var.view(shape) + self.bn.eps)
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


def run_stream(state, X, Y):
    """Tra ve dict bien the -> P (n,K) theo THU TU GOC, va Z (n,d)."""
    ds = TensorDataset(X, Y)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=False)
    n = len(ds)
    perm = np.random.RandomState(SHUF_SEED).permutation(n)
    dl_shuf = DataLoader(Subset(ds, perm.tolist()), batch_size=BATCH, shuffle=False)
    out = {}
    m = fresh(state)
    out["no_tta"] = probs(m, dl)
    with torch.no_grad():
        Z = torch.cat([_t3a_featurize(m, x.to(device)).cpu() for x, _ in dl]).numpy()
    m = fresh(state); apply_bn_adapt(m); out["bn_adapt"] = probs(m, dl)
    m = fresh(state); apply_bn_adapt(m)
    Ps = probs(m, dl_shuf)
    P = np.empty_like(Ps); P[perm] = Ps
    out["bn_adapt_shuf"] = P
    m = fresh(state); replace_bn(m, lambda bn: CumBN(bn).to(device)); m.eval(); out["bn_cum"] = probs(m, dl)
    m = fresh(state); replace_bn(m, lambda bn: CumBN(bn).to(device)); m.eval()
    Ps = probs(m, dl_shuf)
    P = np.empty_like(Ps); P[perm] = Ps
    out["bn_cum_shuf"] = P
    m = fresh(state); replace_bn(m, lambda bn: PriorBN(bn, PRIOR_N)); m.eval(); out["bn_prior8"] = probs(m, dl)
    if VARIANT_SET == "full":
        Xp = X[torch.as_tensor(perm)]
        meths = {"rotta": lambda Xs: run_rotta(fresh(state), Xs, K, device, batch=BATCH),
                 "note": lambda Xs: run_note(fresh(state), Xs, K, device, iabn=False, batch=BATCH, seed=SEED),
                 "note_iabn": lambda Xs: run_note(fresh(state), Xs, K, device, iabn=True, batch=BATCH, seed=SEED),
                 "unmix": lambda Xs: run_unmix(fresh(state), Xs, K, device, batch=BATCH, seed=SEED)}
        for name, fn in meths.items():
            torch.manual_seed(SEED)  # augment cua RoTTA dung RNG torch toan cuc -> tai lap duoc
            out[name] = fn(X)
            torch.manual_seed(SEED)
            Ps = fn(Xp)
            P = np.empty_like(Ps); P[perm] = Ps
            out[name + "_shuf"] = P
    return out, Z


def metr(P, y):
    pred = P.argmax(1)
    if K == 2:
        auc = roc_auc_score(y, P[:, 1]) if len(np.unique(y)) == 2 else float("nan")
    else:
        v = [roc_auc_score((y == c).astype(int), P[:, c]) for c in range(K) if 0 < (y == c).sum() < len(y)]
        auc = float(np.mean(v)) if v else float("nan")
    return accuracy_score(y, pred), balanced_accuracy_score(y, pred), auc


os.makedirs(out_dir)
VARS = ["no_tta", "bn_adapt", "bn_adapt_shuf", "bn_cum", "bn_cum_shuf", "bn_prior8"]
if VARIANT_SET == "full":
    VARS += [f"{m}{s}" for m in ("rotta", "note", "note_iabn", "unmix") for s in ("", "_shuf")]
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
    streams = [st for st in streams if st[0] in ROLES]
    for role, s_id, X, Y, trial in streams:
        Ps, Z = run_stream(state, X, Y)
        y = Y.numpy().astype(int)
        for v in VARS:
            a, b, c = metr(Ps[v], y)
            ws.writerow([fi, role, s_id, v, len(y), f"{a:.6f}", f"{b:.6f}", f"{c:.6f}"])
        meta = dict(dataset=DATASET, task=task, backbone=BACKBONE, seed=SEED, fold=fi, role=role,
                    subject_id=str(s_id), test_sid=str(sid), batch=BATCH, shuffle_seed=SHUF_SEED, prior_n=PRIOR_N,
                    variant_set=VARIANT_SET, ckpt_session=CKPT_SESSION, data_session=SESSION if IS_SEED else None)
        np.savez_compressed(os.path.join(out_dir, f"fold{fi:02d}_{role}_{s_id}.npz"), y=y, trial=trial,
                            Z=Z.astype(np.float32), meta=json.dumps(meta),
                            **{f"P_{v}": Ps[v].astype(np.float32) for v in VARS})
    fs.flush(); fv.flush()
    n_done += 1
    print(f"[fold {fi + 1}] test={sid} val={val_ids} val_bal_ckpt={val_bal:.4f} ({time.time() - t0:.0f}s)", flush=True)

fs.close(); fv.close()
exp = len(_check_ids)
if n_done != exp:
    raise RuntimeError(f"Chi xong {n_done}/{exp} fold")
print(f"[SUCCESS] {n_done} fold -> {out_dir}")
