"""
run_tta_amigos.py -- TTA experiment (No-TTA | BN-Adapt | TENT) tren AMIGOS, LOSO.

CHUA CHAY DUOC: chua co du lieu AMIGOS tren cluster (can dang ky + tai ban
Preprocessed tu https://www.eecs.qmul.ac.uk/mmv/datasets/amigos/download.html,
xem data/README.md). Script duoc scaffold san theo dung convention cua
run_tta_dreamer.py de dung ngay khi co du lieu; --amigos_root la tham so BAT BUOC.

Chay full (qua PBS, khong tren login node -- import torch/eegain):
    python scripts/run_tta_amigos.py \
        --label_type V --amigos_root $KAPA_DATA/AMIGOS

Test mode (2 fold, 3 epoch -- kiem tra pipeline khong loi):
    ... --test

Cac tham so co the ghi de qua CLI hoac bien moi truong (bien moi truong la fallback,
tien loi khi goi tu PBS): AMIGOS_ROOT, AMIGOS_LABEL_TYPE, AMIGOS_LOG_DIR,
AMIGOS_DEVICE, AMIGOS_NUM_EPOCHS, AMIGOS_RANDOM_SEED.
"""

import argparse
import copy
import csv
import os
import sys
import time

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "common"))
# eegain (PEP 660 editable install) khong tu them thu muc goc repo vao sys.path,
# nhung eegain/models/random.py can `import config` (top-level module o repo goc).
sys.path.insert(0, os.path.join(PROJECT_ROOT, "external", "eegain"))
from tta_methods import (  # noqa: E402
    apply_bn_adapt,
    apply_tent,
    compute_metrics,
    evaluate,
    model_fn,
    train_one_epoch,
)

os.environ.setdefault("LOG_LEVEL", "WARNING")

import eegain  # noqa: E402
from eegain.data import EEGDataloader  # noqa: E402
from eegain.data.datasets import AMIGOS  # noqa: E402

# ARGS
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--amigos_root", type=str,
    default=os.environ.get("AMIGOS_ROOT", ""),
    help="Thu muc goc AMIGOS, phai chua 'Physiological Recordings/Matlab Preprocessed Data/'",
)
parser.add_argument(
    "--label_type", type=str, choices=["V", "A"],
    default=os.environ.get("AMIGOS_LABEL_TYPE", "V").strip().upper(),
)
parser.add_argument(
    "--log_dir", type=str,
    default=os.environ.get("AMIGOS_LOG_DIR", os.path.join(PROJECT_ROOT, "results")),
)
parser.add_argument(
    "--device", type=str, choices=["cpu", "cuda", "auto"],
    default=os.environ.get("AMIGOS_DEVICE", "auto").strip().lower(),
)
parser.add_argument(
    "--num_epochs", type=int,
    default=int(os.environ.get("AMIGOS_NUM_EPOCHS", "100")),
)
parser.add_argument(
    "--max_folds", type=int, default=None,
    help="Gioi han so fold LOSO (mac dinh: chay het toan bo subject, 39 fold)",
)
parser.add_argument(
    "--result_name", type=str, default="",
    help="Ten file CSV ket qua (mac dinh tu dong theo label_type/--test)",
)
parser.add_argument(
    "--seed", type=int,
    default=int(os.environ.get("AMIGOS_RANDOM_SEED", "2025")),
)
parser.add_argument(
    "--model", type=str, choices=["eegnet", "deepconvnet", "shallowconvnet"],
    default=os.environ.get("AMIGOS_MODEL", "eegnet").strip().lower(),
    help="Backbone. Mac dinh eegnet giu nguyen duong dan checkpoint/ket qua cu.",
)
parser.add_argument(
    "--ckpt_dir", type=str, default="",
    help="Thu muc luu checkpoint (mac dinh checkpoints/AMIGOS_{task}[_seed])",
)
parser.add_argument(
    "--test", action="store_true",
    help="Test mode: 2 fold dau, 3 epoch -- kiem tra pipeline end-to-end khong loi",
)
args = parser.parse_args()

if not args.amigos_root:
    raise ValueError(
        "--amigos_root (hoac bien moi truong AMIGOS_ROOT) la bat buoc. "
        "Xem data/README.md de biet cach tai va cau truc thu muc AMIGOS."
    )

# CAU HINH
NUM_CLASSES = 2
CHANNELS = 14            # AMIGOS native 14ch EEG sau khi drop ECG+GSR
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 0.0
LABEL_SMOOTHING = 0.01
GROUND_TRUTH_THR = 4.5    # AMIGOS thang 1-9, nguong giua = 4.5 (giong DEAP)
TENT_LR = 1e-3
TENT_STEPS = 1
METHODS = ["no_tta", "bn_adapt", "tent"]

NUM_EPOCHS = 3 if args.test else args.num_epochs
MAX_FOLDS = args.max_folds
if args.test and MAX_FOLDS is None:
    MAX_FOLDS = 2

if NUM_EPOCHS < 1:
    raise ValueError("--num_epochs phai > 0")
if MAX_FOLDS is not None and MAX_FOLDS < 1:
    raise ValueError("--max_folds phai > 0")

torch.manual_seed(args.seed)
np.random.seed(args.seed)

if args.device == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("Da yeu cau --device cuda nhung CUDA khong kha dung")
    device = torch.device("cuda")
elif args.device == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device("cpu")

if device.type == "cuda":
    torch.cuda.manual_seed_all(args.seed)

print(f"[INFO] Device: {device}")
if device.type == "cuda":
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
print(
    f"[INFO] Config: model={args.model} label_type={args.label_type} epochs={NUM_EPOCHS} "
    f"max_folds={MAX_FOLDS if MAX_FOLDS is not None else 'all'} seed={args.seed} "
    f"test_mode={args.test}"
)

# KET QUA -- TU CHOI GHI DE, KIEM TRUOC KHI LOAD DATASET
task = "valence" if args.label_type == "V" else "arousal"
model_suffix = "" if args.model == "eegnet" else f"_{args.model}"
result_name = args.result_name or f"AMIGOS_{task}{model_suffix}_per_subject{'_test' if args.test else ''}.csv"

os.makedirs(args.log_dir, exist_ok=True)
per_subj_path = os.path.join(args.log_dir, result_name)
if os.path.exists(per_subj_path):
    raise FileExistsError(f"Tep ket qua da ton tai, tu choi ghi de: {per_subj_path}")

# DU LIEU
print(f"[INFO] Loading AMIGOS dataset from {args.amigos_root} ...")
transform = eegain.transforms.Construct([
    eegain.transforms.DropChannels(["ECG_Right", "ECG_Left", "GSR"]),
    eegain.transforms.NotchFilter(freq=50),
    eegain.transforms.Segment(duration=4, overlap=0),
])
dataset = AMIGOS(
    root=args.amigos_root,
    transform=transform,
    label_type=args.label_type,
    ground_truth_threshold=GROUND_TRUTH_THR,
    preprocessed=True,
)
print("[INFO] Dataset loaded.")

# LOSO TRAINING + TTA EVALUATION -- GHI KET QUA TANG DAN SAU MOI FOLD
loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
loso_loader = EEGDataloader(dataset, batch_size=BATCH_SIZE).loso()

n_folds_done = 0
with open(per_subj_path, "w", newline="", encoding="utf-8") as out_file:
    writer = None

    for fold_idx, fold in enumerate(loso_loader):
        if MAX_FOLDS is not None and fold_idx >= MAX_FOLDS:
            break

        train_dl, val_dl, test_dl = fold["train"], fold["val"], fold["test"]
        subject_id = fold["test_subject_indexes"][0]
        print(f"\n{'=' * 55}\n[Fold {fold_idx + 1}] Subject: {subject_id}")

        model = model_fn(device, CHANNELS, NUM_CLASSES, model_name=args.model)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        best_val_acc, best_state = 0.0, None

        report_every = max(1, NUM_EPOCHS // 5)
        fold_train_t0 = time.time()
        for epoch in range(1, NUM_EPOCHS + 1):
            train_acc = train_one_epoch(model, train_dl, optimizer, loss_fn, device)
            val_preds, val_labels = evaluate(model, val_dl, device)
            val_bal = compute_metrics(val_preds, val_labels)[2]
            if val_bal > best_val_acc:
                best_val_acc = val_bal
                best_state = copy.deepcopy(model.state_dict())
            if epoch % report_every == 0 or epoch == NUM_EPOCHS:
                elapsed = time.time() - fold_train_t0
                print(
                    f"  Epoch {epoch}/{NUM_EPOCHS} | train={train_acc:.4f} val_bal={val_bal:.4f} "
                    f"| elapsed={elapsed:.1f}s ({elapsed / epoch:.2f}s/epoch)"
                )

        fold_train_time = time.time() - fold_train_t0
        print(f"  [TIMING] Fold {fold_idx + 1} training: {fold_train_time:.1f}s "
              f"({fold_train_time / NUM_EPOCHS:.2f}s/epoch avg)")

        if best_state is None:
            raise RuntimeError(f"Fold {fold_idx + 1}: khong tao duoc validation checkpoint")

        ckpt_suffix = "" if args.seed == 2025 else f"_seed{args.seed}"
        ckpt_dir = args.ckpt_dir or os.path.join(PROJECT_ROOT, "checkpoints", f"AMIGOS_{task}{model_suffix}{ckpt_suffix}")
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(best_state, os.path.join(ckpt_dir, f"subject_{subject_id}_best.pt"))

        fold_result = {"subject_id": subject_id}
        for method in METHODS:
            model.load_state_dict(copy.deepcopy(best_state))
            t0 = time.time()

            if method == "bn_adapt":
                apply_bn_adapt(model)
                adapt_ms = (time.time() - t0) * 1000
                preds, labels = evaluate(model, test_dl, device, keep_bn_train=True)
            elif method == "tent":
                apply_tent(model, test_dl, device, lr=TENT_LR, steps=TENT_STEPS)
                adapt_ms = (time.time() - t0) * 1000
                # [FIX 2026-10-03] TENT goc dung thong ke BN theo batch (train-mode)
                # ca luc adapt lan luc danh gia, khong chuyen sang running stats --
                # keep_bn_train=True de nhat quan voi bn_adapt va voi TENT goc.
                preds, labels = evaluate(model, test_dl, device, keep_bn_train=True)
            else:
                adapt_ms = (time.time() - t0) * 1000
                preds, labels = evaluate(model, test_dl, device)

            acc, f1, bal = compute_metrics(preds, labels)
            fold_result.update({
                f"{method}_acc": round(acc, 4),
                f"{method}_f1": round(f1, 4),
                f"{method}_bal": round(bal, 4),
                f"{method}_adapt_ms": round(adapt_ms, 1),
            })
            print(f"  [{method.upper():8s}] Acc={acc:.4f} F1={f1:.4f} Bal={bal:.4f} ({adapt_ms:.0f}ms)")

        if writer is None:
            writer = csv.DictWriter(out_file, fieldnames=list(fold_result.keys()))
            writer.writeheader()
        writer.writerow(fold_result)
        out_file.flush()
        n_folds_done += 1

        del best_state, model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

if n_folds_done == 0:
    raise RuntimeError("Khong co fold nao hoan tat -- kiem tra du lieu/LOSO loader")

print(f"\n[SUCCESS] {n_folds_done} fold hoan tat. Ket qua: {per_subj_path}")
