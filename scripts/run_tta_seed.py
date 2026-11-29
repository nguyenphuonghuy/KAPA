"""
run_tta_seed.py -- E4 (ke hoach TMLR): TTA tren SEED (3 lop), LOSO 15 nguoi, mot phien.

Mot lan chay = 1 backbone x 1 seed: huan luyen moi fold (giong run_tta_dreamer.py: Adam 1e-3,
label smoothing 0.01, batch 32, 100 epoch, chon checkpoint theo val BalAcc, validation tach theo
nguoi), roi danh gia 5 phuong phap tren CUNG checkpoint: No-TTA, BN-Adapt, TENT (lr 1e-3, 1 buoc),
T3A (filter_K=-1), LAME (knn 5, lambda 1).

Output (tu choi ghi de):
    <out_dir>/results/SEED_s{session}_{model}_seed{seed}[_test].csv  dang dai, 1 dong / nguoi x phuong phap:
        subject_id, method, n_windows, true_c0..2, pred_c0..2, acc, bal, f1, auc_ovr, adapt_ms
    <out_dir>/checkpoints/SEED_s{session}_{model}_seed{seed}[_test]/subject_{id}_best.pt
auc_ovr = trung binh 3 lop cua AUC(y==c, score_c); score = xac suat softmax (No-TTA/BN-Adapt/
TENT), xac suat sau Laplacian (LAME), do tuong dong prototype (T3A). AUC chi dung thu hang nen
khong can score tong bang 1.

Chay qua PBS: jobs/run_tta_seed.pbs (khong chay tren login node -- import torch).
"""
import argparse
import copy
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "common"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "external", "eegain"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
from tta_methods import (  # noqa: E402
    T3AState, _lame_affinity_rbf, _lame_laplacian_optimization, _t3a_featurize,
    apply_bn_adapt, apply_tent, compute_metrics, evaluate, model_fn, train_one_epoch,
)
from seed_dataset import DEFAULT_ROOT, N_CHANNELS, N_CLASSES, SFREQ, WINDOW_S, SEEDRaw  # noqa: E402
from eegain.data import EEGDataloader  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset", choices=["SEED", "SEED_IV"], default="SEED")
p.add_argument("--seed_root", default="", help="mac dinh theo --dataset (DEFAULT_ROOT)")
p.add_argument("--session", type=int, default=1)
p.add_argument("--model", choices=["eegnet", "deepconvnet", "shallowconvnet"], default="eegnet")
p.add_argument("--seed", type=int, default=2025)
p.add_argument("--num_epochs", type=int, default=100)
p.add_argument("--max_folds", type=int, default=None)
p.add_argument("--out_dir", required=True)
p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
p.add_argument("--test", action="store_true", help="2 fold, 3 epoch")
args = p.parse_args()

NUM_CLASSES, BATCH_SIZE, LR, LABEL_SMOOTHING = N_CLASSES[args.dataset], 32, 1e-3, 0.01
SEED_ROOT = args.seed_root or DEFAULT_ROOT[args.dataset]
TENT_LR, TENT_STEPS = 1e-3, 1
NUM_EPOCHS = 3 if args.test else args.num_epochs
MAX_FOLDS = args.max_folds if args.max_folds else (2 if args.test else None)

n_threads = int(os.environ.get("NCPUS", "4"))
torch.set_num_threads(n_threads)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("--device cuda nhung CUDA khong kha dung")
device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
if device.type == "cuda":
    torch.cuda.manual_seed_all(args.seed)
print(f"[INFO] device={device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''} threads={n_threads}")
print(f"[INFO] model={args.model} seed={args.seed} session={args.session} epochs={NUM_EPOCHS} "
      f"max_folds={MAX_FOLDS or 'all'} test={args.test}")

tag = f"{args.dataset}_s{args.session}_{args.model}_seed{args.seed}{'_test' if args.test else ''}"
res_dir = os.path.join(args.out_dir, "results")
ckpt_dir = os.path.join(args.out_dir, "checkpoints", tag)
os.makedirs(res_dir, exist_ok=True)
out_csv = os.path.join(res_dir, f"{tag}.csv")
if os.path.exists(out_csv):
    raise FileExistsError(f"Tu choi ghi de: {out_csv}")
if os.path.isdir(ckpt_dir) and os.listdir(ckpt_dir):
    raise FileExistsError(f"Thu muc checkpoint da co file, tu choi ghi de: {ckpt_dir}")
os.makedirs(ckpt_dir, exist_ok=True)

t0 = time.time()
dataset = SEEDRaw(SEED_ROOT, session=args.session, dataset=args.dataset)
print(f"[INFO] {args.dataset}: K={NUM_CLASSES}, {len(dataset.files)} nguoi, phien {args.session}: "
      f"{[os.path.basename(f) for f in dataset.files.values()]}")


def softmax_scores(model, dl):
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(F.softmax(model(x.to(device)), dim=1).cpu())
    return torch.cat(out).numpy()


def run_method(method, model, test_dl):
    if method == "no_tta":
        model.eval()
        return softmax_scores(model, test_dl)
    if method == "bn_adapt":
        apply_bn_adapt(model)
        return softmax_scores(model, test_dl)
    if method == "tent":
        apply_tent(model, test_dl, device, lr=TENT_LR, steps=TENT_STEPS)
        return softmax_scores(model, test_dl)  # BN van train-mode, giong evaluate(keep_bn_train=True)
    model.eval()
    out = []
    with torch.no_grad():
        if method == "t3a":
            state = T3AState(model, num_classes=NUM_CLASSES, filter_K=-1)
            for x, _ in test_dl:
                state.adapt_batch(_t3a_featurize(model, x.to(device)))
            for x, _ in test_dl:
                out.append(state.classify(_t3a_featurize(model, x.to(device))).cpu())
        elif method == "lame":
            for x, _ in test_dl:
                z = _t3a_featurize(model, x.to(device))
                probas = F.softmax(model.classifierBlock(z), dim=1)
                kernel = _lame_affinity_rbf(F.normalize(z, dim=1), knn=5)
                out.append(_lame_laplacian_optimization(-torch.log(probas.clamp_min(1e-10)), kernel,
                                                        bound_lambda=1.0, max_steps=100).cpu())
    return torch.cat(out).numpy()


def auc_ovr(y, s):
    vals = [roc_auc_score((y == c).astype(int), s[:, c]) for c in range(NUM_CLASSES) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(vals)) if vals else float("nan")


METHODS = ["no_tta", "bn_adapt", "tent", "t3a", "lame"]
fields = (["subject_id", "method", "n_windows"] + [f"true_c{c}" for c in range(NUM_CLASSES)]
          + [f"pred_c{c}" for c in range(NUM_CLASSES)] + ["acc", "bal", "f1", "auc_ovr", "adapt_ms"])
loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
loso = EEGDataloader(dataset, batch_size=BATCH_SIZE).loso()
n_done = 0
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for fold_idx, fold in enumerate(loso):
        if MAX_FOLDS is not None and fold_idx >= MAX_FOLDS:
            break
        tf = time.time()
        train_dl, val_dl, test_dl = fold["train"], fold["val"], fold["test"]
        sid = fold["test_subject_indexes"][0]
        print(f"\n[Fold {fold_idx + 1}] subject={sid} n_train={len(train_dl.dataset)} "
              f"n_val={len(val_dl.dataset)} n_test={len(test_dl.dataset)} (chuan bi {time.time() - tf:.0f}s)")
        model = model_fn(device, N_CHANNELS, NUM_CLASSES, sampling_r=SFREQ, window=WINDOW_S, model_name=args.model)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        best_bal, best_state = -1.0, None
        tt = time.time()
        for ep in range(1, NUM_EPOCHS + 1):
            tr_acc = train_one_epoch(model, train_dl, opt, loss_fn, device)
            vp, vl = evaluate(model, val_dl, device)
            vbal = compute_metrics(vp, vl)[2]
            if vbal > best_bal:
                best_bal, best_state = vbal, copy.deepcopy(model.state_dict())
            if ep % max(1, NUM_EPOCHS // 5) == 0 or ep == NUM_EPOCHS:
                print(f"  Epoch {ep}/{NUM_EPOCHS} train={tr_acc:.4f} val_bal={vbal:.4f} "
                      f"({(time.time() - tt) / ep:.1f}s/epoch)")
        print(f"  [TIMING] train {time.time() - tt:.0f}s, best val_bal={best_bal:.4f}")
        torch.save(best_state, os.path.join(ckpt_dir, f"subject_{sid}_best.pt"))
        labels = torch.cat([yy for _, yy in test_dl]).numpy()
        for method in METHODS:
            model.load_state_dict(copy.deepcopy(best_state))
            ta = time.time()
            s = run_method(method, model, test_dl)
            ms = (time.time() - ta) * 1000
            pred = s.argmax(1)
            row = dict(subject_id=sid, method=method, n_windows=len(labels),
                       acc=round(accuracy_score(labels, pred), 4),
                       bal=round(balanced_accuracy_score(labels, pred), 4),
                       f1=round(f1_score(labels, pred, average="macro", zero_division=0), 4),
                       auc_ovr=round(auc_ovr(labels, s), 4), adapt_ms=round(ms, 1))
            for c in range(NUM_CLASSES):
                row[f"true_c{c}"] = round(float((labels == c).mean()), 4)
                row[f"pred_c{c}"] = round(float((pred == c).mean()), 4)
            w.writerow(row)
            print(f"  [{method:8s}] Acc={row['acc']:.4f} Bal={row['bal']:.4f} F1={row['f1']:.4f} "
                  f"AUC={row['auc_ovr']:.4f} pred={[row[f'pred_c{c}'] for c in range(NUM_CLASSES)]} ({ms:.0f}ms)")
        f.flush()
        n_done += 1
        print(f"  [TIMING] fold {fold_idx + 1}: {time.time() - tf:.0f}s")
        del model, opt, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

if n_done == 0:
    raise RuntimeError("Khong fold nao hoan tat")
print(f"\n[SUCCESS] {n_done} fold -> {out_csv} ({time.time() - t0:.0f}s)")
