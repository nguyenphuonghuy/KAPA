"""
pi_bench_multi_backbone.py -- Gop eegnet_pi_bench.py + eegnet_pi_bench_t3a_lame.py
va tham so hoa theo --model {eegnet,deepconvnet,shallowconvnet} de do ca 3
kien truc tren cung mot protocol, cho Bang 5 (mo rong da kien truc).

Ban tu chua (chi can `torch`, khong can eegain/mne/sklearn). Ba kien truc duoc
COPY NGUYEN VAN tu external/eegain/eegain/models/{eegnet,deepconvnet,
shallowconvnet}.py (khong sua doi logic kien truc, chi doi ten bien noi bo
cho gon). Logic T3A/LAME copy nguyen van tu scripts/common/tta_methods.py
(qua eegnet_pi_bench_t3a_lame.py) -- dung chung model.blocks/classifierBlock
nen khong can sua gi them cho kien truc khac.

Checkpoint dung la checkpoint THAT da huan luyen tren HPC, DEAP-Arousal,
subject_01, seed=2025, dung thu muc checkpoints/DEAP_arousal[_<model>]/.

Batch dau vao la TONG HOP (torch.randn, shape 32 cua so x 32 kenh x 512 mau
nhu DEAP that) -- latency khong phu thuoc gia tri du lieu/trong so.

Chay (1 lan chay doc lap; goi lai nhieu lan tu ben ngoai voi --out khac nhau,
quy tac do: 7 lan doc lap, cooldown 15s):
    python3 pi_bench_multi_backbone.py --model eegnet --ckpt ckpt/eegnet_subject01.pt --out run1.json
    python3 pi_bench_multi_backbone.py --model deepconvnet --ckpt ckpt/deepconvnet_subject01.pt --out run1.json
    python3 pi_bench_multi_backbone.py --model shallowconvnet --ckpt ckpt/shallowconvnet_subject01.pt --out run1.json
"""

import argparse
import copy
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm=1, **kwargs):
        self.max_norm = max_norm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super(Conv2dWithConstraint, self).forward(x)


# EEGNet: copy nguyen van tu external/eegain/eegain/models/eegnet.py
class EEGNet(nn.Module):
    def initial_block(self, dropout_rate):
        block1 = nn.Sequential(
            nn.Conv2d(1, self.F1, (1, self.kernelLength1), stride=1,
                      padding=(0, self.kernelLength1 // 2), bias=False),
            nn.BatchNorm2d(self.F1, momentum=0.01, affine=True, eps=1e-3),
            Conv2dWithConstraint(self.F1, self.F1 * self.D, (self.channels, 1),
                                  max_norm=1, stride=1, padding=(0, 0), groups=self.F1, bias=False),
            nn.BatchNorm2d(self.F1 * self.D, momentum=0.01, affine=True, eps=1e-3),
            nn.ELU(),
            nn.AvgPool2d((1, self.pool_size1), stride=self.pool_size1),
            nn.Dropout(p=dropout_rate),
        )
        block2 = nn.Sequential(
            nn.Conv2d(self.F1 * self.D, self.F1 * self.D, (1, self.kernelLength2), stride=1,
                      padding=(0, self.kernelLength2 // 2), bias=False, groups=self.F1 * self.D),
            nn.Conv2d(self.F1 * self.D, self.F2, 1, padding=(0, 0), groups=1, bias=False, stride=1),
            nn.BatchNorm2d(self.F2, momentum=0.01, affine=True, eps=1e-3),
            nn.ELU(),
            nn.AvgPool2d((1, self.pool_size2), stride=self.pool_size2),
            nn.Dropout(p=dropout_rate),
        )
        return nn.Sequential(block1, block2)

    def __init__(self, num_classes, channels, dropout_rate, kernel_length1=64, kernel_length2=16,
                 f1=8, d=2, f2=16, **kwargs):
        super(EEGNet, self).__init__()
        n_time = kwargs["sampling_r"] * kwargs["window"]
        self.F1, self.F2, self.D = f1, f2, d
        self.n_classes = num_classes
        self.channels = channels
        sampling_rate = kwargs.get("sampling_r", 128)
        scaling_factor = sampling_rate / 128
        self.kernelLength1 = int(kernel_length1 * scaling_factor)
        self.kernelLength2 = int(kernel_length2 * scaling_factor)
        self.pool_size1 = int(4 * scaling_factor)
        self.pool_size2 = int(8 * scaling_factor)
        self.blocks = self.initial_block(dropout_rate)
        with torch.no_grad():
            feat = self.blocks(torch.zeros(1, 1, channels, n_time))
        input_size = feat.view(1, -1).size(1)
        self.classifierBlock = nn.Sequential(nn.Linear(input_size, self.n_classes, bias=False))

    def forward(self, x):
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
        return self.classifierBlock(x)


# DeepConvNet: copy nguyen van tu external/eegain/eegain/models/deepconvnet.py
class DeepConvNet(nn.Module):
    @staticmethod
    def conv_block(in_f, out_f, dropout_rate, kernel_size):
        return nn.Sequential(
            nn.Dropout(p=dropout_rate),
            Conv2dWithConstraint(in_f, out_f, kernel_size, bias=False, max_norm=2),
            nn.BatchNorm2d(out_f), nn.ELU(), nn.MaxPool2d((1, 3), stride=(1, 3)),
        )

    @staticmethod
    def first_block(out_f, kernel_size, n_chan):
        return nn.Sequential(
            Conv2dWithConstraint(1, out_f, kernel_size, padding=0, max_norm=2),
            Conv2dWithConstraint(25, 25, (n_chan, 1), padding=0, bias=False, max_norm=2),
            nn.BatchNorm2d(out_f), nn.ELU(), nn.MaxPool2d((1, 3), stride=(1, 3)),
        )

    def __init__(self, channels, num_classes, dropout_rate, **kwargs):
        super(DeepConvNet, self).__init__()
        n_time = kwargs["sampling_r"] * kwargs["window"]
        scaling_factor = kwargs.get("sampling_r", 128) / 128
        kernel_size = (1, int(5 * scaling_factor))
        n_filt_later_layer = [25, 50, 100, 200]
        first_layer = DeepConvNet.first_block(25, kernel_size, channels)
        middle_layers = nn.Sequential(*[
            DeepConvNet.conv_block(inF, outF, dropout_rate, kernel_size)
            for inF, outF in zip(n_filt_later_layer, n_filt_later_layer[1:])
        ])
        self.blocks = nn.Sequential(first_layer, middle_layers)
        self.n_classes = num_classes
        with torch.no_grad():
            feat = self.blocks(torch.zeros(1, 1, channels, n_time))
        input_size = feat.view(1, -1).size(1)
        self.classifierBlock = nn.Sequential(nn.Linear(input_size, self.n_classes, bias=False))

    def forward(self, x):
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
        return self.classifierBlock(x)


# ShallowConvNet: copy nguyen van tu external/eegain/eegain/models/shallowconvnet.py
class _Square(nn.Module):
    def forward(self, x):
        return x.pow(2)


class _Log(nn.Module):
    def forward(self, x):
        return torch.log(x)


class ShallowConvNet(nn.Module):
    @staticmethod
    def first_block(out_f, kernel_size, n_chan):
        return nn.Sequential(
            Conv2dWithConstraint(1, out_f, kernel_size, padding=0, max_norm=2),
            Conv2dWithConstraint(40, 40, (n_chan, 1), padding=0, bias=False, max_norm=2),
            nn.BatchNorm2d(out_f),
        )

    def __init__(self, channels, num_classes, dropout_rate, **kwargs):
        super(ShallowConvNet, self).__init__()
        n_time = kwargs["sampling_r"] * kwargs["window"]
        scaling_factor = kwargs.get("sampling_r", 128) / 128
        kernel_size = (1, int(25 * scaling_factor))
        pool_size = int(75 * scaling_factor)
        pool_stride = int(15 * scaling_factor)
        first_layer = ShallowConvNet.first_block(40, kernel_size, channels)
        self.blocks = nn.Sequential(
            first_layer, _Square(),
            nn.AvgPool2d((1, pool_size), stride=(1, pool_stride)),
            _Log(), nn.Dropout(p=dropout_rate),
        )
        self.n_classes = num_classes
        with torch.no_grad():
            feat = self.blocks(torch.randn(1, 1, channels, n_time))
        input_size = feat.view(1, -1).size(1)
        self.classifierBlock = nn.Sequential(nn.Linear(input_size, self.n_classes, bias=False))

    def forward(self, x):
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
        return self.classifierBlock(x)


MODELS = {"eegnet": EEGNet, "deepconvnet": DeepConvNet, "shallowconvnet": ShallowConvNet}


# TTA methods: copy nguyen van tu scripts/common/tta_methods.py
def apply_bn_adapt(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()
            m.momentum = None
    return model


def entropy_loss(logits):
    p = F.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-8)).sum(dim=1).mean()


def apply_tent(model, x, device, lr=1e-3, steps=1):
    model.eval()
    params = []
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()
            m.momentum = 0.1
            m.requires_grad_(True)
            params += list(m.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        loss = entropy_loss(model(x))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def _softmax_entropy(logits):
    p = F.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-8)).sum(dim=1)


class T3AState:
    def __init__(self, model, num_classes, filter_K=-1):
        linear = model.classifierBlock[0]
        with torch.no_grad():
            warmup_supports = linear.weight.data.clone()
            warmup_logits = warmup_supports @ warmup_supports.T
        self.supports = warmup_supports
        self.labels = F.one_hot(warmup_logits.argmax(1), num_classes).float()
        self.ent = _softmax_entropy(warmup_logits)
        self.num_classes = num_classes
        self.filter_K = filter_K
        self._classifier_weight = linear.weight

    def adapt_batch(self, z):
        logits = z @ self._classifier_weight.T
        yhat = F.one_hot(logits.argmax(1), self.num_classes).float()
        ent = _softmax_entropy(logits)
        self.supports = torch.cat([self.supports, z])
        self.labels = torch.cat([self.labels, yhat])
        self.ent = torch.cat([self.ent, ent])

    def _select_supports(self):
        y_hat = self.labels.argmax(dim=1)
        idx_all = torch.arange(len(self.ent), device=self.ent.device)
        keep = []
        for c in range(self.num_classes):
            mask = y_hat == c
            if self.filter_K == -1:
                keep.append(idx_all[mask])
                continue
            order = torch.argsort(self.ent[mask])
            keep.append(idx_all[mask][order][: self.filter_K])
        keep = torch.cat(keep)
        return self.supports[keep], self.labels[keep]

    def classify(self, z):
        supports, labels = self._select_supports()
        supports = F.normalize(supports, dim=1)
        weights = supports.T @ labels
        weights = F.normalize(weights, dim=0)
        return z @ weights


def _featurize(model, x):
    z = model.blocks(x)
    return z.view(z.size(0), -1)


def apply_t3a(model, xb, device, filter_K=-1):
    model.eval()
    state = T3AState(model, num_classes=model.n_classes, filter_K=filter_K)
    with torch.no_grad():
        z = _featurize(model, xb)
        state.adapt_batch(z)
        scores = state.classify(z)
    return scores


def _lame_affinity_rbf(z_norm, knn):
    n = z_norm.size(0)
    dist = torch.cdist(z_norm, z_norm, p=2)
    n_neighbors = min(knn, n)
    kth_dist = dist.topk(n_neighbors, dim=-1, largest=False).values[:, -1]
    sigma = kth_dist.mean().clamp_min(1e-8)
    return torch.exp(-(dist ** 2) / (2 * sigma ** 2))


def _lame_laplacian_optimization(unary, kernel, bound_lambda=1.0, max_steps=100, tol=1e-8):
    Y = (-unary).softmax(dim=-1)
    old_e = float("inf")
    for i in range(max_steps):
        pairwise = bound_lambda * (kernel @ Y)
        Y = (-unary + pairwise).softmax(dim=-1)
        e = (unary * Y - bound_lambda * pairwise * Y + Y * torch.log(Y.clamp_min(1e-20))).sum().item()
        if i > 1 and abs(e - old_e) <= tol * abs(old_e):
            break
        old_e = e
    return Y


def apply_lame(model, xb, device, knn=5, bound_lambda=1.0, max_steps=100):
    model.eval()
    with torch.no_grad():
        z = _featurize(model, xb)
        probas = model.classifierBlock(z)
        z_norm = F.normalize(z, dim=1)
        kernel = _lame_affinity_rbf(z_norm, knn=knn)
        unary = -torch.log(probas.clamp_min(1e-10))
        Y = _lame_laplacian_optimization(unary, kernel, bound_lambda=bound_lambda, max_steps=max_steps)
    return Y


def infer(model, x, device, keep_bn_train=False):
    if not keep_bn_train:
        model.eval()
    with torch.no_grad():
        model(x.to(device))


def time_both(fn):
    t0_wall, t0_cpu = time.perf_counter(), time.process_time()
    fn()
    return (time.perf_counter() - t0_wall) * 1000, (time.process_time() - t0_cpu) * 1000


def stats(vals):
    import statistics as st
    a = sorted(vals)
    n = len(a)
    mean = sum(a) / n
    std = st.pstdev(a) if n > 1 else 0.0
    median = st.median(a)
    p25 = a[int(0.25 * (n - 1))]
    p75 = a[int(0.75 * (n - 1))]
    return {"mean": mean, "std": std, "median": median, "p25": p25, "p75": p75}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--num_classes", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--sampling_r", type=int, default=128)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--n_warmup", type=int, default=10)
    ap.add_argument("--n_repeats", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tent_lr", type=float, default=1e-3)
    ap.add_argument("--tent_steps", type=int, default=1)
    ap.add_argument("--t3a_filter_k", type=int, default=-1)
    ap.add_argument("--lame_knn", type=int, default=5)
    ap.add_argument("--out", default="pi4_result.json")
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    print(f"[INFO] model={args.model} threads={args.threads} n_repeats={args.n_repeats} torch={torch.__version__}")

    ModelCls = MODELS[args.model]
    model = ModelCls(num_classes=args.num_classes, channels=args.channels, dropout_rate=0.5,
                      sampling_r=args.sampling_r, window=args.window).to(device)
    samples = args.sampling_r * args.window
    xb = torch.randn(args.batch_size, 1, args.channels, samples)
    with torch.no_grad():
        model(xb.to(device))
    n_params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"[INFO] {n_params} tham so ({param_bytes/1024:.2f} KB)")

    best_state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(best_state)
    print(f"[INFO] Da nap checkpoint: {args.ckpt}")

    raw = {"no_tta_infer": [], "bn_adapt_mode_switch": [], "bn_adapt_forward_infer": [],
           "tent_adapt": [], "tent_infer": [], "t3a": [], "lame": []}

    t_warmup = time.time()
    for _ in range(args.n_warmup):
        model.load_state_dict(copy.deepcopy(best_state))
        infer(model, xb, device)
    print(f"[PHASE DONE] warmup: {time.time()-t_warmup:.1f}s", flush=True)

    model.load_state_dict(copy.deepcopy(best_state))
    t_phase = time.time()
    for i in range(args.n_repeats):
        raw["no_tta_infer"].append(time_both(lambda: infer(model, xb, device)))
    print(f"[PHASE DONE] no_tta_infer: {time.time()-t_phase:.1f}s", flush=True)

    t_phase = time.time()
    for i in range(args.n_repeats):
        model.load_state_dict(copy.deepcopy(best_state))
        raw["bn_adapt_mode_switch"].append(time_both(lambda: apply_bn_adapt(model)))
        raw["bn_adapt_forward_infer"].append(time_both(lambda: infer(model, xb, device, keep_bn_train=True)))
    print(f"[PHASE DONE] bn_adapt: {time.time()-t_phase:.1f}s", flush=True)

    t_phase = time.time()
    for i in range(args.n_repeats):
        model.load_state_dict(copy.deepcopy(best_state))
        raw["tent_adapt"].append(time_both(lambda: apply_tent(model, xb, device, lr=args.tent_lr, steps=args.tent_steps)))
        raw["tent_infer"].append(time_both(lambda: infer(model, xb, device)))
    print(f"[PHASE DONE] tent: {time.time()-t_phase:.1f}s", flush=True)

    t_phase = time.time()
    for i in range(args.n_repeats):
        model.load_state_dict(copy.deepcopy(best_state))
        raw["t3a"].append(time_both(lambda: apply_t3a(model, xb, device, filter_K=args.t3a_filter_k)))
    print(f"[PHASE DONE] t3a: {time.time()-t_phase:.1f}s", flush=True)

    t_phase = time.time()
    for i in range(args.n_repeats):
        model.load_state_dict(copy.deepcopy(best_state))
        raw["lame"].append(time_both(lambda: apply_lame(model, xb, device, knn=args.lame_knn)))
    print(f"[PHASE DONE] lame: {time.time()-t_phase:.1f}s", flush=True)

    op_stats_wall = {op: stats([p[0] for p in pairs]) for op, pairs in raw.items()}
    op_stats_cpu = {op: stats([p[1] for p in pairs]) for op, pairs in raw.items()}

    no_tta_vals = [p[0] for p in raw["no_tta_infer"]]
    bn_adapt_vals = [raw["bn_adapt_mode_switch"][i][0] + raw["bn_adapt_forward_infer"][i][0] for i in range(args.n_repeats)]
    tent_vals = [raw["tent_adapt"][i][0] + raw["tent_infer"][i][0] for i in range(args.n_repeats)]
    t3a_vals = [p[0] for p in raw["t3a"]]
    lame_vals = [p[0] for p in raw["lame"]]

    no_tta_s = stats(no_tta_vals)
    summary = {}
    for method, vals in [("no_tta", no_tta_vals), ("bn_adapt", bn_adapt_vals),
                          ("tent", tent_vals), ("t3a", t3a_vals), ("lame", lame_vals)]:
        s = stats(vals)
        oh_mean = 100 * (s["mean"] - no_tta_s["mean"]) / no_tta_s["mean"] if method != "no_tta" else 0.0
        oh_med = 100 * (s["median"] - no_tta_s["median"]) / no_tta_s["median"] if method != "no_tta" else 0.0
        summary[method] = {**s, "overhead_pct_mean": oh_mean, "overhead_pct_median": oh_med}

    print(f"\n{'='*90}\nKET QUA model={args.model} (wall-clock, ms), n={args.n_repeats}, threads={args.threads}\n{'='*90}")
    print(f"{'Method':<12}{'mean+/-SD':>18}{'median':>10}{'IQR':>18}{'OH mean/med':>16}")
    for method, s in summary.items():
        print(f"{method.upper():<12}{s['mean']:>8.2f}+/-{s['std']:<7.2f}{s['median']:>10.2f}"
              f"{s['p25']:>8.2f}-{s['p75']:<8.2f}{s['overhead_pct_mean']:>+7.1f}%/{s['overhead_pct_median']:>+6.1f}%")

    out = {
        "device": "Raspberry Pi 4 (aarch64)", "model": args.model, "torch_version": torch.__version__,
        "threads": args.threads, "n_repeats": args.n_repeats, "n_params": n_params,
        "param_kb": round(param_bytes / 1024, 2), "batch_size": args.batch_size,
        "channels": args.channels, "samples": samples,
        "note": "batch dau vao tong hop (torch.randn), checkpoint that (DEAP-Arousal, seed=2025)",
        "summary": summary, "op_detail_wall": op_stats_wall, "op_detail_cpu": op_stats_cpu,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {args.out}")


if __name__ == "__main__":
    main()
