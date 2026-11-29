"""pi_bench_seed_e5.py -- E5 bai bao (2026-11-20): do tre lan truyen thuan tren Raspberry Pi 4, cau hinh SEED.

Mot lan chay = mot tien trinh doc lap; goi lai 7 lan tu run_e5_pi4.sh.
Kien truc va apply_bn_adapt/infer/time_both/stats lay tu pi_bench_multi_backbone.py (ban sao nguyen van tu eegain va
tta_methods.py, da dung cho do Pi 4 truoc day); CumBN chep NGUYEN VAN tu scripts/phase1_dump_stream.py (lop CumBN,
replace_bn) de do dung phep tinh da dung trong bai.
Dau vao: batch tong hop torch.randn(32, 1, 62, 512) (SEED: 62 kenh, 4 giay x 128 Hz), 3 lop; checkpoint that SEED
phien 1, seed 2025, nguoi 1 (nap strict, kiem kien truc khop). Do tre khong phu thuoc gia tri du lieu/trong so.
Ba thao tac (ms / batch, wall-clock va CPU):
  no_tta    eval mode, BN dung thong ke nguon
  bn_adapt  BN o che do train (momentum None), chuan hoa bang thong ke cua batch; tinh ca apply_bn_adapt moi lan
  cum_bn    BN thay bang CumBN mot lan truoc vong do (khong tinh vao thoi gian); moi lan lap = mot batch moi cua
            CUNG dong, cong don thong ke (dung nhu khi chay tren dong); trang thai CumBN khoi tao lai sau moi
            STREAM_LEN batch de so dem khong tang mai (khoi tao lai khong tinh vao thoi gian)
Ra JSON: summary (mean/std/median/p25/p75 + overhead so voi no_tta) va op_detail_cpu.
"""
import argparse
import copy
import json
import os
import platform
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pi_bench_multi_backbone import MODELS, apply_bn_adapt, infer, stats, time_both  # noqa: E402


# chep nguyen van tu scripts/phase1_dump_stream.py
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


def replace_bn(model, make):
    n = 0
    for mod in list(model.modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d)):
                setattr(mod, cname, make(child))
                n += 1
    if n == 0:
        raise RuntimeError("Khong tim thay lop BN")
#


def reset_cum(model):
    for m in model.modules():
        if isinstance(m, CumBN):
            m.s1.zero_(); m.s2.zero_(); m.cnt = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--channels", type=int, default=62)
    ap.add_argument("--num_classes", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--sampling_r", type=int, default=128)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--n_warmup", type=int, default=10)
    ap.add_argument("--n_repeats", type=int, default=100)
    ap.add_argument("--stream_len", type=int, default=27, help="so batch moi dong (842 cua so / 32 ~ 27)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise FileExistsError(args.out)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = torch.device("cpu")
    samples = args.sampling_r * args.window
    print(f"[INFO] model={args.model} threads={args.threads} n_repeats={args.n_repeats} torch={torch.__version__}",
          flush=True)
    state = torch.load(args.ckpt, map_location=dev)

    def fresh():
        m = MODELS[args.model](num_classes=args.num_classes, channels=args.channels, dropout_rate=0.5,
                               sampling_r=args.sampling_r, window=args.window).to(dev)
        m.load_state_dict(copy.deepcopy(state))  # strict: kien truc phai khop checkpoint
        m.eval()
        return m

    model = fresh()
    n_params = sum(p.numel() for p in model.parameters())
    n_bn = sum(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules())
    xb = torch.randn(args.batch_size, 1, args.channels, samples)
    with torch.no_grad():
        out = model(xb)
    if tuple(out.shape) != (args.batch_size, args.num_classes):
        raise RuntimeError(f"dau ra {tuple(out.shape)}")
    print(f"[INFO] {n_params} tham so, {n_bn} lop BN, dau ra {tuple(out.shape)}", flush=True)

    for _ in range(args.n_warmup):
        infer(model, xb, dev)

    raw = {"no_tta": [], "bn_adapt_mode_switch": [], "bn_adapt_forward": [], "cum_bn": []}
    t = time.time()
    for _ in range(args.n_repeats):
        raw["no_tta"].append(time_both(lambda: infer(model, xb, dev)))
    print(f"[PHASE DONE] no_tta {time.time() - t:.1f}s", flush=True)

    t = time.time()
    for _ in range(args.n_repeats):
        model.load_state_dict(copy.deepcopy(state))
        raw["bn_adapt_mode_switch"].append(time_both(lambda: apply_bn_adapt(model)))
        raw["bn_adapt_forward"].append(time_both(lambda: infer(model, xb, dev, keep_bn_train=True)))
    print(f"[PHASE DONE] bn_adapt {time.time() - t:.1f}s", flush=True)

    mc = fresh()
    replace_bn(mc, lambda bn: CumBN(bn).to(dev))
    mc.eval()
    for _ in range(args.n_warmup):
        infer(mc, xb, dev)
    reset_cum(mc)
    t = time.time()
    for i in range(args.n_repeats):
        if i % args.stream_len == 0:
            reset_cum(mc)
        xi = torch.randn_like(xb)  # batch moi cua dong (tao ngoai phep do)
        raw["cum_bn"].append(time_both(lambda: infer(mc, xi, dev)))
    print(f"[PHASE DONE] cum_bn {time.time() - t:.1f}s", flush=True)

    vals = {"no_tta": [p[0] for p in raw["no_tta"]],
            "bn_adapt": [a[0] + b[0] for a, b in zip(raw["bn_adapt_mode_switch"], raw["bn_adapt_forward"])],
            "cum_bn": [p[0] for p in raw["cum_bn"]]}
    base = stats(vals["no_tta"])
    summary = {}
    for k, v in vals.items():
        s = stats(v)
        s["overhead_pct_median"] = 100 * (s["median"] - base["median"]) / base["median"]
        s["ms_per_window_median"] = s["median"] / args.batch_size
        summary[k] = s
    for k, s in summary.items():
        print(f"{k:10s} median {s['median']:8.2f} ms/batch  ({s['ms_per_window_median']:.3f} ms/cua so)  "
              f"OH {s['overhead_pct_median']:+.1f}%", flush=True)
    res = {"device": "Raspberry Pi 4 (aarch64)", "machine": platform.machine(), "node": platform.node(),
           "model": args.model, "torch_version": torch.__version__, "threads": args.threads,
           "n_repeats": args.n_repeats, "n_params": n_params, "n_bn": n_bn, "batch_size": args.batch_size,
           "channels": args.channels, "samples": samples, "num_classes": args.num_classes,
           "stream_len": args.stream_len, "ckpt": os.path.basename(args.ckpt),
           "note": "batch tong hop torch.randn; checkpoint that SEED phien 1 seed 2025 nguoi 1",
           "summary": summary,
           "op_detail_wall": {k: stats([p[0] for p in v]) for k, v in raw.items()},
           "op_detail_cpu": {k: stats([p[1] for p in v]) for k, v in raw.items()}}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
