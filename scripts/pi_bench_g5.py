"""pi_bench_g5.py -- nhom 3 G5 (2026-11-26): do tre DAU RA va bo nho tren Pi 4.

Chay TREN Pi trong goi ~/tta_emotion_e5 (dung lai code/pi_bench_multi_backbone.py, code/pi_bench_seed_e5.py va
common/temporal_filters.py da chep len o E5). Mot lan chay = mot tien trinh doc lap (run_g5_pi4.sh goi 7 lan).
Dong tong hop: cua so torch.randn(1, 1, 62, 512) (SEED, 62 kenh, 4 s x 128 Hz), checkpoint that SEED phien 1 seed 2025
nguoi 1 (nhu E5). Thao tac moi cua so = CumBN (cong don thong ke) + softmax + MOT buoc KaPA truc tuyen (lop KapaOnline,
kiem trung khop f_kapa_momb tren 400 cua so, sai lech <= 1e-12, truoc khi do).
  B = 1 : moi cua so mot lan lan truyen; do tre tinh toan = thoi gian tu luc co cua so den luc co dau ra loc.
  B = 32: moi batch 32 cua so mot lan lan truyen + 32 buoc KaPA; do tre tinh toan cua batch. Thoi gian cho du batch
          (cua so thu i trong batch cho (31 - i) x 4 s) tinh giai tich, khong do.
Bo nho: RSS dinh cua tien trinh (ru_maxrss) sau khi nap torch + mo hinh (truoc vong do) va sau vong do; kich thuoc
trang thai CumBN (buffer) va KaPA (so phan tu).
Ra JSON (tu choi ghi de).
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
sys.path.insert(0, os.path.join(H, "..", "common"))
from pi_bench_multi_backbone import MODELS  # noqa: E402
from pi_bench_seed_e5 import CumBN, replace_bn, reset_cum  # noqa: E402
from temporal_filters import _hmm_step, f_kapa_momb  # noqa: E402

HP = dict(beta=0.99, eta=0.002, nu=50.0, smax=0.998, soft=True, lam0=0.98, delta=0.01, z=2.0, cbias=True, n0=32.0)


class KapaOnline:
    """Mot buoc KaPA (kapa_momd_n32) cho mot cua so; cung phep tinh voi f_kapa_momb (soft, cbias, n0)."""
    def __init__(self, K, beta, eta, nu, smax, soft, lam0, delta, z, cbias, n0):
        assert soft and cbias
        self.K, self.beta, self.eta, self.nu, self.delta, self.z, self.n0 = K, beta, eta, nu, delta, z, n0
        self.lam_max = (K * smax - 1) / (K - 1); self.l0 = min(lam0, self.lam_max)
        self.a1 = self.a2 = self.b1 = 0.0; self.m1 = self.m2 = 0
        self.S = np.zeros(K); self.N = 0.0; self.dk = 1.0
        self.v1 = self.v2 = None; self.p = None; self.r = (1 - beta) / (1 + beta)

    def step(self, q):
        K, beta, eta = self.K, self.beta, self.eta
        v = q
        if self.v1 is not None:
            x = float(self.v1 @ v)
            self.a1 = beta * self.a1 + (1 - beta) * x; self.b1 = beta * self.b1 + (1 - beta) * x * x; self.m1 += 1
        if self.v2 is not None:
            self.a2 = beta * self.a2 + (1 - beta) * float(self.v2 @ v); self.m2 += 1
        self.S = (1 - eta) * self.S + v; self.N = (1 - eta) * self.N + 1.0; self.dk *= (1 - eta)
        fc = (self.S + self.n0 * self.dk / K) / (self.N + self.n0 * self.dk)
        c = float(fc @ fc)
        lam = self.l0
        if self.m2 > 0:
            bc = 1 - beta ** self.m1
            A1 = self.a1 / bc; A2 = self.a2 / (1 - beta ** self.m2)
            den = A1 - c
            d2 = self.delta ** 2 + self.z ** 2 * max(self.b1 / bc - A1 * A1, 0.0) * max(self.r, 1.0 / self.m1)
            lh = float(np.clip((A2 - c) * den / (den * den + d2), 0.0, self.lam_max))
            lam = (self.m2 * lh + self.nu * self.l0) / (self.m2 + self.nu)
        s = (1 + (K - 1) * lam) / K
        self.p, _ = _hmm_step(self.p, q, s, K)
        self.v2, self.v1 = self.v1, v
        return self.p


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KB


def st(v):
    a = np.asarray(v, dtype=float)
    return dict(mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.0, median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max=float(a.max()), n=int(len(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n_win", type=int, default=256, help="so cua so do cho B = 1")
    ap.add_argument("--n_batch", type=int, default=16, help="so batch do cho B = 32")
    ap.add_argument("--n_warmup", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise FileExistsError(a.out)
    torch.manual_seed(2025); np.random.seed(2025)
    torch.set_num_threads(a.threads)
    C, T, K = 62, 512, 3
    # kiem KapaOnline == f_kapa_momb
    Qt = np.random.dirichlet(np.ones(K), size=400)
    ref = f_kapa_momb(Qt, **HP)
    ko = KapaOnline(K, **HP)
    dif = float(np.abs(np.stack([ko.step(q) for q in Qt]) - ref).max())
    if dif > 1e-12:
        raise RuntimeError(f"KapaOnline lech f_kapa_momb {dif}")
    rss0 = rss_mb()
    state = torch.load(a.ckpt, map_location="cpu")
    m = MODELS[a.model](num_classes=K, channels=C, dropout_rate=0.5, sampling_r=128, window=4)
    m.load_state_dict(state); m.eval()
    replace_bn(m, lambda bn: CumBN(bn)); m.eval()
    cum_bytes = sum(b.numel() * b.element_size() for mod in m.modules() if isinstance(mod, CumBN) for b in mod.buffers())
    rss_model = rss_mb()
    res = {}
    for B, nrep in ((1, a.n_win), (32, a.n_batch)):
        X = torch.randn(nrep + a.n_warmup, B, 1, C, T)
        reset_cum(m); ko = KapaOnline(K, **HP)
        lat = []
        with torch.no_grad():
            for i in range(nrep + a.n_warmup):
                x = X[i]
                t0 = time.perf_counter()
                P = F.softmax(m(x), dim=1).numpy().astype(np.float64)
                t1 = time.perf_counter()
                for q in P:
                    ko.step(q)
                t2 = time.perf_counter()
                if i >= a.n_warmup:
                    lat.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3))
        L = np.array(lat)
        res[f"B{B}"] = dict(forward_ms=st(L[:, 0]), kapa_ms=st(L[:, 1]), total_ms=st(L[:, 2]),
                            kapa_ms_per_window=float(np.median(L[:, 1]) / B),
                            wait_s_mean=(B - 1) / 2 * 4.0, wait_s_max=(B - 1) * 4.0)
        print(f"B={B:2d} forward {np.median(L[:, 0]):.2f} ms  kapa {np.median(L[:, 1]):.3f} ms  "
              f"tong {np.median(L[:, 2]):.2f} ms (trung vi/lan)", flush=True)
    out = dict(device="Raspberry Pi 4 (aarch64)", machine=platform.machine(), node=platform.node(), model=a.model,
               torch_version=torch.__version__, threads=a.threads, n_win=a.n_win, n_batch=a.n_batch,
               kapa_check_maxdiff=dif, kapa_hp=HP, rss_mb_after_import=rss0, rss_mb_after_model=rss_model,
               rss_mb_peak=rss_mb(), cumbn_state_bytes=int(cum_bytes), kapa_state_floats=int(3 * K + 9),
               ckpt=os.path.basename(a.ckpt), load1=os.getloadavg()[0], results=res)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {a.out}")


if __name__ == "__main__":
    main()
