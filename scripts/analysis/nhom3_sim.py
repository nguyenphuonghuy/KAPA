"""nhom3_sim.py -- nhom 3 G4 (2026-11-26): mo phong voi lambda, rho biet truoc.
Chi numpy (khong torch). Chay qua qsub (jobs/nhom3_cpu.pbs), so tien trinh = NCPUS.

Nhan: xich Markov doi xung K lop, xac suat o lai s = (1 + (K-1) lambda)/K, khoi dau theo phan bo deu (dung).
Du doan: logit z_t = alpha e_{y_t} + eps_t, eps_t = phi eps_{t-1} + sqrt(1 - phi^2) xi_t, xi ~ N(0, I); v_t = softmax(z_t).
  Phan bo bien cua v_t cho truoc y_t khong phu thuoc phi, nen rho (do tach lop, pt. eq_moment) chi phu thuoc (K, alpha);
  phi > 0 vi pham gia dinh doc lap co dieu kien ma khong doi rho. rho that uoc luong Monte Carlo 400000 mau.
Do tren moi dong (n cua so):
  lam2_batch = (mean<v_j,v_{j-2}> - c)/(mean<v_j,v_{j-1}> - c), c = ||mean v||^2 (ty so hai tre, ca dong, khong dieu chuan)
  kap1_batch = (mean<v_j,v_{j-1}> - c)/(1 - c)                       (kappa tre mot, ca dong)
  lamK_A, lamK_B: trung binh lambda_j cua KaPA o nua sau dong (f_kapa_momb, hang so cua bai, beta 0,99, smax 0,998;
    A: nu = 10, lambda0 = 0 (gan nhu khong tien nghiem); B: nu = 50, lambda0 = 0,98 (to hop hay duoc chon))
  lamK1_A: nhu A nhung kappa tre mot (f_kapa_k1)
  Accuracy: none, KaPA A, KaPA B, kappa tre mot A, HMM voi s that (oracle), EM truc tuyen (hmm_oem, rho 0,995, n0 20, smax 0,998)
Ra results/phase8_nhom3/G4/{sim_rho.csv, sim_raw.csv, sim_summary.csv}, tu choi ghi de.
"""
import csv
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(R, "scripts", "common"))
from temporal_filters import f_kapa_em, f_kapa_k1, f_kapa_momb, f_sticky  # noqa: E402

OUTD = os.path.join(R, os.environ.get("OUT_SUB", "results/phase8_nhom3/G4"))
REPS = int(os.environ.get("REPS", "50"))
NP = int(os.environ.get("NCPUS", "4"))
KS = (3, 4)
LAMS = (0.0, 0.5, 0.9, 0.98, 0.995)
ALPHAS = (0.5, 1.0, 2.0, 4.0)
PHIS = (0.0, 0.5, 0.9)
NS = (256, 1024, 3400)
CONST = dict(eta=0.002, soft=True, delta=0.01, z=2.0, cbias=True, n0=32.0, beta=0.99, smax=0.998)
HP_A = dict(CONST, nu=10.0, lam0=0.0)
HP_B = dict(CONST, nu=50.0, lam0=0.98)


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def gen(K, lam, alpha, phi, n, rng):
    s = (1 + (K - 1) * lam) / K
    y = np.empty(n, dtype=int)
    y[0] = rng.integers(K)
    stay = rng.random(n) < s
    jump = rng.integers(1, K, size=n)  # chuyen sang lop khac deu
    for t in range(1, n):
        y[t] = y[t - 1] if stay[t] else (y[t - 1] + jump[t]) % K
    xi = rng.standard_normal((n, K))
    eps = np.empty_like(xi)
    eps[0] = xi[0]
    a = np.sqrt(1 - phi * phi)
    for t in range(1, n):
        eps[t] = phi * eps[t - 1] + a * xi[t]
    Z = alpha * np.eye(K)[y] + eps
    return y, softmax(Z), s


def batch_est(V):
    c = float(V.mean(0) @ V.mean(0))
    A1 = float(np.mean(np.sum(V[1:] * V[:-1], 1)))
    A2 = float(np.mean(np.sum(V[2:] * V[:-2], 1)))
    den = A1 - c
    return (A2 - c) / den if abs(den) > 1e-12 else np.nan, den / (1 - c)


def one(args):
    K, lam, alpha, phi, n, rep = args
    key = [K, int(lam * 1000), int(alpha * 10), int(phi * 10), n, rep]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    y, V, s = gen(K, lam, alpha, phi, n, rng)
    l2, k1 = batch_est(V)
    acc = lambda P: float((P.argmax(1) == y).mean())  # noqa: E731
    PA, LA = f_kapa_momb(V, return_lam=True, **HP_A)
    PB, LB = f_kapa_momb(V, return_lam=True, **HP_B)
    P1, L1 = f_kapa_k1(V, return_lam=True, **HP_A)
    h = n // 2
    return dict(K=K, lam=lam, alpha=alpha, phi=phi, n=n, rep=rep,
                lam2_batch=round(l2, 5), kap1_batch=round(k1, 5),
                lamK_A=round(float(LA[h:].mean()), 5), lamK_B=round(float(LB[h:].mean()), 5),
                lamK1_A=round(float(L1[h:].mean()), 5),
                acc_none=acc(V), acc_kapa_A=acc(PA), acc_kapa_B=acc(PB), acc_k1_A=acc(P1),
                acc_oracle=acc(f_sticky(V, s=min(max(s, 1.0 / K + 1e-9), 0.999999))) if s > 1.0 / K else acc(V),
                acc_oem=acc(f_kapa_em(V, rho=0.995, n0=20.0, smax=0.998)))


def rho_true(K, alpha, rng, m=400000):
    y = rng.integers(K, size=m)
    V = softmax(alpha * np.eye(K)[y] + rng.standard_normal((m, K)))
    mu = np.stack([V[y == k].mean(0) for k in range(K)])
    mbar = mu.mean(0)
    return float(np.mean(np.sum(mu * mu, 1)) - mbar @ mbar), float((V.argmax(1) == y).mean())


if __name__ == "__main__":
    os.makedirs(OUTD, exist_ok=True)
    outs = {k: os.path.join(OUTD, f"sim_{k}.csv") for k in ("rho", "raw", "summary")}
    for p in outs.values():
        if os.path.exists(p):
            raise FileExistsError(p)
    rng = np.random.default_rng(12345)
    RH = []
    for K, a in itertools.product(KS, ALPHAS):
        r, ac = rho_true(K, a, rng)
        RH.append(dict(K=K, alpha=a, rho=round(r, 5), acc_source=round(ac, 4)))
        print("rho", K, a, round(r, 4), round(ac, 3), flush=True)
    with open(outs["rho"], "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(RH[0])); w.writeheader(); w.writerows(RH)
    jobs = list(itertools.product(KS, LAMS, ALPHAS, PHIS, NS, range(REPS)))
    print(f"[INFO] {len(jobs)} dong, NP={NP}", flush=True)
    with Pool(NP) as pool:
        rows = pool.map(one, jobs, chunksize=20)
    with open(outs["raw"], "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    G = {}
    for r in rows:
        G.setdefault((r["K"], r["lam"], r["alpha"], r["phi"], r["n"]), []).append(r)
    rho = {(r["K"], r["alpha"]): r["rho"] for r in RH}
    S = []
    cols = [c for c in rows[0] if c not in ("K", "lam", "alpha", "phi", "n", "rep")]
    for k, v in sorted(G.items()):
        d = dict(K=k[0], lam=k[1], alpha=k[2], rho=rho[(k[0], k[2])], phi=k[3], n=k[4], reps=len(v))
        for c in cols:
            x = np.array([r[c] for r in v], dtype=float)
            d[c + "_mean"] = round(float(np.nanmean(x)), 4)
            if c.startswith(("lam", "kap")):
                d[c + "_sd"] = round(float(np.nanstd(x)), 4)
        S.append(d)
    with open(outs["summary"], "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(S[0])); w.writeheader(); w.writerows(S)
    print("[SUCCESS]", outs)
