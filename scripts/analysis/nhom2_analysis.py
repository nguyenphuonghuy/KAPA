"""nhom2_analysis.py -- nhom 2 (2026-11-26). Chi numpy/scipy, khong chon gi moi:
moi bo loc dung sieu tham so da chon o kich ban 'order', dau vao bn_cum (cot hp trong *_filters.csv), nhu luc trien khai.

P1 lam_decomp.csv phan ra lambda_j = w_j lhat_j + (1 - w_j) lambda0, w_j = m2/(m2 + nu): trung binh ca dong, nua sau,
                   64 cua so dau cua lambda_j, cua phan uoc luong w_j lhat_j va phan tien nghiem (1 - w_j) lambda0, va lhat_j.
                   Dong theo trial (P_bn_cum) va dong xao tron khong khop (P_bn_cum_shuf[perm]). Ham lam_parts tai tao dung
                   vong lap cua f_kapa_momb (kiem: lambda trung voi return_lam tren 1 nguoi moi dump, sai lech <= 1e-12).
P2 hp_selected.csv sieu tham so KaPA duoc chon, dem theo bo du lieu x phien.
P3 mismatch_prefix.csv kich ban khong khop: Accuracy tren N cua so dau (32, 64, 128, 256) va ca dong cua
                   CumBN (none), HMM co dinh, LDS, OATTA, OATTA-LLR, KaPA tren dong xao tron. Kiem: Accuracy ca dong cua KaPA
                   trung voi results/phase3/mismatch_kapad (phien 1) / phase5_e6/s*/mismatch (phien 2-3).
P4 o2s_trace.csv dong doi dang giua chung (o2s, CumBN chay that, real_dump): lambda_j trung binh 64 cua so truoc
                   diem doi, lambda_j tai do lech 16..512 sau diem doi, so cua so den khi lambda_j <= nua gia tri truoc diem doi,
                   va Accuracy KaPA - CumBN tren 64 / 256 cua so dau sau diem doi va tren ca nua sau.
Ra results/phase7_nhom2/, tu choi ghi de. PARTS=P1,P2,P3,P4 (mac dinh tat ca).
"""
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(R, "scripts", "common"))
from temporal_filters import FUNCS, f_kapa_momb, metrics  # noqa: E402
from stream_variants import half_point  # noqa: E402

OUTD = os.path.join(R, "results/phase7_nhom2")
PARTS = os.environ.get("PARTS", "P1,P2,P3,P4").split(",")
KF = "kapa_momd_n32"
MMF = ["none", "sticky", "lds", "oatta", "oatta_llr", KF]
SRC = []  # (phien, dump dir, hp dirs, mismatch dirs, real_dump dir)
for d in sorted(glob.glob(os.path.join(R, "results/phase2_dump/*_seed20*"))):
    SRC.append((1, d, [f"{R}/results/phase2/{x}" for x in ("filters", "filters_kapad", "filters_lds", "filters_llr")],
                [f"{R}/results/phase3/{x}" for x in ("mismatch", "mismatch_kapad", "mismatch_llr")],
                os.path.join(R, "results/phase4/real_dump", os.path.basename(d))))
for d in sorted(glob.glob(os.path.join(R, "results/phase5_e6/dump/*_seed20*"))):
    s = 2 if "_s2_" in d else 3
    SRC.append((s, d, [f"{R}/results/phase5_e6/s{s}/{x}" for x in ("filters", "filters_kapad", "filters_lds", "filters_llr")],
                [f"{R}/results/phase5_e6/s{s}/mismatch"], os.path.join(R, "results/phase5_e6/real_dump", os.path.basename(d))))


def out(name):
    p = os.path.join(OUTD, name)
    if os.path.exists(p):
        raise FileExistsError(p)
    return p


def lam_parts(Q, beta, eta, nu, smax, soft, lam0=0.0, delta=0.0, z=0.0, cbias=False, n0=0.0):
    """Tai tao phan tinh lambda cua f_kapa_momb (khong loc): tra ve lam, w*lhat, (1-w)*lam0, lhat theo tung cua so."""
    K = Q.shape[1]
    lam_max = (K * smax - 1) / (K - 1)
    l0 = min(lam0, lam_max)
    n = len(Q)
    L, E, P, H = (np.empty(n) for _ in range(4))
    f = np.zeros(K) if cbias else np.full(K, 1.0 / K); a1 = a2 = b1 = 0.0; m1 = m2 = 0
    S = np.zeros(K); N = 0.0; dk = 1.0
    v1 = v2 = None
    r = (1 - beta) / (1 + beta)
    for t, q in enumerate(Q):
        v = q if soft else np.eye(K)[int(q.argmax())]
        if v1 is not None:
            x = float(v1 @ v)
            a1 = beta * a1 + (1 - beta) * x; b1 = beta * b1 + (1 - beta) * x * x; m1 += 1
        if v2 is not None:
            a2 = beta * a2 + (1 - beta) * float(v2 @ v); m2 += 1
        f = (1 - eta) * f + eta * v
        if cbias:
            S = (1 - eta) * S + v; N = (1 - eta) * N + 1.0; dk *= (1 - eta)
            fc = (S + n0 * dk / K) / (N + n0 * dk)
        else:
            fc = f
        c = float(fc @ fc)
        lam, e, pr, lh = l0, 0.0, l0, np.nan
        if m2 > 0:
            bc = 1 - beta ** m1
            A1 = a1 / bc; A2 = a2 / (1 - beta ** m2)
            den = A1 - c
            d2 = delta * delta
            if z > 0:
                d2 += z * z * max(b1 / bc - A1 * A1, 0.0) * max(r, 1.0 / m1)
            if d2 > 0:
                lh = float(np.clip((A2 - c) * den / (den * den + d2), 0.0, lam_max))
            else:
                lh = float(np.clip((A2 - c) / den, 0.0, lam_max)) if den > 1e-6 else 0.0
            w = m2 / (m2 + nu)
            e, pr = w * lh, (1 - w) * l0
            lam = (m2 * lh + nu * l0) / (m2 + nu)
        L[t], E[t], P[t], H[t] = lam, e, pr, lh
        v2, v1 = v1, v
    return L, E, P, H


def load_hp(name, dirs, filt):
    hp = {}
    for d in dirs:
        f = os.path.join(d, f"{name}_filters.csv")
        if not os.path.exists(f):
            continue
        for r in csv.DictReader(open(f)):
            if r["scenario"] == "order" and r["input"] == "bn_cum" and r["filter"] == filt:
                hp[r["subject_id"]] = json.loads(r["hp"])
    return hp


def load_mm(name, dirs):
    acc = {}
    for d in dirs:
        f = os.path.join(d, f"{name}_filters.csv")
        if os.path.exists(f):
            for r in csv.DictReader(open(f)):
                if r["scenario"] == "xshuf" and r["input"] == "bn_cum_shuf":
                    acc[(r["filter"], r["subject_id"])] = float(r["acc"])
    return acc


def tests(d):
    for f in sorted(glob.glob(os.path.join(d, "fold*_test_*.npz"))):
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta["role"] == "test":
            yield f, z, meta


r4 = lambda x: round(float(x), 4)  # noqa: E731
P1, P2, P3, P4 = [], Counter(), [], []
checked = 0
for sess, d, hpd, mmd, rdd in SRC:
    name = os.path.basename(d)
    ds = name.split("_s")[0] if name.startswith("SEED") else name.split("_")[0]
    cfg = name.rsplit("_seed", 1)[0]
    seed = int(name.rsplit("_seed", 1)[1])
    HP = {f: load_hp(name, hpd, f) for f in MMF if f != "none"}
    MM = load_mm(name, mmd) if "P3" in PARTS else {}
    first = True
    for f, z, meta in tests(d):
        sid, y = meta["subject_id"], z["y"]
        n, K = len(y), z["P_bn_cum"].shape[1]
        hp = HP[KF][sid]
        perm = np.random.RandomState(meta["shuffle_seed"]).permutation(n)
        Qo = z["P_bn_cum"].astype(np.float64)
        Qx = z["P_bn_cum_shuf"][perm].astype(np.float64)
        base = dict(session=sess, dataset=ds, cfg=cfg, seed=seed, subject_id=sid, n=n)
        if "P2" in PARTS:
            P2[(ds, sess, hp["beta"], hp["nu"], hp["smax"], hp["lam0"])] += 1
        if "P1" in PARTS:
            for st, Q in (("order", Qo), ("xshuf", Qx)):
                L, E, Pp, H = lam_parts(Q, **hp)
                if first:
                    _, lam_ref = f_kapa_momb(Q, return_lam=True, **hp)
                    if np.max(np.abs(lam_ref - L)) > 1e-12:
                        raise RuntimeError(f"lam_parts lech f_kapa_momb: {f}")
                    checked += 1
                h = n // 2
                row = dict(base, stream=st, beta=hp["beta"], nu=hp["nu"], lam0=hp["lam0"], smax=hp["smax"])
                for tag, sl in (("all", slice(None)), ("2nd", slice(h, None)), ("f64", slice(0, 64))):
                    row[f"lam_{tag}"] = r4(L[sl].mean()); row[f"est_{tag}"] = r4(E[sl].mean())
                    row[f"prior_{tag}"] = r4(Pp[sl].mean()); row[f"lhat_{tag}"] = r4(np.nanmean(H[sl]))
                P1.append(row)
        if "P3" in PARTS:
            yx = y[perm]
            for flt in MMF:
                o = Qx if flt == "none" else FUNCS[flt](Qx[:256] if flt != KF else Qx, **HP[flt][sid])
                row = dict(base, filter=flt)
                for N in (32, 64, 128, 256):
                    row[f"acc_{N}"] = r4(np.mean(o[:N].argmax(1) == yx[:N]))
                if flt in ("none", KF):
                    row["acc_full"] = r4(np.mean(o.argmax(1) == yx))
                    ref = MM.get((flt, sid))
                    if ref is not None and abs(ref - row["acc_full"]) > 1.5e-4:
                        raise RuntimeError(f"P3 lech ket qua khong khop goc {f} {flt}: {row['acc_full']} vs {ref}")
                P3.append(row)
        if "P4" in PARTS and os.path.isdir(rdd):
            Z = np.load(os.path.join(rdd, os.path.basename(f)), allow_pickle=False)
            idx = Z["idx_o2s"]
            Qs = Z["P_o2s"].astype(np.float64)
            h = half_point(n)
            if not np.array_equal(idx[:h], np.arange(h)):
                raise RuntimeError(f"o2s nua dau khong theo trial: {f}")
            L, _, _, _ = lam_parts(Qs, **hp)
            outk = f_kapa_momb(Qs, **hp)
            ys = y[idx]
            pre = float(L[h - 64:h].mean())
            row = dict(base, half=h, lam_pre64=r4(pre))
            for o_ in (16, 32, 64, 128, 256, 512):
                row[f"lam_p{o_}"] = r4(L[h + o_ - 1]) if h + o_ - 1 < n else ""
            below = np.where(L[h:] <= pre / 2)[0]
            row["t_half"] = int(below[0]) + 1 if len(below) else ""
            row["lam_post_last64"] = r4(L[-64:].mean())
            for N in (64, 256, None):
                sl = slice(h, h + N if N else None)
                row[f"dKC_{N or 'all'}"] = r4(np.mean(outk[sl].argmax(1) == ys[sl]) - np.mean(Qs[sl].argmax(1) == ys[sl]))
            P4.append(row)
        first = False
    print(f"[xong] {name}", flush=True)


def write(rows, fname):
    if not rows:
        return
    p = out(fname)
    keys = list(rows[0])
    for x in rows:
        keys += [k for k in x if k not in keys]
    with open(p, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys, restval="")
        w.writeheader(); w.writerows(rows)
    print("[ghi]", p, len(rows))


write(P1, "lam_decomp.csv")
write([dict(dataset=k[0], session=k[1], beta=k[2], nu=k[3], smax=k[4], lam0=k[5], count=v) for k, v in sorted(P2.items())],
      "hp_selected.csv")
write(P3, "mismatch_prefix.csv")
write(P4, "o2s_trace.csv")
print(f"[SUCCESS] kiem lam_parts tren {checked} dong")
