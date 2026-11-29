"""nhom2_summary.py -- tom tat P1-P4 cua nhom2_analysis.py (2026-11-26): trung binh theo nguoi (qua seed) roi theo cau hinh,
in theo bo du lieu x phien. Chi in, khong ghi file. Chi numpy/scipy."""
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
D = os.path.join(R, "results/phase7_nhom2")
rd = lambda f: list(csv.DictReader(open(os.path.join(D, f))))  # noqa: E731
GRP = lambda r: (r["dataset"], "s1" if r["session"] == "1" else "s23")  # noqa: E731


def per_person(rows, keyf, val):
    """(nhom, cfg, nguoi) -> trung binh qua seed; tra ve nhom -> list gia tri theo (cfg, nguoi)."""
    A = defaultdict(list)
    for r in rows:
        v = val(r)
        if v is not None:
            A[(keyf(r), r["cfg"], r["subject_id"])].append(v)
    B = defaultdict(list)
    for (k, c, s), v in A.items():
        B[k].append(np.mean(v))
    return B


print("== P1 phan ra lambda (trung binh nua sau dong, theo nguoi-cau hinh) ==")
P1 = rd("lam_decomp.csv")
for st in ("order", "xshuf"):
    for part in ("lam", "est", "prior", "lhat"):
        for tag in ("2nd", "f64", "all"):
            B = per_person([r for r in P1 if r["stream"] == st], GRP, lambda r: float(r[f"{part}_{tag}"]))
            print(st, part, tag, {k: round(float(np.mean(v)), 3) for k, v in sorted(B.items())})
    B = per_person([r for r in P1 if r["stream"] == st], GRP,
                   lambda r: float(r["prior_2nd"]) / float(r["lam_2nd"]) if float(r["lam_2nd"]) > 0 else None)
    print(st, "ti le tien nghiem / lambda (nua sau)", {k: round(float(np.median(v)), 3) for k, v in sorted(B.items())})
    B = per_person([r for r in P1 if r["stream"] == st], GRP, lambda r: float(r["n"]))
    print(st, "do dai dong", {k: (int(np.min(v)), int(np.max(v))) for k, v in sorted(B.items())})

print("\n== P2 sieu tham so duoc chon (KaPA, order, bn_cum) ==")
P2 = rd("hp_selected.csv")
for fac in ("beta", "nu", "smax", "lam0"):
    C = defaultdict(lambda: defaultdict(int))
    for r in P2:
        C[(r["dataset"], "s1" if r["session"] == "1" else "s23")][r[fac]] += int(r["count"])
    print(fac, {k: dict(sorted(v.items())) for k, v in sorted(C.items())})

print("\n== P3 khong khop, N cua so dau: KaPA - doi thu (trung binh theo nguoi), so cau hinh KaPA thap hon ==")
P3 = rd("mismatch_prefix.csv")
V = defaultdict(dict)  # (cfg, sid, seed, filt) -> row
for r in P3:
    V[(r["cfg"], r["subject_id"], r["seed"])][r["filter"]] = r
for comp in ("none", "sticky", "lds", "oatta", "oatta_llr"):
    for N in ("32", "64", "128", "256", "full"):
        if N == "full" and comp != "none":
            continue
        A = defaultdict(list)
        for (cfg, sid, seed), F in V.items():
            A[(cfg, sid)].append(float(F["kapa_momd_n32"][f"acc_{N}"]) - float(F[comp][f"acc_{N}"]))
        C = defaultdict(list)
        for (cfg, sid), v in A.items():
            C[cfg].append(np.mean(v))
        G = defaultdict(list)
        for cfg, v in C.items():
            ds = cfg.split("_s")[0] if cfg.startswith("SEED") else cfg.split("_")[0]
            ses = "s1" if "_s1_" in cfg or not cfg.startswith("SEED") else "s23"
            G[(ds, ses)].append(np.mean(v))
        print(f"KaPA-{comp:9s} N={N:4s}", {k: (round(float(np.mean(v)), 4), f"{sum(x < 0 for x in v)}/{len(v)} am")
                                            for k, v in sorted(G.items())})

print("\n== P4 doi dang o2s: lambda truoc/sau diem doi, t_half, KaPA - CumBN sau diem doi ==")
P4 = rd("o2s_trace.csv")
for col in ("lam_pre64", "lam_p16", "lam_p32", "lam_p64", "lam_p128", "lam_p256", "lam_p512", "lam_post_last64",
            "dKC_64", "dKC_256", "dKC_all"):
    B = per_person(P4, GRP, lambda r: float(r[col]) if r[col] != "" else None)
    print(col, {k: round(float(np.mean(v)), 3) for k, v in sorted(B.items())})
B = per_person(P4, GRP, lambda r: float(r["t_half"]) if r["t_half"] != "" else 1e9)
print("t_half trung vi (cua so)", {k: float(np.median(v)) for k, v in sorted(B.items())})
B = per_person(P4, GRP, lambda r: 1.0 if r["t_half"] == "" else 0.0)
print("ti le khong bao gio xuong nua", {k: round(float(np.mean(v)), 3) for k, v in sorted(B.items())})
B = per_person(P4, GRP, lambda r: float(r["n"]) - float(r["half"]))
print("so cua so sau diem doi", {k: (int(min(v)), int(max(v))) for k, v in sorted(B.items())})
