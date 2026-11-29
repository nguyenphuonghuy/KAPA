"""nhom2_bca.py -- nhom 2 (2026-11-26; KTC BCa, phan tich theo nguoi).

KHONG sua script thong ke cu. Moi script nguon duoc chay lai (exec ma nguon, __file__ = duong dan goc) voi:
  - scipy.stats.wilcoxon boc lai de GHI vecto chenh lech theo nguoi d (d = x hoac x - y) roi goi ham that;
  - duong ra doi sang thu muc tam (scratch).
Sau do: (1) so file ra lai voi file goc tung o (phai trung het, neu khong thi dung); (2) ghep vecto d voi tung dong theo
thu tu (dong co d toan 0 thi script khong goi wilcoxon -> bo qua; kiem round(mean(d), 4) == delta tung dong);
(3) tinh KTC 95% BCa (2000 mau lai nguoi, np.random.default_rng(0) nhu script goc; z0 co hieu chinh hoa; a jackknife).
Ra results/phase7_nhom2/bca_<ten>.csv (tu choi ghi de) va results/phase7_nhom2/dvec_<ten>.npz (vecto d theo dong,
dung lai cho phan tich theo nguoi). In so dong ma ket luan "KTC chua 0 / tren 0 / duoi 0" doi giua phan vi va BCa.
Chi numpy/scipy.
"""
import csv
import os
import sys
import tempfile

import numpy as np
import scipy.stats as SS
from scipy.special import ndtri, ndtr

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTD = os.path.join(R, "results/phase7_nhom2")
os.makedirs(OUTD, exist_ok=True)
TMP = tempfile.mkdtemp(prefix="nhom2_", dir=os.environ.get("TMPDIR_NHOM2") or None)
P2, P3, P5 = (os.path.join(R, x) for x in ("results/phase2", "results/phase3", "results/phase5_e6"))
S23 = lambda sub: ":".join(f"{P5}/s{s}/{sub}" for s in (2, 3))  # noqa: E731
# (ten, script, file goc, env, (chuoi duong ra trong ma nguon -> thay bang file tam) hoac None neu dung OUT_CSV)
JOBS = [
    ("s1_main", "phase3_stats.py", f"{P3}/holm_main_v4_ci.csv",
     dict(IN_DIR=f"{P2}/filters", IN_DIR2=f"{P2}/filters_lds", IN_DIR4=f"{P2}/filters_llr", IN_DIR6=f"{P2}/filters_kapad",
          PROP_FILT="kapa_momd_n32", CI_BOOT="2000"), None),
    ("s1_mismatch", "phase3_stats.py", f"{P3}/holm_mismatch_v3_ci.csv",
     dict(IN_DIR=f"{P2}/filters", IN_DIR2=f"{P2}/filters_lds", IN_DIR3=f"{P3}/mismatch", IN_DIR4=f"{P2}/filters_llr",
          IN_DIR5=f"{P3}/mismatch_llr", IN_DIR6=f"{P2}/filters_kapad", IN_DIR7=f"{P3}/mismatch_kapad",
          PROP_FILT="kapa_momd_n32", CI_BOOT="2000", MODE="mismatch"), None),
    ("s23_confirm", "e6_confirm_stats.py", f"{P5}/confirm_acc_bal.csv",
     dict(FILT_DIRS=":".join(S23(x) for x in ("filters", "filters_kapad", "filters_lds", "filters_llr")),
          MM_DIRS=S23("mismatch"), PROBE_DIRS=S23("probe"), CI_BOOT="2000"), None),
    ("s23_vs_notta", "e6_vs_notta.py", f"{P5}/vs_notta.csv", {}, None),
    ("e7", "e7_stats.py", os.path.join(R, "results/phase6_e7/e7_stats.csv"), {}, None),
    ("e7_x5", "e7_x5_stats.py", os.path.join(R, "results/phase6_e7/X5/x5_stats.csv"), {}, '"results/phase6_e7/X5/x5_stats.csv"'),
    ("e7_x6", "e7_x6_stats.py", os.path.join(R, "results/phase6_e7/X6/x6_stats.csv"), {}, '"results/phase6_e7/X6/x6_stats.csv"'),
]
ONLY = os.environ.get("ONLY", "")
REAL_W = SS.wilcoxon


def bca(d, B=2000):
    n = len(d)
    th = d.mean()
    bm = d[np.random.default_rng(0).integers(0, n, size=(B, n))].mean(axis=1)
    pct = (float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)))
    if np.all(d == d[0]):
        return pct, pct
    z0 = ndtri(np.clip((np.sum(bm < th) + 0.5 * np.sum(bm == th)) / B, 1e-6, 1 - 1e-6))
    jk = (d.sum() - d) / (n - 1)
    u = jk.mean() - jk
    den = 6.0 * (np.sum(u ** 2)) ** 1.5
    a = float(np.sum(u ** 3) / den) if den > 0 else 0.0
    out = []
    for al in (0.025, 0.975):
        z = ndtri(al)
        q = ndtr(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(float(np.percentile(bm, 100 * q)))
    return pct, tuple(out)


def status(lo, hi):
    return "+" if lo > 0 else ("-" if hi < 0 else "0")


summary = []
for name, scr, orig, env, outlit in JOBS:
    if ONLY and name not in ONLY.split(","):
        continue
    out_csv = os.path.join(OUTD, f"bca_{name}.csv")
    if os.path.exists(out_csv):
        raise FileExistsError(out_csv)
    tmp_out = os.path.join(TMP, f"{name}.csv")
    rec = []

    def W(x, y=None, *a, **k):
        x = np.asarray(x, dtype=float)
        rec.append(x.copy() if y is None else x - np.asarray(y, dtype=float))
        return REAL_W(x, y, *a, **k) if y is not None else REAL_W(x, *a, **k)

    SS.wilcoxon = W
    src_path = os.path.join(R, "scripts/analysis", scr)
    src = open(src_path, encoding="utf-8").read()
    if outlit:
        assert src.count(outlit) == 1, (scr, outlit)
        src = src.replace(outlit, repr(tmp_out))
    old_env = dict(os.environ)
    os.environ.update(env)
    os.environ["OUT_CSV"] = tmp_out
    old_argv, old_stdout = sys.argv, sys.stdout
    sys.argv = [src_path]
    sys.stdout = open(os.path.join(TMP, f"{name}.log"), "w")
    try:
        exec(compile(src, src_path, "exec"), {"__file__": src_path, "__name__": "__main__"})
    finally:
        sys.stdout.close()
        sys.stdout, sys.argv = old_stdout, old_argv
        os.environ.clear()
        os.environ.update(old_env)
        SS.wilcoxon = REAL_W
    A = list(csv.reader(open(orig)))
    Bn = list(csv.reader(open(tmp_out)))
    if A != Bn:
        bad = sum(x != y for x, y in zip(A, Bn)) + abs(len(A) - len(Bn))
        raise RuntimeError(f"{name}: chay lai KHONG trung file goc ({bad} dong khac) -- sai env?")
    rows = list(csv.DictReader(open(orig)))
    i = 0
    res, dv = [], {}
    for j, r in enumerate(rows):
        if r.get("delta", "") == "" or r.get("ci_lo", "") == "":
            continue
        delta = float(r["delta"])
        if delta == 0 and float(r["ci_lo"]) == 0 and float(r["ci_hi"]) == 0:
            continue
        d = rec[i]
        i += 1
        if abs(round(float(d.mean()), 4) - delta) > 1.5e-4:
            raise RuntimeError(f"{name}: lech ghep dong {j}: mean {d.mean():.5f} vs delta {delta}")
        (plo, phi), (blo, bhi) = bca(d)
        if abs(plo - float(r["ci_lo"])) > 1.5e-4 or abs(phi - float(r["ci_hi"])) > 1.5e-4:
            raise RuntimeError(f"{name}: KTC phan vi tinh lai lech dong {j}: {plo:.4f},{phi:.4f} vs {r['ci_lo']},{r['ci_hi']}")
        dv[f"r{j}"] = d
        res.append(dict(row=j, **{k: r[k] for k in r if k in ("metric", "dataset", "backbone", "scenario", "comparator", "hyp",
                                                               "comparison", "session", "cfg", "exp", "stream", "a", "b",
                                                               "B", "pred", "predicted_sign")},
                        n=len(d), delta=delta, pct_lo=round(plo, 4), pct_hi=round(phi, 4), bca_lo=round(blo, 4),
                        bca_hi=round(bhi, 4), st_pct=status(plo, phi), st_bca=status(blo, bhi)))
    if i != len(rec):
        raise RuntimeError(f"{name}: con {len(rec) - i} vecto chua ghep")
    keys = sorted({k for x in res for k in x}, key=lambda k: list(res[0]).index(k) if k in res[0] else 99)
    with open(out_csv, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(res)
    np.savez_compressed(os.path.join(OUTD, f"dvec_{name}.npz"), **dv)
    ch = [x for x in res if x["st_pct"] != x["st_bca"]]
    summary.append((name, len(res), len(ch)))
    print(f"[{name}] trung file goc; {len(res)} dong co KTC; {len(ch)} dong doi ket luan KTC (phan vi -> BCa)")
    for x in ch:
        print("   ", {k: x[k] for k in x if k not in ("row",)})
print("[SUCCESS]", summary)
