"""e5_prep_pi4.py -- E5 bai bao (2026-11-20): dong goi dau vao do do tre tren Raspberry Pi 4.

Chi dung thu vien chuan + numpy (chay duoc tren login node). Ra thu muc PKG (mac dinh pi4_pkg/e5, tu choi neu da co):
  dumps/<dump>/<file npz dau tien theo sorted(glob)>   chi chua mang P_bn_cum (giong file phase4_timing.py doc)
  hp/<dump>_filters.csv     moi bo loc 1 dong (scenario=order, input=bn_cum, hp = dung hp trong timing.csv cua HPC),
                            nen most_common() cua phase4_timing.py tra lai DUNG to hop da do tren HPC
  ckpt/<model>.pt           checkpoint that SEED phien 1, seed 2025, nguoi 1 (chi de nap trong so; do tre khong
                            phu thuoc gia tri trong so)
  common/temporal_filters.py, code/   ban sao NGUYEN VAN cua phase4_timing.py, pi_bench_multi_backbone.py,
                            pi_bench_seed_e5.py, run_e5_pi4.sh
  manifest.json             sha256 cua moi file + nguon
Kiem: so cua so cua moi dump phai bang cot n trong timing.csv.
"""
import csv
import glob
import hashlib
import json
import os
import shutil

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PKG = os.path.join(ROOT, os.environ.get("PKG", "pi4_pkg/e5"))
TIMING = os.path.join(ROOT, "results/phase4/budget/timing.csv")
DUMP_ROOT = os.path.join(ROOT, "results/phase2_dump")
CKPT_ROOT = os.path.join(ROOT, "checkpoints/seed/checkpoints")
MODELS = ["eegnet", "deepconvnet", "shallowconvnet"]
CODE = ["scripts/common/temporal_filters.py", "scripts/analysis/phase4_timing.py",
        "scripts/pi_bench_multi_backbone.py", "scripts/pi_bench_seed_e5.py", "jobs/run_e5_pi4.sh"]

if os.path.exists(PKG):
    raise FileExistsError(PKG)
rows = list(csv.DictReader(open(TIMING)))
dumps = sorted({r["dump"] for r in rows})
src = {}
for d in dumps:
    f = sorted(glob.glob(os.path.join(DUMP_ROOT, d, "fold*_test_*.npz")))[0]
    Q = np.load(f)["P_bn_cum"]
    n_ref = {int(r["n"]) for r in rows if r["dump"] == d}
    if n_ref != {len(Q)}:
        raise RuntimeError(f"{d}: n={len(Q)} khac timing.csv {n_ref}")
    os.makedirs(os.path.join(PKG, "dumps", d))
    out = os.path.join(PKG, "dumps", d, os.path.basename(f))
    np.savez(out, P_bn_cum=Q)
    src[out] = f
    os.makedirs(os.path.join(PKG, "hp"), exist_ok=True)
    with open(os.path.join(PKG, "hp", f"{d}_filters.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["scenario", "input", "filter", "hp"])
        w.writeheader()
        for r in rows:
            if r["dump"] == d:
                w.writerow(dict(scenario="order", input="bn_cum", filter=r["filter"], hp=r["hp"]))
    print(f"[INFO] {d}: n={len(Q)} K={Q.shape[1]} <- {os.path.relpath(f, ROOT)}")
os.makedirs(os.path.join(PKG, "ckpt"))
for m in MODELS:
    f = os.path.join(CKPT_ROOT, f"SEED_s1_{m}_seed2025", "subject_1_best.pt")
    out = os.path.join(PKG, "ckpt", f"{m}.pt")
    shutil.copy2(f, out)
    src[out] = f
os.makedirs(os.path.join(PKG, "code"))
os.makedirs(os.path.join(PKG, "common"))  # phase4_timing.py tim temporal_filters o ../common
for c in CODE:
    sub = "common" if c.endswith("temporal_filters.py") else "code"
    out = os.path.join(PKG, sub, os.path.basename(c))
    shutil.copy2(os.path.join(ROOT, c), out)
    src[out] = os.path.join(ROOT, c)
man = {os.path.relpath(k, PKG): dict(src=os.path.relpath(v, ROOT), sha256=hashlib.sha256(open(k, "rb").read()).hexdigest())
       for k, v in src.items()}
json.dump(man, open(os.path.join(PKG, "manifest.json"), "w"), indent=1, sort_keys=True)
print(f"[SUCCESS] {PKG} ({len(man)} file)")
