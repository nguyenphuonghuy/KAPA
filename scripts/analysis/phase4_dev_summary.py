"""phase4_dev_summary.py -- tong hop phase4_dev.py: KaPA-A (kapa_mom) va kadapt so voi OATTA-LLR tren NGUOI KIEM DINH.
Don vi: nguoi kiem dinh (trung binh qua cac fold va seed ma nguoi do xuat hien). Wilcoxon chua hieu chinh (phat trien).
Bien moi truong: IN_DIR (nhieu thu muc ngan bang ':'), PAIRS (vd "kapa_momb-oatta_llr,kapa_momb-none")."""
import csv, glob, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
D = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # ... -> sid -> {(seed, fold): acc}
for f in [g for d in os.environ["IN_DIR"].split(":") for g in glob.glob(os.path.join(d, "*_dev.csv"))]:
    m = re.match(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_dev\.csv", os.path.basename(f))
    cfg, seed = (m.group(1), m.group(2)), m.group(3)
    for r in csv.DictReader(open(f)):
        cell = D[(cfg, r["input"])][(r["variant"], r["filter"])][r["val_sid"]]
        k = (seed, r["fold"])
        if k in cell:  # cung bo loc xuat hien o hai thu muc -> khong dem trung
            raise RuntimeError(f"trung quan sat: {f} {r['filter']} {r['variant']} {r['val_sid']} {k}")
        cell[k] = float(r["acc"])
VARS = ["order", "prefix32", "prefix64", "prefix128", "prefix256", "block1", "block2", "block4", "block8", "block16",
        "block64", "trunc4", "trunc8", "trunc16", "o2s", "s2o"]
cfgs = sorted({k[0] for k in D})
PAIRS = [tuple(x.split("-")) for x in os.environ.get(
    "PAIRS", "kapa_mom-oatta_llr,kadapt-oatta_llr,kapa_mom-kadapt,kapa_mom-none").split(",")]
for inp in ("bn_cum", "no_tta"):
    for a, b in PAIRS:
        print(f"\n=== {inp}: {a} - {b} (nguoi kiem dinh; * p<0.05 chua hieu chinh)")
        print("variant   " + " ".join(f"{c[0][:7]}/{c[1][:4]:>4s}" for c in cfgs))
        for v in VARS:
            cells = []
            for c in cfgs:
                A, B = D[(c, inp)][(v, a)], D[(c, inp)][(v, b)]
                if set(A) != set(B) or any(set(A[i]) != set(B[i]) for i in A):
                    raise RuntimeError(f"quan sat khong ghep cap: {c} {inp} {v} {a} {b}")
                s = sorted(A)
                d = np.array([np.mean([A[i][k] - B[i][k] for k in A[i]]) for i in s])
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                cells.append(f"{d.mean():+.3f}{'*' if p < 0.05 else ' '}")
            print(f"{v:9s} " + "    ".join(cells))
