"""nhom3_g2sel.py -- nhom 3 G2-sel (2026-11-27). Chi numpy/scipy.

Chon dau vao BN theo fold tren nguoi kiem dinh: moi (cau hinh, seed, nguoi kiem thu = fold) chon trong INPUTS dau vao co val_bal
cao nhat o hang scenario 'order' cua G2b/s*/filters (val_bal = Accuracy can bang trung binh tren 3 nguoi kiem dinh cua fold, voi
sieu tham so tot nhat cua bo loc do). Hoa thi lay thu tu INPUTS (bn_cum truoc). Chon rieng cho 'none' va cho KaPA.
Dau vao da chon dung nguyen tren moi dong: order, shuf (filters), xshuf (mismatch), xorder (revmismatch),
tperm (trung binh 3 hoan vi: G2/tp_eval.csv cho dau vao moi, phase6_e7/X6/x6_eval.csv cho bn_cum).
So: chon - CumBN (none), KaPA(chon) - KaPA(CumBN), KaPA(chon) - chon(none). Wilcoxon hai phia theo nguoi (15), KTC bootstrap
2000 lan rng(0). Mo ta, khong vao ho Holm nao. Ra results/phase8_nhom3/G2/g2sel_stats.csv va g2sel_choice.csv, tu choi ghi de.
"""
import csv
import glob
import os
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(R, "results/phase8_nhom3/G2/g2sel_stats.csv")
OUTC = os.path.join(R, "results/phase8_nhom3/G2/g2sel_choice.csv")
for f in (OUT, OUTC):
    if os.path.exists(f):
        raise FileExistsError(f)
NAME = re.compile(r"^(SEED.*?_(?:eegnet|deepconvnet|shallowconvnet))_seed(\d+)_filters\.csv$")
K = "kapa_momd_n32"
INPUTS = ("bn_cum", "bn_ema05", "bn_ema20", "bn_cum_b1")
FILTS = ("none", K)
ACC = defaultdict(dict)   # (cfg, stream, input, filter) -> {(sid, seed): acc}
VAL = {}                  # (cfg, seed, sid, input, filter) -> val_bal (order)

for s in (1, 2, 3):
    base = os.path.join(R, f"results/phase8_nhom3/G2b/s{s}")
    for sub, stream_of in (("filters", None), ("mismatch", "xshuf"), ("revmismatch", "xorder")):
        for f in glob.glob(os.path.join(base, sub, "*_filters.csv")):
            m = NAME.match(os.path.basename(f))
            cfg, seed = m.group(1), int(m.group(2))
            for r in csv.DictReader(open(f)):
                inp = r["input"].replace("_shuf", "")
                if inp not in INPUTS or r["filter"] not in FILTS:
                    continue
                st = r["scenario"] if stream_of is None else stream_of
                ACC[(cfg, st, inp, r["filter"])][(r["subject_id"], seed)] = float(r["acc"])
                if stream_of is None and r["scenario"] == "order":
                    VAL[(cfg, seed, r["subject_id"], inp, r["filter"])] = float(r["val_bal"])
for r in csv.DictReader(open(os.path.join(R, "results/phase8_nhom3/G2/tp_eval.csv"))):
    if r["input"] in INPUTS and r["filter"] in FILTS:
        ACC[(r["cfg"], "tp_" + r["perm"], r["input"], r["filter"])][(r["subject_id"], int(r["seed"]))] = float(r["acc"])
for r in csv.DictReader(open(os.path.join(R, "results/phase6_e7/X6/x6_eval.csv"))):
    if r["perm"] != "any" and r["filter"] in FILTS:
        ACC[(r["cfg"], "tp_" + r["perm"], "bn_cum", r["filter"])][(r["subject_id"], int(r["seed"]))] = float(r["acc"])

CFG = sorted({k[0] for k in ACC if k[1] == "order"})
assert len(CFG) == 18, CFG
choice = {}  # (cfg, seed, sid, filt) -> input
crow = []
for (cfg, seed, sid, inp, filt) in VAL:
    if (cfg, seed, sid, filt) in choice:
        continue
    vals = [VAL[(cfg, seed, sid, x, filt)] for x in INPUTS]
    pick = INPUTS[int(np.argmax(vals))]  # argmax lay chi so dau khi hoa
    choice[(cfg, seed, sid, filt)] = pick
    crow.append(dict(cfg=cfg, seed=seed, subject_id=sid, filter=filt, pick=pick, **{f"val_{x}": v for x, v in zip(INPUTS, vals)}))
assert len(choice) == 18 * 5 * 15 * 2, len(choice)


def acc_of(cfg, stream, inp, filt, sid, seed):
    if stream == "tperm":
        return float(np.mean([ACC[(cfg, f"tp_tperm{k}", inp, filt)][(sid, seed)] for k in (1, 2, 3)]))
    return ACC[(cfg, stream, inp, filt)][(sid, seed)]


def subj(cfg, stream, arm):
    """arm = ('sel'|input, filter)."""
    inp, filt = arm
    by = defaultdict(list)
    for (c, seed, sid, f), pick in choice.items():
        if c != cfg or f != filt:
            continue
        by[sid].append(acc_of(cfg, stream, pick if inp == "sel" else inp, filt, sid, seed))
    assert len(by) == 15 and all(len(v) == 5 for v in by.values()), (cfg, stream, arm)
    return {s: float(np.mean(v)) for s, v in by.items()}


rows = []
COMPS = [(("sel", "none"), ("bn_cum", "none")), (("sel", K), ("bn_cum", K)), (("sel", K), ("sel", "none")),
         (("sel", K), ("bn_cum", "none"))]
for stream in ("order", "shuf", "xshuf", "xorder", "tperm"):
    for a, b in COMPS:
        for cfg in CFG:
            A, B = subj(cfg, stream, a), subj(cfg, stream, b)
            sids = sorted(A, key=int)
            d = np.array([A[s] - B[s] for s in sids])
            rng = np.random.default_rng(0)
            bt = [d[rng.integers(0, 15, 15)].mean() for _ in range(2000)]
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            rows.append(dict(stream=stream, a="/".join(a), b="/".join(b), cfg=cfg, n=15, delta=round(float(d.mean()), 4),
                             ci_lo=round(float(np.percentile(bt, 2.5)), 4), ci_hi=round(float(np.percentile(bt, 97.5)), 4),
                             wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=round(p, 6)))
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(OUTC, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
for filt in FILTS:
    for ds in ("SEED", "SEED_IV"):
        c = Counter(v for (cfg, _, _, f), v in choice.items() if f == filt and cfg.split("_s")[0] == ds)
        print(f"[CHON] {filt:14s} {ds:7s} " + " ".join(f"{x}={c[x]}" for x in INPUTS))
print(f"[SUCCESS] {OUT} ({len(rows)} dong), {OUTC} ({len(crow)} dong)")
