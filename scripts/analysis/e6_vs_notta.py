"""e6_vs_notta.py -- phan tich bo sung (2026-11-22): KaPA va CumBN so voi mo hinh khong thich nghi
(No-TTA) tren phien 2-3 cua SEED/SEED-IV. KHONG thuoc cac du doan ghi lai truoc; bao cao nhu vay.

Nguon: results/phase5_e6/s{2,3}/filters (No-TTA = order/no_tta/none, CumBN = order/bn_cum/none),
       results/phase5_e6/s{2,3}/filters_kapad (KaPA = order/bn_cum/kapa_momd_n32),
       results/phase5_e6/s{2,3}/mismatch (xshuf: KaPA = bn_cum_shuf/kapa_momd_n32, No-TTA = no_tta/none).
Moi cau hinh (dataset_s<phien>, mang): chi so theo nguoi = trung binh 5 seed. Phep so (A - B):
  order    KaPA - No-TTA, CumBN - No-TTA, KaPA - CumBN
  mismatch KaPA - No-TTA
Wilcoxon dau-hang hai phia theo nguoi (scipy, mac dinh), Holm trong ho moi chi so (acc, bal, auc) gom 12 x 4 = 48 phep so;
KTC 95% bootstrap phan vi 2000 lan lay mau lai nguoi, np.random.default_rng(0) moi phep so; r hang hai chuoi.
Ra OUT_CSV (mac dinh results/phase5_e6/vs_notta.csv, tu choi ghi de). Chi numpy/scipy.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, os.environ.get("OUT_CSV", "results/phase5_e6/vs_notta.csv"))
if os.path.exists(OUT):
    raise FileExistsError(OUT)
PAT = re.compile(r"(SEED(?:_IV)?_s\d)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv$")
SRC = {  # ten -> (thu muc con, scenario, input, filter)
    "No-TTA": ("filters", "order", "no_tta", "none"),
    "CumBN": ("filters", "order", "bn_cum", "none"),
    "KaPA": ("filters_kapad", "order", "bn_cum", "kapa_momd_n32"),
    "KaPA_mm": ("mismatch", "xshuf", "bn_cum_shuf", "kapa_momd_n32"),
    "No-TTA_mm": ("mismatch", "xshuf", "no_tta", "none"),
}
COMPS = [("order", "KaPA", "No-TTA"), ("order", "CumBN", "No-TTA"), ("order", "KaPA", "CumBN"),
         ("mismatch", "KaPA_mm", "No-TTA_mm")]
val = defaultdict(lambda: defaultdict(dict))  # (cfg, name, metric) -> sid -> seed -> value
for s in (2, 3):
    for name, (sub, sc, inp, flt) in SRC.items():
        for f in sorted(glob.glob(os.path.join(ROOT, f"results/phase5_e6/s{s}/{sub}/*_filters.csv"))):
            m = PAT.search(os.path.basename(f))
            if not m:
                continue
            cfg, seed = (m.group(1), m.group(2)), int(m.group(3))
            for r in csv.DictReader(open(f)):
                if (r["scenario"], r["input"], r["filter"]) == (sc, inp, flt):
                    for met in ("acc", "bal", "auc"):
                        d = val[(cfg, name, met)][r["subject_id"]]
                        if seed in d:
                            raise RuntimeError(f"trung {cfg} {name} {seed} {r['subject_id']}")
                        d[seed] = float(r[met])


def vec(cfg, name, met):
    D = val[(cfg, name, met)]
    sids = sorted(D, key=int)
    if len(sids) != 15 or any(len(D[x]) != 5 for x in sids):
        raise RuntimeError(f"thieu du lieu {cfg} {name} {met}: {len(sids)} nguoi, seeds {[len(D[x]) for x in sids]}")
    return sids, np.array([np.mean(list(D[x].values())) for x in sids])


rows = []
cfgs = sorted({k[0] for k in val})
assert len(cfgs) == 12, cfgs
for met in ("acc", "bal", "auc"):
    for cfg in cfgs:
        for sc, a, b in COMPS:
            sa, va = vec(cfg, a, met)
            sb, vb = vec(cfg, b, met)
            assert sa == sb
            d = va - vb
            rng = np.random.default_rng(0)
            bt = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            nz = d[d != 0]
            p = wilcoxon(va, vb).pvalue if len(nz) else 1.0
            rk = rankdata(np.abs(nz))
            rrb = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum() if len(nz) else 0.0
            rows.append(dict(metric=met, scenario=sc, comparison=f"{a.replace('_mm', '')} - {b.replace('_mm', '')}",
                             dataset=cfg[0].rsplit("_s", 1)[0], session=int(cfg[0][-1]), backbone=cfg[1],
                             mean_a=round(va.mean(), 4), mean_b=round(vb.mean(), 4), delta=round(d.mean(), 4),
                             ci_lo=round(float(np.percentile(bt, 2.5)), 4), ci_hi=round(float(np.percentile(bt, 97.5)), 4),
                             wins=int((d > 0).sum()), losses=int((d < 0).sum()), r_rb=round(float(rrb), 3), p=p))
for met in ("acc", "bal", "auc"):
    R = [r for r in rows if r["metric"] == met]
    o = sorted(range(len(R)), key=lambda i: R[i]["p"])
    run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(R) - j) * R[i]["p"]))
        R[i]["p_holm"] = run
        R[i]["m_family"] = len(R)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for met in ("acc", "bal", "auc"):
    for sc, a, b in COMPS:
        R = [r for r in rows if r["metric"] == met and r["comparison"] == f"{a.replace('_mm', '')} - {b.replace('_mm', '')}"
             and r["scenario"] == sc]
        for ds in ("SEED", "SEED_IV"):
            Q = [r for r in R if r["dataset"] == ds]
            print(f"{met:4s} {sc:8s} {Q[0]['comparison']:16s} {ds:8s} d {min(r['delta'] for r in Q):+.3f}..{max(r['delta'] for r in Q):+.3f}"
                  f"  holm {sum(r['p_holm'] < 0.05 for r in Q)}/6  CI>0 {sum(r['ci_lo'] > 0 for r in Q)}/6  CI<0 {sum(r['ci_hi'] < 0 for r in Q)}/6")
print(f"[SUCCESS] {OUT}")
