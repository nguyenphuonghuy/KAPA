"""b5_stats.py -- B5 (2026-11-28): kiem chuyen phien (checkpoint phien 1 -> du lieu phien 2, 3).

Du doan va ho Holm KHAI BAO TRUOC, truoc khi co ket qua.
Cau hinh: {SEED, SEED_IV} x {s1to2, s1to3} x 3 mang = 12. Chi so chinh acc (mot ho, m = 72); bal la ho rieng.
  X1 order : KaPA > BN-Adapt               (order/bn_cum/kapa_momd_n32 vs order/bn_adapt/none)
  X2 xshuf : KaPA > HMM co dinh, LDS, OATTA (mismatch: xshuf/bn_cum_shuf/<loc>)
  X3 order : KaPA > CumBN khong loc         (order/bn_cum/none)
  X4 order : KaPA > khong thich nghi        (order/no_tta/none)
Don vi = nguoi kiem thu (trung binh qua 5 seed). Wilcoxon dau-hang hai phia. "Xac nhan" = p_holm < 0,05 VA dau delta
dung chieu; co y nghia nguoc chieu -> "sai". Bao kem (ngoai ho): KaPA vs OATTA-LLR (order, xshuf), KaPA vs CumBN (xshuf),
AUC vs khong thich nghi, va KaPA chuyen phien vs KaPA cung phien E6 (mo hinh huan luyen tren phien dich), ghep theo nguoi.
Moi dong co KTC 95% bootstrap theo nguoi (CI_BOOT lan, np.random.default_rng(0)).

Bien moi truong: FILT_DIRS, MM_DIRS, E6_DIRS (thu muc *_filters.csv cung phien cua E6, ':' hoac '+'), OUT_CSV (tu choi ghi
de), CI_BOOT (mac dinh 2000). Chi numpy/scipy/csv.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon


def dirs(name):
    return [d for d in os.environ[name].replace("+", ":").split(":") if d]


OUT_CSV = os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
CI_BOOT = int(os.environ.get("CI_BOOT", "2000"))
CFGS = [(f"{ds}_s1to{s}", bb) for ds in ("SEED", "SEED_IV") for s in (2, 3)
        for bb in ("eegnet", "deepconvnet", "shallowconvnet")]
SEEDS = [2025, 2026, 2027, 2028, 2029]
N_SUBJ = 15
METRICS = ("acc", "bal", "auc")
FAMILY = ("acc", "bal")
PROP = "kapa_momd_n32"
PAT = re.compile(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv$")
V = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))


def put(cfg, key, sid, seed, row, src):
    for mt in METRICS:
        d = V[(cfg, key)][mt][sid]
        x = float(row[mt])
        if seed in d:
            if key[-1] == "none" and abs(d[seed] - x) < 1e-9:
                continue
            raise RuntimeError(f"trung lap {src} {key} {sid} {seed}")
        d[seed] = x


def files(dlist):
    out = []
    for d in dlist:
        fs = sorted(glob.glob(os.path.join(d, "*_filters.csv")))
        if not fs:
            raise FileNotFoundError(f"khong co *_filters.csv trong {d}")
        out += fs
    return out


def parse(f):
    m = PAT.search(os.path.basename(f))
    if not m:
        raise ValueError(f)
    return (m.group(1), m.group(2)), int(m.group(3))


KEEP_F = {("order", "bn_cum", PROP), ("order", "bn_adapt", "none"), ("order", "bn_cum", "none"),
          ("order", "no_tta", "none"), ("order", "bn_cum", "oatta_llr")}
for f in files(dirs("FILT_DIRS")):
    cfg, seed = parse(f)
    if cfg in CFGS:
        for r in csv.DictReader(open(f)):
            k = (r["scenario"], r["input"], r["filter"])
            if k in KEEP_F:
                put(cfg, ("F",) + k, r["subject_id"], seed, r, f)
for f in files(dirs("MM_DIRS")):
    cfg, seed = parse(f)
    if cfg in CFGS:
        for r in csv.DictReader(open(f)):
            if r["scenario"] == "xshuf" and r["input"] == "bn_cum_shuf":
                put(cfg, ("M", r["filter"]), r["subject_id"], seed, r, f)
for f in files(dirs("E6_DIRS")):                       # cung phien: SEED_s2 -> doi chieu voi SEED_s1to2
    (c, bb), seed = parse(f)
    m = re.fullmatch(r"(SEED|SEED_IV)_s([23])", c)
    if m:
        for r in csv.DictReader(open(f)):
            if (r["scenario"], r["input"], r["filter"]) == ("order", "bn_cum", PROP):
                put((f"{m.group(1)}_s1to{m.group(2)}", bb), ("E6", PROP), r["subject_id"], seed, r, f)


def vec(cfg, key, mt):
    D = V.get((cfg, key))
    if D is None:
        raise RuntimeError(f"thieu {cfg} {key}")
    D = D[mt]
    sids = sorted(D, key=int)
    if len(sids) != N_SUBJ:
        raise RuntimeError(f"{cfg} {key}: {len(sids)} nguoi")
    out = []
    for s in sids:
        if sorted(D[s]) != SEEDS:
            raise RuntimeError(f"{cfg} {key} nguoi {s}: seed {sorted(D[s])}")
        v = np.array([D[s][x] for x in SEEDS])
        if not np.all(np.isfinite(v)):
            raise RuntimeError(f"NaN {cfg} {key} {s}")
        out.append(v.mean())
    return sids, np.array(out)


def F(k):
    return lambda cfg, mt: vec(cfg, ("F",) + k, mt)


def M(flt):
    return lambda cfg, mt: vec(cfg, ("M", flt), mt)


KAPA = F(("order", "bn_cum", PROP))
TESTS = [("X1", "order", "BN-Adapt", KAPA, F(("order", "bn_adapt", "none")), +1)]
TESTS += [("X2", "xshuf", n, M(PROP), M(k), +1) for n, k in (("HMM co dinh", "sticky"), ("LDS", "lds"), ("OATTA", "oatta"))]
TESTS += [("X3", "order", "CumBN", KAPA, F(("order", "bn_cum", "none")), +1),
          ("X4", "order", "No-TTA", KAPA, F(("order", "no_tta", "none")), +1)]
EXTRA = [("bao_kem", "order", "OATTA-LLR", KAPA, F(("order", "bn_cum", "oatta_llr")), 0),
         ("bao_kem", "xshuf", "OATTA-LLR", M(PROP), M("oatta_llr"), 0),
         ("bao_kem", "xshuf", "CumBN", M(PROP), M("none"), 0),
         ("bao_kem", "order", "KaPA cung phien (E6)", KAPA, lambda c, m: vec(c, ("E6", PROP), m), 0)]

rows = []
for mt in METRICS:
    for code, sc, comp, fa, fb, sign in TESTS + EXTRA:
        if mt == "auc" and comp not in ("No-TTA",):
            continue
        for cfg in CFGS:
            sa, a = fa(cfg, mt)
            sb, b = fb(cfg, mt)
            if sa != sb:
                raise RuntimeError(f"tap nguoi lech {cfg} {code} {comp}")
            d = a - b
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            bi = np.random.default_rng(0).integers(0, len(d), size=(CI_BOOT, len(d)))
            bm = d[bi].mean(axis=1)
            rows.append(dict(metric=mt, hyp=code if mt in FAMILY else "bao_kem", scenario=sc, comparator=comp,
                             dataset=cfg[0], backbone=cfg[1], n_subj=len(d), n_seed=len(SEEDS),
                             kapa=round(a.mean(), 4), comp=round(b.mean(), 4), delta=round(d.mean(), 4),
                             wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                             ci_lo=round(float(np.percentile(bm, 2.5)), 4), ci_hi=round(float(np.percentile(bm, 97.5)), 4),
                             p=p, predicted_sign=sign if mt in FAMILY else 0))

for mt in FAMILY:
    idx = [i for i, r in enumerate(rows) if r["metric"] == mt and r["predicted_sign"] != 0]
    if len(idx) != 6 * len(CFGS):
        raise RuntimeError(f"ho {mt} co {len(idx)} phep so, can {6 * len(CFGS)}")
    ps = np.array([rows[i]["p"] for i in idx])
    order = np.argsort(ps, kind="mergesort")
    run = 0.0
    for j, o in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[o]))
        rows[idx[o]]["p_holm"] = run
        rows[idx[o]]["m_family"] = len(ps)
for r in rows:
    r["p"] = round(r["p"], 6)
    if r["predicted_sign"] == 0:
        r["p_holm"], r["m_family"], r["outcome"] = "", "", "bao_kem"
    else:
        sig = r["p_holm"] < 0.05
        right = np.sign(r["delta"]) == r["predicted_sign"]
        r["outcome"] = "xac_nhan" if sig and right else ("sai" if sig else "chua_xac_nhan")
        r["p_holm"] = round(r["p_holm"], 6)

os.makedirs(os.path.dirname(os.path.abspath(OUT_CSV)), exist_ok=True)
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for mt in FAMILY:
    print(f"== {mt}")
    for code, sc, comp, *_ in TESTS:
        rs = [r for r in rows if r["metric"] == mt and r["hyp"] == code and r["comparator"] == comp]
        cnt = {k: sum(r["outcome"] == k for r in rs) for k in ("xac_nhan", "chua_xac_nhan", "sai")}
        print(f"  {code} {sc:6s} vs {comp:12s} xac_nhan={cnt['xac_nhan']}/{len(rs)} sai={cnt['sai']} "
              f"delta=[{min(r['delta'] for r in rs):+.3f}, {max(r['delta'] for r in rs):+.3f}]")
print("== bao kem (acc)")
for _, sc, comp, *_ in EXTRA:
    rs = [r for r in rows if r["metric"] == "acc" and r["scenario"] == sc and r["comparator"] == comp]
    print(f"  {sc:6s} vs {comp:22s} delta=[{min(r['delta'] for r in rs):+.3f}, {max(r['delta'] for r in rs):+.3f}]")
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong)")
