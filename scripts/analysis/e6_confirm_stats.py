"""e6_confirm_stats.py -- E6 (2026-11-20): kiem xac nhan KaPA tren phien 2-3 cua SEED va SEED-IV.

Du doan va ho Holm KHAI BAO TRUOC, truoc khi co ket qua phien 2-3.
Chi so chinh: acc (mot ho, m = 84); bal la ho rieng cung 84 phep so, chi bao kem.
  H1  order  : KaPA > BN-Adapt                         (filters: order/bn_cum/kapa_momd_n32 vs order/bn_adapt/none)
  H2  xshuf  : KaPA > HMM co dinh, LDS, OATTA          (mismatch: xshuf/bn_cum_shuf/<loc>)
  H3a block  : KaPA > OATTA-LLR, trung binh theo nguoi cua block2, block4, block8, block16 (probe, input bn_cum)
  H3b trunc8 : KaPA > OATTA-LLR                        (probe, input bn_cum)
  H4  prefix32: KaPA < OATTA-LLR                       (probe kind=prefix, input bn_cum)
Don vi = nguoi kiem thu (trung binh qua 5 seed). Wilcoxon dau-hang hai phia. "Xac nhan" = p_holm < 0,05 VA dau delta
dung chieu du doan; co y nghia nguoc chieu -> "sai". Phan BAO KEM (khong vao ho Holm): delta + KTC 95% bootstrap.
Moi dong deu co ci_lo, ci_hi (bootstrap phan vi, CI_BOOT lan lay mau lai NGUOI, np.random.default_rng(0) moi
(cau hinh, chi so, kich ban)).

Bien moi truong: FILT_DIRS, MM_DIRS, PROBE_DIRS (':' hoac '+'), OUT_CSV (tu choi ghi de), CI_BOOT (mac dinh 2000),
SESSIONS (mac dinh 2,3 -> 12 cau hinh, m = 84; '1' chi de chay thu logic tren du lieu phien 1, KHONG phai kiem xac nhan).
Chi numpy/scipy/csv.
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
SESSIONS = [int(x) for x in os.environ.get("SESSIONS", "2,3").split(",")]  # chi doi de chay thu logic tren phien 1
CFGS = [(f"{ds}_s{s}", bb) for ds in ("SEED", "SEED_IV") for s in SESSIONS
        for bb in ("eegnet", "deepconvnet", "shallowconvnet")]
SEEDS = [2025, 2026, 2027, 2028, 2029]
N_SUBJ = 15
METRICS = ("acc", "bal")
PROP = "kapa_momd_n32"
BLOCKS = ("block2", "block4", "block8", "block16")
PAT = re.compile(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_(filters|probe)\.csv$")

# V[(cfg, key)][metric][sid][seed] = gia tri; key la tuple mo ta (nguon, ...)
V = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))


def put(cfg, key, sid, seed, row, src):
    for mt in METRICS:
        d = V[(cfg, key)][mt][sid]
        x = float(row[mt])
        if seed in d:
            # bo loc 'none' co trong nhieu thu muc ket qua: chap nhan neu trung gia tri, khac thi bao loi
            if key[-1] == "none" and (d[seed] == x or abs(d[seed] - x) < 1e-9):
                continue
            raise RuntimeError(f"trung lap {src} {key} {sid} {seed}")
        d[seed] = x


def files(dlist, kind):
    out = []
    for d in dlist:
        fs = sorted(glob.glob(os.path.join(d, f"*_{kind}.csv")))
        if not fs:
            raise FileNotFoundError(f"khong co *_{kind}.csv trong {d}")
        out += fs
    return out


def parse(f):
    m = PAT.search(os.path.basename(f))
    if not m:
        raise ValueError(f)
    return (m.group(1), m.group(2)), int(m.group(3))


for f in files(dirs("FILT_DIRS"), "filters"):
    cfg, seed = parse(f)
    if cfg not in CFGS:
        continue
    for r in csv.DictReader(open(f)):
        k = (r["scenario"], r["input"], r["filter"])
        if k in {("order", "bn_cum", PROP), ("order", "bn_adapt", "none"), ("order", "bn_cum", "none"),
                 ("order", "bn_cum", "sticky"), ("order", "bn_cum", "lds"), ("order", "bn_cum", "oatta_llr")}:
            put(cfg, ("F",) + k, r["subject_id"], seed, r, f)
for f in files(dirs("MM_DIRS"), "filters"):
    cfg, seed = parse(f)
    if cfg not in CFGS:
        continue
    for r in csv.DictReader(open(f)):
        if r["scenario"] == "xshuf" and r["input"] == "bn_cum_shuf":
            put(cfg, ("M", r["filter"]), r["subject_id"], seed, r, f)
for f in files(dirs("PROBE_DIRS"), "probe"):
    cfg, seed = parse(f)
    if cfg not in CFGS:
        continue
    for r in csv.DictReader(open(f)):
        if r["input"] == "bn_cum" and r["filter"] in (PROP, "oatta_llr", "none"):
            put(cfg, ("P", r["kind"], r["variant"], r["filter"]), r["subject_id"], seed, r, f)


def vec(cfg, key, mt):
    """Vector theo nguoi (sap xep theo sid), trung binh qua 5 seed; bao loi neu thieu nguoi/seed hoac NaN."""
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


def block_mean(cfg, flt, mt):
    vs = [vec(cfg, ("P", "variant", b, flt), mt) for b in BLOCKS]
    if any(v[0] != vs[0][0] for v in vs):
        raise RuntimeError(f"tap nguoi lech giua cac khoi {cfg}")
    return vs[0][0], np.mean([v[1] for v in vs], axis=0)


# (ma, kich ban, ten doi thu, ham lay (KaPA, doi thu), chieu du doan: +1 / -1 / 0 = bao kem)
def F(k):
    return lambda cfg, mt: vec(cfg, ("F",) + k, mt)


def M(flt):
    return lambda cfg, mt: vec(cfg, ("M", flt), mt)


def P(kind, var, flt):
    return lambda cfg, mt: vec(cfg, ("P", kind, var, flt), mt)


TESTS = [("H1", "order", "BN-Adapt", F(("order", "bn_cum", PROP)), F(("order", "bn_adapt", "none")), +1)]
TESTS += [("H2", "xshuf", n, M(PROP), M(k), +1) for n, k in (("HMM co dinh", "sticky"), ("LDS", "lds"),
                                                              ("OATTA", "oatta"))]
TESTS += [("H3a", "block2-16", "OATTA-LLR", lambda c, m: block_mean(c, PROP, m),
           lambda c, m: block_mean(c, "oatta_llr", m), +1),
          ("H3b", "trunc8", "OATTA-LLR", P("variant", "trunc8", PROP), P("variant", "trunc8", "oatta_llr"), +1),
          ("H4", "prefix32", "OATTA-LLR", P("prefix", "prefix32", PROP), P("prefix", "prefix32", "oatta_llr"), -1)]
EXTRA = [("bao_kem", "order", n, F(("order", "bn_cum", PROP)), F(("order", "bn_cum", k)), 0)
         for n, k in (("OATTA-LLR", "oatta_llr"), ("HMM co dinh", "sticky"), ("LDS", "lds"), ("CumBN", "none"))]
EXTRA += [("bao_kem", "xshuf", n, M(PROP), M(k), 0) for n, k in (("CumBN", "none"), ("OATTA-LLR", "oatta_llr"))]
EXTRA += [("bao_kem", v, "OATTA-LLR", P("variant", v, PROP), P("variant", v, "oatta_llr"), 0)
          for v in ("block1", "block64", "trunc4", "trunc16", "o2s", "s2o")]

rows = []
for mt in METRICS:
    for code, sc, comp, fa, fb, sign in TESTS + EXTRA:
        for cfg in CFGS:
            sa, a = fa(cfg, mt)
            sb, b = fb(cfg, mt)
            if sa != sb:
                raise RuntimeError(f"tap nguoi lech {cfg} {code} {comp}")
            d = a - b
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            bi = np.random.default_rng(0).integers(0, len(d), size=(CI_BOOT, len(d)))
            bm = d[bi].mean(axis=1)
            rows.append(dict(metric=mt, hyp=code, scenario=sc, comparator=comp, dataset=cfg[0], backbone=cfg[1],
                             n_subj=len(d), n_seed=len(SEEDS), kapa=round(a.mean(), 4), comp=round(b.mean(), 4),
                             delta=round(d.mean(), 4), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                             losses=int((d < 0).sum()), ci_lo=round(float(np.percentile(bm, 2.5)), 4),
                             ci_hi=round(float(np.percentile(bm, 97.5)), 4), p=p, predicted_sign=sign))

for mt in METRICS:
    idx = [i for i, r in enumerate(rows) if r["metric"] == mt and r["predicted_sign"] != 0]
    if len(idx) != 7 * len(CFGS):
        raise RuntimeError(f"ho {mt} co {len(idx)} phep so, can {7 * len(CFGS)}")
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
keys = list(rows[0].keys())
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
for mt in METRICS:
    print(f"== {mt}")
    for code, sc, comp, *_ in TESTS:
        rs = [r for r in rows if r["metric"] == mt and r["hyp"] == code and r["comparator"] == comp]
        cnt = {k: sum(r["outcome"] == k for r in rs) for k in ("xac_nhan", "chua_xac_nhan", "sai")}
        print(f"  {code:4s} {sc:10s} vs {comp:12s} xac_nhan={cnt['xac_nhan']}/{len(rs)} sai={cnt['sai']} "
              f"delta=[{min(r['delta'] for r in rs):+.3f}, {max(r['delta'] for r in rs):+.3f}]")
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong)")
