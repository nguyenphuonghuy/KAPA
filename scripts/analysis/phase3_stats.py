"""phase3_stats.py -- kiem dinh chinh thuc cho phuong phap de xuat (Pha 3).

Phuong phap de xuat: CumBN + PROP_FILT (mac dinh kadapt; moi kich ban: dong theo trial 'order', dong xao tron 'shuf').
Don vi doc lap = nguoi kiem thu: chi so cua moi nguoi lay trung binh qua cac seed (cung bo nguoi
moi seed), roi so cap voi tung doi thu bang Wilcoxon signed-rank hai phia.

Ho kiem dinh (Holm): moi chi so (acc, bal, auc) la mot ho, gom moi cau hinh (bo du lieu x mang)
x 2 kich ban x moi doi thu. Doi thu xac dinh truoc khi xem ket qua Pha 3 (danh sach COMP).
Them hieu ung: Delta trung binh, so nguoi thang/hoa/thua, rank-biserial r = (W+ - W-)/(W+ + W-).

Bien moi truong: IN_DIR (thu muc *_filters.csv), OUT_CSV (tu choi ghi de). Chi numpy/scipy/csv.
CI_BOOT=B (mac dinh 0 = tat, dau ra giu nguyen nhu cu): them ci_lo, ci_hi = khoang tin cay 95% bootstrap phan vi
cua delta trung binh, lay mau lai NGUOI B lan (2026-11-20, E7 bai bao). Moi (cau hinh, chi so, kich ban)
dung cung ma tran chi so lay mau tu np.random.default_rng(0), dung chung cho moi doi thu.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

IN_DIR = os.environ["IN_DIR"]
OUT_CSV = os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
METRICS = ("acc", "bal", "auc")
# PROP_FILT: bo loc cua phuong phap de xuat (mac dinh kadapt = KaPA cu; 2026-11-19: kapa_momd_n32 = KaPA-D,
# ket qua trong IN_DIR6, khong khop trong IN_DIR7). Khi PROP_FILT khac kadapt, KaPA cu thanh doi thu.
PROPF = os.environ.get("PROP_FILT", "kadapt")
PROP = {"order": ("order", "bn_cum", PROPF), "shuf": ("shuf", "bn_cum_shuf", PROPF)}
# (nhan hien thi, khoa order, khoa shuf). No-TTA khong phu thuoc thu tu dong -> dung (order,no_tta,none) cho ca hai.
COMP = [("No-TTA", ("order", "no_tta", "none"), ("order", "no_tta", "none")),
        ("No-TTA+OATTA", ("order", "no_tta", "oatta"), ("shuf", "no_tta", "oatta")),
        ("BN-Adapt", ("order", "bn_adapt", "none"), ("shuf", "bn_adapt_shuf", "none")),
        ("RoTTA", ("order", "rotta", "none"), ("shuf", "rotta_shuf", "none")),
        ("NOTE", ("order", "note", "none"), ("shuf", "note_shuf", "none")),
        ("NOTE+IABN", ("order", "note_iabn", "none"), ("shuf", "note_iabn_shuf", "none")),
        ("UnMix-TNS", ("order", "unmix", "none"), ("shuf", "unmix_shuf", "none")),
        ("CumBN", ("order", "bn_cum", "none"), ("shuf", "bn_cum_shuf", "none")),
        ("CumBN+sticky", ("order", "bn_cum", "sticky"), ("shuf", "bn_cum_shuf", "sticky")),
        ("CumBN+OATTA", ("order", "bn_cum", "oatta"), ("shuf", "bn_cum_shuf", "oatta"))]
# Baseline LDS (ke hoach muc 3, chay 2026-11-18 trong IN_DIR2). LDS-RTS KHONG nhan qua: chi tham chieu.
if os.environ.get("IN_DIR2"):
    COMP += [("No-TTA+LDS", ("order", "no_tta", "lds"), ("shuf", "no_tta", "lds")),
             ("CumBN+LDS", ("order", "bn_cum", "lds"), ("shuf", "bn_cum_shuf", "lds")),
             ("CumBN+LDS-RTS(offline)", ("order", "bn_cum", "lds_rts"), ("shuf", "bn_cum_shuf", "lds_rts"))]

# OATTA co cong LLR (bai goc, Thuat toan 2; cai 2026-11-18 trong IN_DIR4)
if os.environ.get("IN_DIR4"):
    COMP += [("No-TTA+OATTA-LLR", ("order", "no_tta", "oatta_llr"), ("shuf", "no_tta", "oatta_llr")),
             ("CumBN+OATTA-LLR", ("order", "bn_cum", "oatta_llr"), ("shuf", "bn_cum_shuf", "oatta_llr"))]
if PROPF != "kadapt":
    COMP += [("No-TTA+KaPA-cu", ("order", "no_tta", "kadapt"), ("shuf", "no_tta", "kadapt")),
             ("CumBN+KaPA-cu", ("order", "bn_cum", "kadapt"), ("shuf", "bn_cum_shuf", "kadapt"))]
# Kich ban khong khop (IN_DIR3 = ket qua phase3_mismatch.py): sieu tham so chon tren dong kiem dinh theo
# trial, ap len dong kiem thu xao tron. Ho Holm RIENG (MODE=mismatch), khai bao 2026-11-18 truoc khi xem ket qua day du.
MODE = os.environ.get("MODE", "main")
if MODE == "mismatch":
    if not os.environ.get("IN_DIR3"):
        raise ValueError("MODE=mismatch can IN_DIR3")
    PROP = {"xshuf": ("xshuf", "bn_cum_shuf", PROPF)}
    _x = ("xshuf", "bn_cum_shuf")
    COMP = [(n, None, k) for n, k in [
        ("No-TTA", ("order", "no_tta", "none")), ("No-TTA+OATTA", ("xshuf", "no_tta", "oatta")),
        ("No-TTA+LDS", ("xshuf", "no_tta", "lds")), ("BN-Adapt", ("shuf", "bn_adapt_shuf", "none")),
        ("RoTTA", ("shuf", "rotta_shuf", "none")), ("NOTE", ("shuf", "note_shuf", "none")),
        ("NOTE+IABN", ("shuf", "note_iabn_shuf", "none")), ("UnMix-TNS", ("shuf", "unmix_shuf", "none")),
        ("CumBN", ("shuf", "bn_cum_shuf", "none")), ("CumBN+sticky", _x + ("sticky",)),
        ("CumBN+OATTA", _x + ("oatta",)), ("CumBN+LDS", _x + ("lds",)),
        ("CumBN+LDS-RTS(offline)", _x + ("lds_rts",))]]
    if os.environ.get("IN_DIR5"):
        COMP += [("No-TTA+OATTA-LLR", None, ("xshuf", "no_tta", "oatta_llr")),
                 ("CumBN+OATTA-LLR", None, _x + ("oatta_llr",))]
    if PROPF != "kadapt":
        COMP += [("No-TTA+KaPA-cu", None, ("xshuf", "no_tta", "kadapt")),
                 ("CumBN+KaPA-cu", None, _x + ("kadapt",))]
elif MODE != "main":
    raise ValueError(MODE)
SCENS = list(PROP)
BASEK = ("order", "no_tta", "none")

# data[(ds, bb)][metric][(scen, inp, filt)][sid] -> {seed: value}
data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
files = sorted(glob.glob(os.path.join(IN_DIR, "*_filters.csv")))
if not files:
    raise FileNotFoundError(IN_DIR)
_names = {os.path.basename(x) for x in files}
# Thu muc bo sung (moi thu muc phai co dung cung bo file voi IN_DIR):
#   IN_DIR2 = LDS (phase1_filters), IN_DIR3 = khong khop (phase3_mismatch), IN_DIR4 = OATTA co cong LLR
#   (phase1_filters), IN_DIR5 = OATTA co cong LLR, khong khop (phase3_mismatch),
#   IN_DIR6 = KaPA-D (phase1_filters), IN_DIR7 = KaPA-D, khong khop (phase3_mismatch).
for _e in ("IN_DIR2", "IN_DIR3", "IN_DIR4", "IN_DIR5", "IN_DIR6", "IN_DIR7"):
    if os.environ.get(_e):
        _f = sorted(glob.glob(os.path.join(os.environ[_e], "*_filters.csv")))
        if {os.path.basename(x) for x in _f} != _names:
            raise RuntimeError(f"{_e} khong cung bo file voi IN_DIR")
        files += _f
for f in files:
    m = re.match(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv", os.path.basename(f))
    if not m:
        raise ValueError(f)
    cfg, seed = (m.group(1), m.group(2)), int(m.group(3))
    with open(f) as fh:
        for r in csv.DictReader(fh):
            k = (r["scenario"], r["input"], r["filter"])
            for mt in METRICS:
                d = data[cfg][mt][k][r["subject_id"]]
                if seed in d:
                    # cung (kich ban, dau vao, 'none') co o ca hai thu muc: phai trung gia tri
                    same = (d[seed] == float(r[mt])) or (np.isnan(d[seed]) and np.isnan(float(r[mt])))
                    if k[2] != "none" or not same:
                        raise RuntimeError(f"trung lap khac gia tri {f} {k} {r['subject_id']}")
                    continue
                d[seed] = float(r[mt])


def subj_vec(D, k, sids, seeds):
    """Trung binh qua seed cho tung nguoi; bao loi neu thieu nguoi/seed hoac co NaN."""
    if k not in D or sorted(D[k]) != sorted(D[BASEK]):
        raise RuntimeError(f"thieu nguoi: {k}")
    out = []
    for s in sids:
        if sorted(D[k][s]) != seeds:
            raise RuntimeError(f"thieu seed: {k} nguoi {s}")
        v = np.array([D[k][s][sd] for sd in seeds])
        if not np.all(np.isfinite(v)):
            raise RuntimeError(f"NaN: {k} nguoi {s}")
        out.append(v.mean())
    return np.array(out)


def rank_biserial(d):
    nz = d[d != 0]
    if nz.size == 0:
        return 0.0
    rk = rankdata(np.abs(nz))
    wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum()
    return float((wp - wm) / (wp + wm))


CI_BOOT = int(os.environ.get("CI_BOOT", "0"))
rows = []
for cfg in sorted(data):
    for mt in METRICS:
        D = data[cfg][mt]
        base = BASEK
        seeds = sorted(next(iter(D[base].values())))
        # Kiem gia dinh: No-TTA khong phu thuoc thu tu dong -> dong shuf phai trung dong order.
        if ("shuf", "no_tta", "none") in D:
            o, sh = D[("order", "no_tta", "none")], D[("shuf", "no_tta", "none")]
            for s in o:
                for sd in o[s]:
                    x, y = o[s][sd], sh[s][sd]
                    if not (x == y or (np.isnan(x) and np.isnan(y)) or abs(x - y) < 1e-6):
                        raise RuntimeError(f"No-TTA order != shuf: {cfg} {mt} nguoi {s} seed {sd}")
        # Loai nguoi theo TUNG chi so (D da la data[cfg][mt]): chi xay ra voi AUC.
        # AUC khong xac dinh voi nguoi chi co mot lop nhan (vd AMIGOS-V nguoi 11): loai nguoi do khoi
        # chi so nay; nhan dien bang No-TTA (khong phu thuoc phuong phap). Nguoi bi loai in ra man hinh.
        nt = D[("order", "no_tta", "none")]
        sids = sorted(s for s in D[base] if all(np.isfinite(v) for v in nt[s].values()))
        dropped = sorted(set(D[base]) - set(sids))
        if dropped:
            print(f"[INFO] {cfg} {mt}: loai nguoi {dropped} (chi so khong xac dinh o No-TTA)")
        for sc in SCENS:
            a = subj_vec(D, PROP[sc], sids, seeds)
            BI = np.random.default_rng(0).integers(0, len(sids), size=(CI_BOOT, len(sids))) if CI_BOOT else None
            for name, ko, ks in COMP:
                b = subj_vec(D, ko if sc == "order" else ks, sids, seeds)
                d = a - b
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                rows.append(dict(metric=mt, dataset=cfg[0], backbone=cfg[1], n_subj=len(sids), n_seed=len(seeds),
                                 scenario=sc, comparator=name, prop=round(a.mean(), 4), comp=round(b.mean(), 4),
                                 delta=round(d.mean(), 4), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                                 losses=int((d < 0).sum()), r_rb=round(rank_biserial(d), 3), p=p))
                if CI_BOOT:
                    bm = d[BI].mean(axis=1)
                    rows[-1]["ci_lo"] = round(float(np.percentile(bm, 2.5)), 4)
                    rows[-1]["ci_hi"] = round(float(np.percentile(bm, 97.5)), 4)

# Holm trong tung ho (= tung chi so)
for mt in METRICS:
    idx = [i for i, r in enumerate(rows) if r["metric"] == mt]
    ps = np.array([rows[i]["p"] for i in idx])
    order = np.argsort(ps, kind="mergesort")
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for j, o in enumerate(order):
        run = max(run, min(1.0, (m - j) * ps[o]))
        adj[o] = run
    for i, pa in zip(idx, adj):
        rows[i]["m_family"] = m
        rows[i]["p_holm"] = pa
for r in rows:
    r["p"] = round(r["p"], 6)
    r["p_holm"] = round(r["p_holm"], 6)
    r["sig_holm05"] = int(r["p_holm"] < 0.05)

os.makedirs(os.path.dirname(os.path.abspath(OUT_CSV)), exist_ok=True)
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# Tom tat ra man hinh (Acc)
for cfg in sorted(data):
    print(f"\n### {cfg[0]} {cfg[1]}")
    for r in rows:
        if r["metric"] == "acc" and (r["dataset"], r["backbone"]) == cfg:
            print(f"  {r['scenario']:5s} vs {r['comparator']:13s} d={r['delta']:+.3f} "
                  f"{r['wins']}/{r['ties']}/{r['losses']} r={r['r_rb']:+.2f} p={r['p']:.4f} p_holm={r['p_holm']:.4f}")
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong)")
