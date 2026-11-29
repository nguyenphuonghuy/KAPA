"""phase4_probe.py -- THAM DO (2026-11-19): tim tinh huong KaPA (kadapt) va OATTA co cong LLR (oatta_llr) khac nhau.

Moi bo loc dung sieu tham so da chon o kich ban 'order' (dong kiem dinh theo trial; cot hp trong *_filters.csv),
giong cach trien khai that. Bien the dong tao tu cung cac cua so cua nguoi kiem thu:
  order          : thu tu trial (goc)
  block{b}       : chia dong theo trial thanh khoi b cua so lien tiep, xao tron thu tu khoi (RandomState(1));
                   b=1 la xao tron hoan toan. Do ben giam khi b nho.
  trunc{L}       : moi trial chi giu L cua so dau (giu thu tu) -> doi nhan nhanh, dong ngan
  o2s / s2o      : nua dau theo trial roi nua sau xao tron / nguoc lai (doi dang dong giua chung)
  prefix{N}      : Acc tren N cua so dau cua dong theo trial (khoi dong)
Dau vao xac suat:
  no_tta : CHINH XAC voi moi bien the (No-TTA khong phu thuoc thu tu).
  bn_cum : XAP XI. order/prefix/trunc dung P_bn_cum (order va prefix chinh xac; trunc xap xi vi CumBN se thay it
           cua so hon); block/s2o dung P_bn_cum_shuf hoan vi lai (thong ke CumBN cua dong xao tron ~ thong ke ca
           nguoi); o2s: nua dau P_bn_cum (chinh xac), nua sau P_bn_cum_shuf (xap xi).
Do nhay sieu tham so (GRID=1): Acc tren nguoi kiem thu cho MOI diem luoi (khong chon), kich ban order va shuf.
Bien moi truong: DUMP_DIR, HP_DIRS (':'), OUT_CSV, GRID (0/1), FILTERS (mac dinh none,kadapt,oatta_llr). Chi numpy.
REAL_DIR (E1/E2, 2026-11-19): thu muc goc cua scripts/phase4_dump_variants.py. Khi dat, dau vao bn_cum
cua MOI bien the (tru order, von chinh xac) la CumBN CHAY THAT tren dong do (kiem idx khop tung phan tu), va them
bien the shuf0 (= kich ban xshuf, P_bn_cum_shuf chinh xac) cung shuf1..shuf4 (hoan vi RandomState(1..4), CumBN that).
Chi so bien the lay tu scripts/common/stream_variants.py (dung chung voi script dump).
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import FUNCS, GRIDS, metrics  # noqa: E402
from stream_variants import extra_shuffles, half_point, variants  # noqa: E402

DUMP_DIR = os.environ["DUMP_DIR"].rstrip("/")
OUT_CSV = os.environ["OUT_CSV"]
HP_DIRS = os.environ["HP_DIRS"].replace("+", ":").split(":")
DO_GRID = os.environ.get("GRID", "0") == "1"
REAL_DIR = os.environ.get("REAL_DIR", "").rstrip("/")
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
FILTS = os.environ.get("FILTERS", "none,kadapt,oatta_llr").replace("+", ",").split(",")  # 2026-11-19: them kapa_momd_n32
name = os.path.basename(DUMP_DIR)
hp = {}
for d in HP_DIRS:
    with open(os.path.join(d, f"{name}_filters.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["scenario"] == "order" and r["filter"] in FILTS:
                hp[(r["input"], r["filter"], r["subject_id"])] = json.loads(r["hp"])


rows = []
for f in sorted(glob.glob(os.path.join(DUMP_DIR, "fold*_*.npz"))):
    z = np.load(f, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta["role"] != "test":
        continue
    sid, y, tr = meta["subject_id"], z["y"], z["trial"]
    n = len(y); K = z["P_no_tta"].shape[1]
    Pn, Pc, Pcs = (z[k].astype(np.float64) for k in ("P_no_tta", "P_bn_cum", "P_bn_cum_shuf"))
    sperm = np.random.RandomState(meta["shuffle_seed"]).permutation(n)
    half = half_point(n)
    R = None
    if REAL_DIR:
        R = np.load(os.path.join(REAL_DIR, name, os.path.basename(f)), allow_pickle=False)
        if not np.array_equal(R["y"], y):
            raise RuntimeError(f"REAL_DIR lech nhan: {f}")
    # (ten, chi so cua so theo thu tu dong, xac suat CumBN tuong ung)
    V = []
    for vn, idx, src in variants(n, tr, meta["shuffle_seed"]):
        if vn == "order":
            V.append((vn, idx, Pc)); continue
        if R is not None:
            if not np.array_equal(R["idx_" + vn], idx):
                raise RuntimeError(f"idx lech {vn}: {f}")
            V.append((vn, idx, R["P_" + vn].astype(np.float64))); continue
        if src == "order":
            V.append((vn, idx, Pc[idx]))
        elif src == "shuf":
            V.append((vn, idx, Pcs[idx]))
        else:  # o2s: nua dau theo trial (chinh xac), nua sau xap xi bang CumBN xao tron
            V.append((vn, idx, np.concatenate([Pc[idx[:half]], Pcs[idx[half:]]])))
    if R is not None:
        V.append(("shuf0", sperm, Pcs[sperm]))
        for vn, idx in extra_shuffles(n):
            if not np.array_equal(R["idx_" + vn], idx):
                raise RuntimeError(f"idx lech {vn}: {f}")
            V.append((vn, idx, R["P_" + vn].astype(np.float64)))
    for name_v, idx, PcV in V:
        for inp, PV in (("no_tta", Pn[idx]), ("bn_cum", PcV)):
            for flt in FILTS:
                out = FUNCS[flt](PV, **hp[(inp, flt, sid)])
                a, bl, au = metrics(out, y[idx], K)
                rows.append(dict(kind="variant", variant=name_v, input=inp, filter=flt, hp="sel", subject_id=sid,
                                 n=len(idx), acc=round(a, 4), bal=round(bl, 4), auc=round(au, 4)))
                if name_v == "order":
                    for N in (32, 64, 128, 256):
                        a2, b2, _ = metrics(out[:N], y[:N], K)
                        rows.append(dict(kind="prefix", variant=f"prefix{N}", input=inp, filter=flt, hp="sel",
                                         subject_id=sid, n=N, acc=round(a2, 4), bal=round(b2, 4), auc=""))
    if DO_GRID:
        for scen, PV, yy in (("order", Pc, y), ("shuf", Pcs[sperm], y[sperm])):
            for flt in [x for x in FILTS if x != "none"]:
                for g in GRIDS[flt]:
                    a, bl, au = metrics(FUNCS[flt](PV, **g), yy, K)
                    rows.append(dict(kind="grid", variant=scen, input="bn_cum", filter=flt,
                                     hp=json.dumps(g, sort_keys=True), subject_id=sid, n=n,
                                     acc=round(a, 4), bal=round(bl, 4), auc=round(au, 4)))
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong)")
