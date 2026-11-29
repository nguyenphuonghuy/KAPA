"""b5_build_dumps.py -- B5 (2026-11-28): dung thu muc dump chuyen phien.

Moi thu muc ra <OUT>/<DS>_s1to<S>_<bb>_seed<X>/ chi gom symlink:
  fold*_test_*.npz  -> dump chuyen phien (checkpoint phien 1, du lieu phien S cua nguoi kiem thu), tu B5_TEST
  fold*_val_*.npz   -> dump phien 1 da dung cho bai (results/phase2_dump/<DS>_s1_<bb>_seed<X>), tu REF
  valcheck.csv      -> cua dump chuyen phien
Sieu tham so vi vay duoc chon dung tren cac dong kiem dinh phien 1 (khong dung nhan nao cua phien dich).
Kiem cho MOI fold: test_sid, val_sids, train_sids trong valcheck.csv cua hai nguon trung nhau; tap fold va tap nguoi
kiem dinh trong ten tep npz trung valcheck. Lech la dung, khong tao gi. Tu choi ghi de thu muc ra da co.

  python3 scripts/b5_build_dumps.py            (bien moi truong B5_TEST, REF, OUT; mac dinh duoi day)
Chi thu vien chuan (chay tren login node).
"""
import csv
import glob
import os
import re
import sys

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B5_TEST = os.environ.get("B5_TEST", os.path.join(P, "results", "b5_xsess", "dump_test"))
REF = os.environ.get("REF", os.path.join(P, "results", "phase2_dump"))
OUT = os.environ.get("OUT", os.path.join(P, "results", "b5_xsess", "dump"))
DS_LIST, SESS, BBS, SEEDS = ("SEED", "SEED_IV"), (2, 3), ("eegnet", "deepconvnet", "shallowconvnet"), range(2025, 2030)
N_FOLD = 15
NPZ = re.compile(r"fold(\d+)_(test|val)_(\d+)\.npz$")


def valcheck(d):
    f = os.path.join(d, "valcheck.csv")
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    return {int(r["fold"]): (r["test_sid"], r["val_sids"], r["train_sids"]) for r in csv.DictReader(open(f))}


def npz(d, role):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"fold*_{role}_*.npz"))):
        m = NPZ.search(os.path.basename(f))
        out.setdefault(int(m.group(1)), []).append((m.group(3), f))
    return out


plan, errs = [], []
for ds in DS_LIST:
    for s in SESS:
        for bb in BBS:
            for x in SEEDS:
                name = f"{ds}_s1to{s}_{bb}_seed{x}"
                src, ref, dst = os.path.join(B5_TEST, name), os.path.join(REF, f"{ds}_s1_{bb}_seed{x}"), os.path.join(OUT, name)
                if not os.path.isdir(src):
                    errs.append(f"thieu dump chuyen phien {src}")
                    continue
                if not os.path.isdir(ref):
                    errs.append(f"thieu dump phien 1 {ref}")
                    continue
                if os.path.exists(dst):
                    errs.append(f"tu choi ghi de {dst}")
                    continue
                va, vb = valcheck(src), valcheck(ref)
                te, vl, vl_src = npz(src, "test"), npz(ref, "val"), npz(src, "val")
                if vl_src:
                    errs.append(f"{src}: co npz val (can ROLES=test)")
                if sorted(va) != list(range(N_FOLD)) or va != vb:
                    bad = [k for k in range(N_FOLD) if va.get(k) != vb.get(k)]
                    errs.append(f"{name}: valcheck lech o fold {bad}")
                    continue
                if sorted(te) != list(range(N_FOLD)) or sorted(vl) != list(range(N_FOLD)):
                    errs.append(f"{name}: thieu fold (test {sorted(te)}, val {sorted(vl)})")
                    continue
                for k in range(N_FOLD):
                    tsid, vsids, _ = va[k]
                    if [a for a, _ in te[k]] != [tsid]:
                        errs.append(f"{name} fold {k}: npz test {te[k]} != test_sid {tsid}")
                    if sorted(a for a, _ in vl[k]) != sorted(vsids.split(":")):
                        errs.append(f"{name} fold {k}: npz val {[a for a, _ in vl[k]]} != val_sids {vsids}")
                links = [(f, os.path.join(dst, os.path.basename(f))) for k in range(N_FOLD) for _, f in te[k] + vl[k]]
                links.append((os.path.join(src, "valcheck.csv"), os.path.join(dst, "valcheck.csv")))
                plan.append((dst, links))

if errs:
    print("\n".join("LOI: " + e for e in errs))
    sys.exit(1)
for dst, links in plan:
    os.makedirs(dst)
    for a, b in links:
        os.symlink(a, b)
print(f"[SUCCESS] {len(plan)} thu muc -> {OUT} (moi thu muc {N_FOLD} test + val phien 1 + valcheck)")
