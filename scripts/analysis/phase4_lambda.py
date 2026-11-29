"""phase4_lambda.py -- chan doan (2026-11-19): do ben uoc luong lambda_j cua KaPA (kapa_momd_n32) tren NGUOI KIEM THU.
Kiem he qua cua gia dinh o Muc Phuong phap: tren dong xao tron lambda phai ve gan 0. KHONG chon gi moi: dung sieu tham so
da chon o kich ban 'order' (cot hp trong results/phase2/filters_kapad), ap len (a) dong theo trial P_bn_cum va (b) dong
xao tron P_bn_cum_shuf[perm] (giong phase3_mismatch). Output moi nguoi: lambda trung binh ca dong va nua sau dong.
Bien moi truong: DUMP_ROOT, HP_DIR, OUT_CSV. Chi numpy."""
import csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import f_kapa_momb  # noqa: E402

DUMP_ROOT, HP_DIR, OUT_CSV = os.environ["DUMP_ROOT"], os.environ["HP_DIR"], os.environ["OUT_CSV"]
if os.path.exists(OUT_CSV):
    raise FileExistsError(OUT_CSV)
rows = []
for d in sorted(glob.glob(os.path.join(DUMP_ROOT, "*_seed20*"))):
    name = os.path.basename(d)
    hp = {r["subject_id"]: json.loads(r["hp"]) for r in csv.DictReader(open(os.path.join(HP_DIR, f"{name}_filters.csv")))
          if r["scenario"] == "order" and r["input"] == "bn_cum" and r["filter"] == "kapa_momd_n32"}
    for f in sorted(glob.glob(os.path.join(d, "fold*_*.npz"))):
        z = np.load(f, allow_pickle=False); meta = json.loads(str(z["meta"]))
        if meta["role"] != "test":
            continue
        sid = meta["subject_id"]; n = len(z["y"])
        perm = np.random.RandomState(meta["shuffle_seed"]).permutation(n)
        for stream, Q in (("order", z["P_bn_cum"]), ("xshuf", z["P_bn_cum_shuf"][perm])):
            _, lam = f_kapa_momb(Q.astype(np.float64), return_lam=True, **hp[sid])
            rows.append(dict(dump=name, subject_id=sid, stream=stream, lam_mean=round(float(lam.mean()), 4),
                             lam_2nd_half=round(float(lam[n // 2:].mean()), 4), lam_first64=round(float(lam[:64].mean()), 4)))
with open(OUT_CSV, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"[SUCCESS] {OUT_CSV} ({len(rows)} dong)")
