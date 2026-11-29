"""access_fig1_trace.py -- Hinh 1(b) bai bao (2026-11-20): vi du that cua KaPA tren mot nguoi kiem thu SEED.

Cau hinh: SEED phien 1, EEGNet, seed 2025 (chi doc dump va ket qua da co, khong chay mo hinh).
Chon nguoi: xem quy tac trong ma (lambda nua sau dong xao tron bang trung vi trong 15 nguoi). Sieu tham so KaPA = to hop da chon cho nguoi do (cot hp, kich ban order, input bn_cum,
results/phase2/filters_kapad); kich ban khong khop dung cung to hop (da kiem: xshuf trung order tung lan chon).
Hai cot: dong theo trial (P_bn_cum) va dong xao tron (P_bn_cum_shuf[perm], perm = RandomState(0), nhu
phase1_filters.py). Hang tren: dai mau nhan that, du doan CumBN, du doan KaPA. Hang duoi: lambda_j cua KaPA.
Kiem: Accuracy tinh lai tu dump phai khop cot acc trong *_filters.csv (sai lech > 1e-4 -> bao loi).
Ra: docs/paper_access/vi/fig/fig1_trace.pdf (tu choi ghi de tru khi FORCE=1). LANG=vi|en cho nhan.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from temporal_filters import f_kapa_momb  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

LANG = os.environ.get("LANG_FIG", "vi")
OUT = os.environ.get("OUT", "docs/paper_access/vi/fig/fig1_trace.pdf")
if os.path.exists(OUT) and os.environ.get("FORCE") != "1":
    raise FileExistsError(OUT)
DUMP = "results/phase2_dump/SEED_s1_eegnet_seed2025"
CSV = "results/phase2/filters_kapad/SEED_s1_eegnet_seed2025_filters.csv"
MCSV = "results/phase3/mismatch_kapad/SEED_s1_eegnet_seed2025_filters.csv"

R = list(csv.DictReader(open(CSV)))
acc = {}
hp = {}
for r in R:
    if r["scenario"] == "order" and r["input"] == "bn_cum" and r["filter"] in ("none", "kapa_momd_n32"):
        acc[(r["filter"], r["subject_id"])] = float(r["acc"])
        if r["filter"] == "kapa_momd_n32":
            hp[r["subject_id"]] = json.loads(r["hp"])
sids = sorted(hp, key=int)
if len(sids) != 15:
    raise RuntimeError(f"{len(sids)} nguoi")
gain = {s: acc[("kapa_momd_n32", s)] - acc[("none", s)] for s in sids}
# Quy tac chon (2026-11-20): nguoi co lambda trung binh nua sau dong XAO TRON (kich ban khong khop) bang trung vi
# trong 15 nguoi (results/phase4/lambda/lambda_kapad.csv). Ly do: quy tac dau (trung vi muc tang tren dong theo trial)
# chon trung nguoi 2, nguoi co lambda xao tron cao nhat (0,64; 13/15 nguoi <= 0,16), khong dai dien.
LAM = {r["subject_id"]: float(r["lam_2nd_half"]) for r in csv.DictReader(open("results/phase4/lambda/lambda_kapad.csv"))
       if r["dump"] == "SEED_s1_eegnet_seed2025" and r["stream"] == "xshuf"}
if sorted(LAM, key=int) != sids:
    raise RuntimeError("tap nguoi lambda lech")
order = sorted(sids, key=lambda s: (LAM[s], int(s)))
sid = order[len(order) // 2]
print(f"[INFO] nguoi chon: {sid}, lambda xao tron nua sau {LAM[sid]:.3f} (khoang {min(LAM.values()):.2f}..{max(LAM.values()):.2f}); "
      f"muc tang tren dong theo trial {gain[sid]:+.4f} (khoang {min(gain.values()):+.4f}..{max(gain.values()):+.4f})")
xacc = {r["subject_id"]: (float(r["acc"]), json.loads(r["hp"])) for r in csv.DictReader(open(MCSV))
        if r["scenario"] == "xshuf" and r["input"] == "bn_cum_shuf" and r["filter"] == "kapa_momd_n32"}
if xacc[sid][1] != hp[sid]:
    raise RuntimeError("hp xshuf khac order")

f = glob.glob(os.path.join(DUMP, f"fold*_test_{sid}.npz"))
if len(f) != 1:
    raise RuntimeError(f)
z = np.load(f[0], allow_pickle=True)
y = z["y"]
n = len(y)
perm = np.random.RandomState(0).permutation(n)
streams = {"order": (z["P_bn_cum"].astype(np.float64), y), "shuf": (z["P_bn_cum_shuf"].astype(np.float64)[perm], y[perm])}
res = {}
for k, (Q, yy) in streams.items():
    P, lam = f_kapa_momb(Q, **hp[sid], return_lam=True)
    res[k] = dict(y=yy, cum=Q.argmax(1), kapa=P.argmax(1), lam=np.asarray(lam))
    res[k]["acc_cum"] = float((res[k]["cum"] == yy).mean())
    res[k]["acc_kapa"] = float((res[k]["kapa"] == yy).mean())
# kiem khop voi ket qua da cong bo
chk = [(res["order"]["acc_kapa"], acc[("kapa_momd_n32", sid)]), (res["order"]["acc_cum"], acc[("none", sid)]),
       (res["shuf"]["acc_kapa"], xacc[sid][0])]
for a, b in chk:
    if abs(a - b) > 1e-4:
        raise RuntimeError(f"Accuracy tinh lai {a:.4f} != CSV {b:.4f}")
print("[INFO] Accuracy tinh lai khop CSV:", [f"{a:.4f}" for a, _ in chk])

T = {"vi": dict(cols=("Dòng theo thứ tự trial", "Dòng xáo trộn (tham số chọn trên dòng theo trial)"),
                rows=("Nhãn thật", "CumBN", "KaPA"), lam="Độ bền ước lượng $\\lambda_j$", x="Cửa sổ (4 giây)",
                cls=("âm", "trung tính", "dương")),
     "en": dict(cols=("Trial-ordered stream", "Shuffled stream (parameters selected on trial-ordered stream)"),
                rows=("True label", "CumBN", "KaPA"), lam="Estimated persistence $\\lambda_j$", x="Window (4 s)",
                cls=("negative", "neutral", "positive"))}[LANG]
fmt = (lambda v: f"{v:.2f}".replace(".", ",")) if LANG == "vi" else (lambda v: f"{v:.2f}")
COL = ["#2a78d6", "#eda100", "#1baf7a"]  # bang mau phan loai da kiem (dataviz palette, slot 1, 4, 3)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.6})
fig, ax = plt.subplots(2, 2, figsize=(7.16, 2.9), gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.45, wspace=0.08),
                       sharex="col")
cmap = ListedColormap(COL)
for c, k in enumerate(("order", "shuf")):
    d = res[k]
    a = ax[0, c]
    a.imshow(np.vstack([d["y"], d["cum"], d["kapa"]]), aspect="auto", cmap=cmap, vmin=0, vmax=2,
             interpolation="nearest", extent=(0, n, 2.5, -0.5))
    for j in (0.5, 1.5):
        a.axhline(j, color="white", lw=1.5)
    labs = [T["rows"][0], f"{T['rows'][1]} ({fmt(d['acc_cum'])})", f"{T['rows'][2]} ({fmt(d['acc_kapa'])})"]
    a.set_yticks([0, 1, 2]); a.set_yticklabels(labs if c == 0 else [""] * 3)
    if c == 1:
        a.yaxis.tick_right(); a.set_yticks([0, 1, 2]); a.set_yticklabels(labs)
    a.set_title(T["cols"][c], fontsize=8)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    b = ax[1, c]
    b.plot(np.arange(n), d["lam"], color="#52514e", lw=1.0)
    b.set_ylim(0, 1); b.set_xlim(0, n)
    b.set_yticks([0, 0.5, 1]); b.set_yticklabels(["0", fmt(0.5)[:3] if LANG == "vi" else "0.5", "1"])
    if c == 1:
        b.set_yticklabels([])
    b.grid(axis="y", color="#e5e4e0", lw=0.5)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.set_xlabel(T["x"])
ax[1, 0].set_ylabel(T["lam"])
hand = [plt.Rectangle((0, 0), 1, 1, color=COL[i]) for i in range(3)]
fig.legend(hand, T["cls"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
print("[SUCCESS]", OUT, f"nguoi {sid}", {k: (round(v['acc_cum'], 3), round(v['acc_kapa'], 3),
                                          round(float(v['lam'][n // 2:].mean()), 2)) for k, v in res.items()})
