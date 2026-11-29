"""[EN] Ban nhan tieng Anh cua paper_v2_figs.py (sinh tu dong 2026-11-22, cung du lieu, chi doi nhan).
paper_v2_figs.py -- Hinh 2 va Hinh 3 cho paper_v2 (2026-11-19) tu PROBE_DIR (mac dinh results/phase4/probe_real: BN tich luy chay that
tren tung bien the; nguoi kiem thu, dau vao bn_cum,
sieu tham so chon o kich ban order). Don vi: nguoi (trung binh qua seed); CI 95% bootstrap theo nguoi (2000 lan, seed 0).
Hinh 2: chenh Acc KaPA - OATTA-LLR theo dang dong (khoi b cua so, trial cat con L cua so, dong goc), SEED va SEED-IV,
moi mang mot duong. Hinh 3: Acc tren N cua so dau dong theo trial cho 4 bo loc, trung binh qua 3 mang.
Mau: bang mau phan loai co dinh (4 o dau, theo thu tu co dinh), them dang diem/net de khong chi dua vao mau.
Bien moi truong: OUT_DIR (tu choi ghi de tru khi FORCE=1), PROBE_DIR."""
import csv, glob, os, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
                     "xtick.color": "#555555", "ytick.color": "#555555"})
OUT = os.environ["OUT_DIR"]; os.makedirs(OUT, exist_ok=True)
for n in ("fig_persist.pdf", "fig_warmup.pdf"):
    if os.path.exists(os.path.join(OUT, n)) and os.environ.get("FORCE") != "1":
        raise FileExistsError(n)
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
VALL = {"block1", "block2", "block4", "block8", "block16", "block64", "order", "trunc4", "trunc8", "trunc16"}
D = defaultdict(lambda: defaultdict(dict))  # (ds, bb, variant, filter) -> sid -> {seed: acc}
PROBE_DIR = os.environ.get("PROBE_DIR", "results/phase4/probe_real")
for f in glob.glob(os.path.join(PROBE_DIR, "*_probe.csv")):
    m = re.match(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)", os.path.basename(f))
    for r in csv.DictReader(open(f)):
        if r["input"] == "bn_cum" and (r["kind"] == "prefix" or r["variant"] in VALL):
            D[(m.group(1), m.group(2), r["variant"], r["filter"])][r["subject_id"]][m.group(3)] = float(r["acc"])
subj = lambda k: {s: np.mean(list(v.values())) for s, v in D[k].items()}
rng = np.random.default_rng(0)
def boot(x):
    x = np.asarray(x); b = rng.choice(x, (2000, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
BB = [("eegnet", "EEGNet", "o", "-"), ("deepconvnet", "DeepConvNet", "s", "--"), ("shallowconvnet", "ShallowConvNet", "^", ":")]
DS = [("SEED_s1", "SEED"), ("SEED_IV_s1", "SEED-IV")]

# Hinh 2
VB = ["block1", "block2", "block4", "block8", "block16", "block64", "order"]; LB = ["1", "2", "4", "8", "16", "64", "trial"]
VT = ["trunc4", "trunc8", "trunc16", "order"]; LT = ["4", "8", "16", "full"]
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.2), sharey="row", gridspec_kw={"width_ratios": [7, 4]})
for i, (ds, dname) in enumerate(DS):
    for j, (V, Lb, xl) in enumerate(((VB, LB, "block size (consecutive windows)"), (VT, LT, "windows kept per trial"))):
        a = ax[i, j]; a.axhline(0, color="#999999", lw=0.8)
        for k, (bb, bname, mk, ls) in enumerate(BB):
            st = []
            for v in V:
                A, B = subj((ds, bb, v, "kapa_momd_n32")), subj((ds, bb, v, "oatta_llr"))
                st.append(boot([A[s] - B[s] for s in sorted(A)]))
            st = np.array(st); x = np.arange(len(V)) + (k - 1) * 0.08
            a.errorbar(x, st[:, 0], yerr=[st[:, 0] - st[:, 1], st[:, 2] - st[:, 0]], color=COL[k], marker=mk, ms=4,
                       ls=ls, lw=1.2, capsize=0, elinewidth=0.8, label=bname)
        a.set_xticks(range(len(V))); a.set_xticklabels(Lb); a.grid(axis="y", color="#e6e6e6", lw=0.5)
        if i == 1: a.set_xlabel(xl)
        if j == 0: a.set_ylabel(f"{dname}\nAcc KaPA − OATTA-LLR")
ax[0, 0].legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_persist.pdf")); plt.close(fig)

# Hinh 3
NS = [32, 64, 128, 256]; F = [("kapa_momd_n32", "KaPA"), ("oatta_llr", "OATTA-LLR"), ("kapa_lag1_n32", "KaPA without lag 2"), ("none", "unfiltered")]
MK = ["o", "s", "^", "D"]; LS = ["-", "--", "-.", ":"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for i, (ds, dname) in enumerate(DS):
    a = ax[i]
    for k, (flt, fname) in enumerate(F):
        st = []
        for N in NS + ["all"]:
            v = f"prefix{N}" if N != "all" else "order"
            per = defaultdict(list)
            for bb, *_ in BB:
                for s, x in subj((ds, bb, v, flt)).items(): per[s].append(x)
            st.append(boot([np.mean(x) for x in per.values()]))
        st = np.array(st); x = np.arange(len(NS) + 1)
        a.errorbar(x, st[:, 0], yerr=[st[:, 0] - st[:, 1], st[:, 2] - st[:, 0]], color=COL[k], marker=MK[k], ms=4,
                   ls=LS[k], lw=1.2, elinewidth=0.8, label=fname)
    a.set_xticks(range(len(NS) + 1)); a.set_xticklabels([str(n) for n in NS] + ["full stream"])
    a.set_xlabel("first windows of the stream"); a.set_title(dname, fontsize=8); a.grid(axis="y", color="#e6e6e6", lw=0.5)
    if i == 0: a.set_ylabel("Accuracy")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, ncol=4, loc="upper center")
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(OUT, "fig_warmup.pdf")); plt.close(fig)
print("[SUCCESS]", OUT)
