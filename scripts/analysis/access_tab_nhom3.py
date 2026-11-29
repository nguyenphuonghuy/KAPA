"""access_tab_nhom3.py -- bai bao (2026-11-27): ba bang phu luc/ket qua cua nhom 3 (ban Viet va ban Anh), khong sua tay.
  tab_nhom3.tex : G1 (BN-Adapt duoi hoan vi trial), G2 (bien the BN), G2-sel (chon dau vao BN tren nguoi kiem dinh), G3 (HMM oracle,
                  EM truc tuyen). Nguon results/phase8_nhom3/G2/g2_stats.csv, G2/g2sel_stats.csv, G3/g3_stats.csv. Cung cot voi tab_e7.
  tab_sim.tex   : G4 mo phong (results/phase8_nhom3/G4/sim_summary.csv), K = 3, n = 3400.
  tab_latency.tex: G5 Pi 4 (results/phase8_nhom3/G5/*.json), trung vi moi tien trinh, trung binh +- do lech chuan qua 7 tien trinh.
Ra docs/paper_access/{vi,en}/, tu choi ghi de."""
import csv
import glob
import json
import os

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
NAMES = ("tab_nhom3.tex", "tab_sim.tex", "tab_latency.tex")
OUTS = {(lang, n): os.path.join(R, f"docs/paper_access/{lang}/{n}") for lang in ("vi", "en") for n in NAMES}
for o in OUTS.values():
    if os.path.exists(o):
        raise FileExistsError(o)
P = os.path.join(R, "results/phase8_nhom3")
G2 = list(csv.DictReader(open(os.path.join(P, "G2/g2_stats.csv"))))
GS = list(csv.DictReader(open(os.path.join(P, "G2/g2sel_stats.csv"))))
G3 = [r for r in csv.DictReader(open(os.path.join(P, "G3/g3_stats.csv"))) if r["metric"] == "acc"]
K = "kapa_momd_n32"
SIV = lambda c: c.startswith("SEED_IV")
SEED = lambda c: c.startswith("SEED_s")
ALL = lambda c: True


def num(x):
    s = f"{x:+.3f}".replace(".", "{,}")
    return s.replace("-", "\\textminus{}")


def summ(Q, holm):
    assert Q, "rong"
    d = [float(r["delta"]) for r in Q]
    h = str(sum(float(r["p_holm"]) < 0.05 for r in Q)) if holm else "--"
    return (min(d), max(d), sum(x > 0 for x in d), len(d), sum(float(r["ci_lo"]) > 0 for r in Q), sum(float(r["ci_hi"]) < 0 for r in Q), h)


def g2(st, a, b, cf, pred=None):
    return [r for r in G2 if r["stream"] == st and r["a"] == a and r["b"] == b and cf(r["cfg"]) and (pred is None or r["pred"] == pred)]


def gs(st, a, b, cf):
    return [r for r in GS if r["stream"] == st and r["a"] == a and r["b"] == b and cf(r["cfg"])]


def g3(st, a, b, cf, pred=None):
    return [r for r in G3 if r["stream"] == st and r["a"] == a and r["b"] == b and cf(r["cfg"]) and (pred is None or r["pred"] == pred)]


ST = {"order": ("theo trial", "trial-ordered"), "tperm": ("hoán vị trial", "trial permutation"), "shuf": ("xáo trộn", "shuffled"),
      "xshuf": ("không khớp", "mismatch"), "xorder": ("không khớp ngược", "reverse mismatch"), "blocks": ("khối 2--16", "blocks 2--16"),
      "trunc8": ("trial ngắn 8", "truncated 8"), "o2s": ("đổi dạng giữa chừng", "switching"),
      "prefix32": ("32 cửa sổ đầu", "first 32 windows")}
CB, BA = "bn_cum/none", "bn_adapt/none"
E5, E2, B1 = "bn_ema05", "bn_ema20", "bn_cum_b1"
IN = {E5: ("EMA 0,05", "EMA 0.05"), E2: ("EMA 0,2", "EMA 0.2"), B1: ("CumBN B=1", "CumBN B=1")}
ROWS = []  # (khoi(vi,en), phep so(vi,en), dong, du doan, hang, holm)
ROWS.append((("BN-Adapt", "BN-Adapt"), ("KaPA $-$ BN-Adapt", "KaPA $-$ BN-Adapt"), "tperm", "+", g2("tperm", f"bn_cum/{K}", BA, ALL), True))
ROWS.append((("BN-Adapt", "BN-Adapt"), ("CumBN $-$ BN-Adapt", "CumBN $-$ BN-Adapt"), "tperm", "không", g2("tperm", CB, BA, ALL), False))
for x in (E5, E2):
    for lab, cf in ((", SEED", SEED), (", SEED-IV", SIV)):
        ROWS.append((("Biến thể BN", "BN variants"), (f"CumBN $-$ {IN[x][0]}{lab}", f"CumBN $-$ {IN[x][1]}{lab}"), "order", "+",
                     g2("order", CB, f"{x}/none", cf, "1"), True))
for x in (E5, E2, B1):
    ROWS.append((("Biến thể BN", "BN variants"), (f"KaPA({IN[x][0]}) $-$ {IN[x][0]}", f"KaPA({IN[x][1]}) $-$ {IN[x][1]}"), "order", "+",
                 g2("order", f"{x}/{K}", f"{x}/none", ALL, "1"), True))
ROWS.append((("Biến thể BN", "BN variants"), ("CumBN B=1 $-$ CumBN", "CumBN B=1 $-$ CumBN"), "order", "$\\approx$0",
             g2("order", f"{B1}/none", CB, ALL), False))
for st in ("shuf", "xshuf"):
    ROWS.append((("Biến thể BN", "BN variants"), ("KaPA(X) $-$ X, ba đầu vào", "KaPA(X) $-$ X, three inputs"), st, "không",
                 sum((g2(st, f"{x}/{K}", f"{x}/none", ALL) for x in (E5, E2, B1)), []), False))
for lab, cf in ((", SEED", SEED), (", SEED-IV", SIV)):
    ROWS.append((("Biến thể BN", "BN variants"), (f"KaPA(EMA 0,05) $-$ KaPA(CumBN){lab}", f"KaPA(EMA 0.05) $-$ KaPA(CumBN){lab}"),
                 "order", "không", g2("order", f"{E5}/{K}", f"bn_cum/{K}", cf), False))
for (a, b, va, en), sts in ((("sel/none", CB, "Chọn $-$ CumBN", "Selected $-$ CumBN"), ("order", "shuf")),
                            (("sel/" + K, "bn_cum/" + K, "KaPA(chọn) $-$ KaPA(CumBN)", "KaPA(sel.) $-$ KaPA(CumBN)"), ("order",)),
                            (("sel/" + K, "sel/none", "KaPA(chọn) $-$ chọn", "KaPA(sel.) $-$ selected"), ("order", "xshuf"))):
    for st in sts:
        cfs = ((", SEED", SEED), (", SEED-IV", SIV)) if a.startswith("sel/") and b in (CB, "bn_cum/" + K) and st == "order" else (("", ALL),)
        for lab, cf in cfs:
            ROWS.append((("Chọn đầu vào BN", "BN input selection"), (va + lab, en + lab), st, "không", gs(st, a, b, cf), False))
ROWS.append((("HMM oracle", "HMM oracle"), ("HMM oracle $-$ KaPA", "HMM oracle $-$ KaPA"), "order", "+",
             g3("order", "hmm_oracle", K, ALL, "1"), True))
ROWS.append((("HMM oracle", "HMM oracle"), ("HMM oracle $-$ HMM cố định", "HMM oracle $-$ fixed HMM"), "order", "không",
             g3("order", "hmm_oracle", "sticky", ALL), False))
ROWS.append((("EM trực tuyến", "Online EM"), ("KaPA $-$ EM trực tuyến", "KaPA $-$ online EM"), "prefix32", "+",
             g3("prefix32", K, "hmm_oem", ALL, "1"), True))
for st in ("order", "shuf", "xshuf", "xorder", "blocks", "trunc8", "o2s"):
    ROWS.append((("EM trực tuyến", "Online EM"), ("KaPA $-$ EM trực tuyến", "KaPA $-$ online EM"), st, "không",
                 g3(st, K, "hmm_oem", ALL), False))
ROWS.append((("EM trực tuyến", "Online EM"), ("EM trực tuyến $-$ CumBN", "online EM $-$ CumBN"), "xshuf", "không",
             g3("xshuf", "hmm_oem", "none", ALL), False))

CAP = {"vi": (('Kiểm bổ sung về đầu vào BN, HMM oracle và EM trực tuyến (Accuracy).\\tabnote{Cấu hình '
               'SEED/SEED-IV của ba phiên. Cột như Bảng~\\ref{tab:e7}. Họ Holm: BN-Adapt $M = 18$, biến thể BN '
               '$M = 90$, HMM oracle và EM trực tuyến $M = 36$. Hàng chọn đầu vào BN chỉ mô tả. EMA $x$ = BN '
               'trung bình trượt động lượng $x$. CumBN B=1 = CumBN cập nhật từng cửa sổ.}')),
       "en": (('Additional checks on the BN input, the HMM oracle, and online EM '
               '(Accuracy).\\tabnote{SEED/SEED-IV configurations of all three sessions. Columns as in '
               'Table~\\ref{tab:e7}. Holm families: BN-Adapt $M = 18$, BN variants $M = 90$, HMM oracle and '
               'online EM $M = 36$. BN input selection rows are descriptive. EMA $x$ = moving-average BN with '
               'momentum $x$. CumBN B=1 = CumBN updated per window.}'))}
HEAD = {"vi": "Thí nghiệm & Phép so & Dạng dòng & Dự đoán & Chênh lệch & Dương & KTC & Holm \\\\",
        "en": "Experiment & Comparison & Stream & Prediction & Difference & Positive & CI & Holm \\\\"}
NO = {"vi": "không", "en": "none"}


def tab_nhom3(lang):
    li = 0 if lang == "vi" else 1
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_nhom3.py -- khong sua tay.", "\\begin{table*}[!htbp]",
         f"\\caption{{{CAP[lang]}}}", "\\label{tab:nhom3}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{lllcrccc}", "\\hline", HEAD[lang], "\\hline"]
    prev = None
    for blk, cmp_, st, pred, Q, holm in ROWS:
        if prev is not None and blk != prev:
            L.append("\\hline")
        prev = blk
        lo, hi, pos, n, cp, cn, h = summ(Q, holm)
        pr = NO[lang] if pred == "không" else pred
        L.append(f"{blk[li]} & {cmp_[li]} & {ST[st][li]} & {pr} & {num(lo)} {{,}}{{,}} {num(hi)} & {pos}/{n} & {cp}/{cn} & {h} \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table*}", ""]
    return "\n".join(L)


# G4
SIM = list(csv.DictReader(open(os.path.join(P, "G4/sim_summary.csv"))))


def sim_row(lam, alpha, phi):
    r = [x for x in SIM if x["K"] == "3" and x["n"] == "3400" and float(x["lam"]) == lam and float(x["alpha"]) == alpha and float(x["phi"]) == phi]
    assert len(r) == 1, (lam, alpha, phi, len(r))
    return r[0]


def f2(x, d=2):
    return f"{float(x):.{d}f}".replace(".", "{,}").replace("-", "\\textminus{}")


def tab_sim(lang):
    cap = {"vi": (('Mô phỏng với độ bền $\\lambda$ và tương quan lỗi $\\phi$ biết trước.\\tabnote{Mỗi dòng có $K = 3$ '
                   'lớp và 3400 cửa sổ, lặp 100 lần. $\\alpha$ đặt độ tách lớp, $\\rho$ đo bằng Monte Carlo. Tỉ số = '
                   'tỉ số hai trễ trên cả dòng, kappa = kappa trễ một, $\\lambda_j$ = trung bình nửa sau của KaPA '
                   '($\\nu = 10$, $\\lambda_0 = 0$). Accuracy của dự đoán gốc, KaPA, bản kappa trễ một và HMM với độ '
                   'bền thật (oracle).}')),
           "en": (('Simulation with known persistence $\\lambda$ and error correlation $\\phi$.\\tabnote{Each stream '
                   'has $K = 3$ classes and 3400 windows, with 100 repetitions. $\\alpha$ sets class separation, '
                   '$\\rho$ is measured by Monte Carlo. Ratio = two-lag ratio over the whole stream, kappa = lag-1 '
                   'kappa, $\\lambda_j$ = second-half mean of KaPA ($\\nu = 10$, $\\lambda_0 = 0$). Accuracy of the '
                   'raw predictions, KaPA, the lag-1 kappa variant and an HMM with the true persistence (oracle).}'))}
    hd = {"vi": "$\\lambda$ & $\\phi$ & $\\alpha$ & $\\rho$ & Tỉ số & Kappa & $\\lambda_j$ & Gốc & KaPA & Kappa & Oracle \\\\",
          "en": "$\\lambda$ & $\\phi$ & $\\alpha$ & $\\rho$ & Ratio & Kappa & $\\lambda_j$ & Raw & KaPA & Kappa & Oracle \\\\"}
    sub = {"vi": " & & & & \\multicolumn{3}{c}{Ước lượng độ bền} & \\multicolumn{4}{c}{Accuracy} \\\\",
           "en": " & & & & \\multicolumn{3}{c}{Persistence estimate} & \\multicolumn{4}{c}{Accuracy} \\\\"}
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_nhom3.py -- khong sua tay.", "\\begin{table}[!htbp]", f"\\caption{{{cap[lang]}}}",
         "\\label{tab:sim}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lllrrrrrrrr}", "\\hline",
         sub[lang], hd[lang], "\\hline"]
    for phi in (0.0, 0.9):
        for lam in (0.0, 0.9, 0.98):
            for alpha in (1.0, 2.0):
                r = sim_row(lam, alpha, phi)
                ratio = "--" if lam == 0 and phi == 0 else f2(r["lam2_batch_mean"])
                L.append(f"{f2(lam, 2 if lam != 0.98 else 2)} & {f2(phi, 1)} & {f2(alpha, 0)} & {f2(r['rho'], 3)} & {ratio} & "
                         f"{f2(r['kap1_batch_mean'])} & {f2(r['lamK_A_mean'])} & {f2(r['acc_none_mean'], 3)} & {f2(r['acc_kapa_A_mean'], 3)} & "
                         f"{f2(r['acc_k1_A_mean'], 3)} & {f2(r['acc_oracle_mean'], 3)} \\\\")
        if phi == 0.0:
            L.append("\\hline")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table}", ""]
    return "\n".join(L)


# G5
LAT = {}
for f in glob.glob(os.path.join(P, "G5/*_run*.json")):
    d = json.load(open(f))
    LAT.setdefault((d["model"], d["threads"]), []).append(d)


def ms(v, d=1):
    a = np.array(v, dtype=float)
    return f"{a.mean():.{d}f}".replace(".", "{,}") + " $\\pm$ " + f"{a.std(ddof=1):.{d}f}".replace(".", "{,}")


def tab_latency(lang):
    cap = {"vi": (('Độ trễ đầu ra trên Raspberry Pi 4.\\tabnote{Độ trễ gồm CumBN, softmax và một bước KaPA (cấu '
                   'hình SEED, dòng tổng hợp, checkpoint thật). Trung vị mỗi tiến trình, trung bình $\\pm$ độ lệch '
                   'chuẩn qua 7 tiến trình. B = 1: ms mỗi cửa sổ (256 cửa sổ). B = 32: ms mỗi batch (16 batch). '
                   'KaPA: $\\mu$s mỗi cửa sổ ở B = 1. Cột B = 32 chưa gồm thời gian chờ đủ batch (trung bình 62~s, '
                   'tối đa 124~s với bước cửa sổ 4~s).}')),
           "en": (('Output latency on the Raspberry Pi 4.\\tabnote{The latency comprises CumBN, softmax, and one '
                   'KaPA step (SEED configuration, synthetic stream, real checkpoint). Median per process, mean '
                   '$\\pm$ standard deviation over 7 processes. B = 1: ms per window (256 windows). B = 32: ms per '
                   'batch (16 batches). KaPA: $\\mu$s per window at B = 1. The B = 32 column excludes the wait to '
                   'fill a batch (62~s on average, 124~s at most with a 4~s window step).}'))}
    hd = {"vi": "Mạng & Luồng & B = 1 (ms) & p95 & B = 32 (ms) & KaPA ($\\mu$s) \\\\",
          "en": "Network & Threads & B = 1 (ms) & p95 & B = 32 (ms) & KaPA ($\\mu$s) \\\\"}
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_nhom3.py -- khong sua tay.", "\\begin{table}[!htbp]", f"\\caption{{{cap[lang]}}}",
         "\\label{tab:latency}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lrrrrr}", "\\hline",
         hd[lang], "\\hline"]
    for m, name in (("eegnet", "EEGNet"), ("deepconvnet", "DeepConvNet"), ("shallowconvnet", "ShallowConvNet")):
        for t in (1, 4):
            runs = LAT[(m, t)]
            assert len(runs) == 7, (m, t, len(runs))
            b1 = [r["results"]["B1"]["total_ms"]["median"] for r in runs]
            p95 = np.mean([r["results"]["B1"]["total_ms"]["p95"] for r in runs])
            b32 = [r["results"]["B32"]["total_ms"]["median"] for r in runs]
            kp = np.mean([r["results"]["B1"]["kapa_ms_per_window"] for r in runs]) * 1000
            L.append(f"{name} & {t} & {ms(b1, 1)} & {p95:.1f} & {ms(b32, 0)} & {kp:.0f} \\\\".replace(".", "{,}").replace("{{,}}", "{,}"))
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table}", ""]
    return "\n".join(L)


for lang in ("vi", "en"):
    for n, fn in (("tab_nhom3.tex", tab_nhom3), ("tab_sim.tex", tab_sim), ("tab_latency.tex", tab_latency)):
        s = fn(lang)
        if lang == "en":
            s = s.replace("{,}", ".")
        open(OUTS[(lang, n)], "w").write(s)
        print("[SAVED]", OUTS[(lang, n)])
