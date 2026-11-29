"""access_tab_e7.py -- bai bao (2026-11-24): bang phu luc tong hop kiem do vung E7 (ban Viet va ban Anh), khong sua tay.
Nguon: results/phase6_e7/e7_stats.csv (X1-X3), X5/x5_stats.csv, X6/x6_stats.csv. Accuracy, KaPA tru doi thu, cau hinh
SEED/SEED-IV (18 neu khong ghi khac). Cot: khoang chenh lech, so cau hinh duong, so cau hinh co KTC 95% tren 0 / duoi 0,
so co y nghia sau Holm (chi phep so co du doan) va du doan (+, -, khong).
Ra docs/paper_access/{vi,en}/tab_e7.tex, tu choi ghi de."""
import csv
import os

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTS = {lang: os.path.join(R, f"docs/paper_access/{lang}/tab_e7.tex") for lang in ("vi", "en")}
for o in OUTS.values():
    if os.path.exists(o):
        raise FileExistsError(o)
S = [r for r in csv.DictReader(open(os.path.join(R, "results/phase6_e7/e7_stats.csv"))) if r["metric"] == "acc" and r["delta"] != ""]
X5 = list(csv.DictReader(open(os.path.join(R, "results/phase6_e7/X5/x5_stats.csv"))))
X6 = list(csv.DictReader(open(os.path.join(R, "results/phase6_e7/X6/x6_stats.csv"))))


def summ(Q, holm=True):
    d = [float(r["delta"]) for r in Q]
    h = f"{sum(float(r['p_holm']) < 0.05 for r in Q)}" if holm and Q and Q[0].get("p_holm") not in ("", None) else "--"
    return (min(d), max(d), sum(x > 0 for x in d), len(d), sum(float(r["ci_lo"]) > 0 for r in Q), sum(float(r["ci_hi"]) < 0 for r in Q), h)


def e7(exp, st, a, b, pred, cfgf):
    seen = {}
    for r in S:
        if r["exp"] == exp and r["stream"] == st and r["a"] == a and r["b"] == b and r["pred"] == pred and cfgf(r["cfg"]):
            seen.setdefault(r["cfg"], r)
    return list(seen.values())


SEEDS = lambda c: c.startswith("SEED")
SIV = lambda c: c.startswith("SEED_IV")
SEED = lambda c: c.startswith("SEED_s")
K = "kapa_momd_n32"
ROWS = [  # (khoi, (vi, en) phep so, (vi, en) dong, du doan, ham lay hang, co Holm)
    ("X6", ("KaPA $-$ Không TN, SEED", "KaPA $-$ No-TTA, SEED"), ("hoán vị trial", "trial permutation"), "+",
     lambda: [r for r in X6 if r["comparison"] == "KaPA - No-TTA" and SEED(r["cfg"])], True),
    ("X6", ("KaPA $-$ Không TN, SEED-IV", "KaPA $-$ No-TTA, SEED-IV"), ("hoán vị trial", "trial permutation"), "+",
     lambda: [r for r in X6 if r["comparison"] == "KaPA - No-TTA" and SIV(r["cfg"])], True),
    ("X6", ("KaPA $-$ CumBN", "KaPA $-$ CumBN"), ("hoán vị trial", "trial permutation"), "+",
     lambda: [r for r in X6 if r["comparison"] == "KaPA - CumBN"], True),
    ("X6", ("KaPA $-$ HMM cố định", "KaPA $-$ fixed HMM"), ("hoán vị trial", "trial permutation"), "0",
     lambda: [r for r in X6 if r["comparison"] == "KaPA - HMM co dinh"], False),
    ("X6", ("KaPA $-$ OATTA-LLR", "KaPA $-$ OATTA-LLR"), ("hoán vị trial", "trial permutation"), "0",
     lambda: [r for r in X6 if r["comparison"] == "KaPA - OATTA-LLR"], False),
]
for st, (vi, en) in (("order", ("theo trial", "trial-ordered")), ("xorder", ("không khớp ngược", "reverse mismatch")),
                     ("shuf", ("xáo trộn", "shuffled")), ("xshuf", ("không khớp", "mismatch")),
                     ("blocks", ("khối 2--16", "blocks 2--16")), ("trunc8", ("trial ngắn 8", "truncated 8")),
                     ("o2s", ("đổi dạng giữa chừng", "switching"))):
    ROWS.append(("X2", ("KaPA $-$ BMA-HMM", "KaPA $-$ BMA-HMM"), (vi, en), "0", (lambda st=st: e7("X2", st, K, "hmm_bma", "0", SEEDS)), False))
ROWS.append(("X2", ("KaPA $-$ BMA-HMM, SEED-IV", "KaPA $-$ BMA-HMM, SEED-IV"), ("32 cửa sổ đầu", "first 32 windows"), "$-$",
             lambda: e7("X2", "prefix32", K, "hmm_bma", "-1", SIV), True))
for b, (vi, en), pred in (("none", ("CumBN", "CumBN"), "1"), ("lds", ("LDS", "LDS"), "1"), ("sticky", ("HMM cố định", "fixed HMM"), "1"),
                          ("oatta", ("OATTA", "OATTA"), "1"), ("oatta_llr", ("OATTA-LLR", "OATTA-LLR"), "0"),
                          ("hmm_bma", ("BMA-HMM", "BMA-HMM"), "0")):
    ROWS.append(("X1", (f"KaPA $-$ {vi}", f"KaPA $-$ {en}"), ("không khớp ngược", "reverse mismatch"), "+" if pred == "1" else "0",
                 (lambda b=b, pred=pred: e7("X1", "xorder", K, b, pred, SEEDS)), pred == "1"))
for ab, st, (vi, en), (dv, de), pred, f in (
        ("kapa_abl_noc", "xshuf", ("mức ngẫu nhiên đều cố định", "fixed uniform chance level"), ("không khớp", "mismatch"), "1", SEEDS),
        ("kapa_abl_noz", "shuf", ("không điều chuẩn theo nhiễu", "no noise regularization"), ("xáo trộn", "shuffled"), "0", SEEDS),
        ("kapa_abl_nopr", "prefix32", ("không tiên nghiệm", "no prior"), ("32 cửa sổ đầu", "first 32 windows"), "1", SEEDS),
        ("kapa_abl_k1", "order", ("kappa trễ một", "lag-1 kappa"), ("theo trial", "trial-ordered"), "0", SEEDS),
        ("kapa_abl_k1", "order", ("kappa trễ một, SEED-IV E", "lag-1 kappa, SEED-IV E"), ("theo trial", "trial-ordered"), "1",
         lambda c: SIV(c) and "eegnet" in c)):
    ROWS.append(("X3", (f"KaPA $-$ {vi}", f"KaPA $-$ {en}"), (dv, de), "+" if pred == "1" else "0",
                 (lambda ab=ab, st=st, pred=pred, f=f: e7("X3", st, K, ab, pred, f)), pred == "1"))
for B in (8, 16, 64):
    for c, (vi, en) in (("KaPA - CumBN", ("KaPA $-$ CumBN", "KaPA $-$ CumBN")), ("KaPA - No-TTA", ("KaPA $-$ Không TN", "KaPA $-$ No-TTA"))):
        ROWS.append(("X5", (f"{vi}, B = {B}", f"{en}, B = {B}"), ("theo trial, phiên 1", "trial-ordered, session 1"), "+",
                     (lambda B=B, c=c: [r for r in X5 if int(r["B"]) == B and r["comparison"] == c]), True))
NAMES = {"vi": {"X6": "Hoán vị trial", "X2": "BMA-HMM", "X1": "Không khớp ngược", "X3": "Cắt bỏ", "X5": "Cỡ batch"},
         "en": {"X6": "Trial permutation", "X2": "BMA-HMM", "X1": "Reverse mismatch", "X3": "Ablations", "X5": "Batch size"}}
TXT = {
    "vi": dict(cap=('Kiểm độ vững (Accuracy, KaPA trừ đối thủ).\\tabnote{Cấu hình SEED/SEED-IV của ba phiên nếu '
                    'không ghi khác. Chênh lệch là khoảng từ nhỏ nhất đến lớn nhất qua các cấu hình. Dương là số '
                    'cấu hình có chênh lệch trung bình lớn hơn 0, chưa xét ý nghĩa thống kê. Ở cột Dự đoán, '
                    "``không'' nghĩa là không có dự đoán chiều ghi trước, còn $\\approx$0 là dự đoán chênh lệch gần "
                    '0. Cột KTC là số cấu hình có khoảng tin cậy 95\\% nằm trên 0 / dưới 0. Holm là số cấu hình có ý '
                    'nghĩa sau Holm trong họ của thí nghiệm, chỉ với phép so có dự đoán ghi lại trước. Độ nhạy theo '
                    'hằng số ở Mục~\\ref{sec:res_robust}. Không TN = mô hình không thích nghi. E = EEGNet.}'),
               hd="Thí nghiệm & Phép so & Dạng dòng & Dự đoán & Chênh lệch & Dương & KTC & Holm \\\\", dec=lambda s: s.replace(".", "{,}")),
    "en": dict(cap=('Robustness checks (Accuracy, KaPA minus competitor).\\tabnote{SEED/SEED-IV configurations of '
                    'the three sessions unless stated otherwise. Difference is the range from the smallest to the '
                    'largest value over configurations. Positive is the number of configurations with a mean '
                    "difference above 0, regardless of significance. In the Prediction column, ``none'' means that "
                    'no direction was recorded beforehand and $\\approx$0 means that a difference near 0 was '
                    'predicted. Column CI gives the number of configurations whose 95\\% confidence interval lies '
                    'above 0 / below 0. Holm is the number of configurations significant after Holm correction '
                    'within the family of the experiment, only for comparisons with predictions recorded '
                    'beforehand. The sensitivity to the constants is in Section~\\ref{sec:res_robust}. E = EEGNet.}'),
               hd="Experiment & Comparison & Stream & Prediction & Difference & Positive & CI & Holm \\\\", dec=lambda s: s),
}
for lang, out in OUTS.items():
    T = TXT[lang]
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_e7.py -- khong sua tay.", "\\begin{table*}[!htbp]", "\\caption{" + T["cap"] + "}",
         "\\label{tab:e7}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lllcrccc}", "\\hline", T["hd"], "\\hline"]
    prev = None
    for exp, (cv, ce), (sv, se), pred, fn, holm in ROWS:
        Q = fn()
        assert Q, (exp, cv, sv)
        lo, hi, pos, n, cp, cn, h = summ(Q, holm)
        rng = (f"{lo:+.3f}".replace("-", "\\textminus{}") + " .. " + f"{hi:+.3f}".replace("-", "\\textminus{}"))
        if exp != prev and prev is not None:
            L.append("\\hline")
        prev = exp
        L.append(" & ".join([NAMES[lang][exp], cv if lang == "vi" else ce, sv if lang == "vi" else se, (("không" if lang == "vi" else "none") if pred == "0" else pred),
                             T["dec"](rng), f"{pos}/{n}", f"{cp}/{cn}", h]) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table*}", ""]
    open(out, "w", encoding="utf-8").write("\n".join(L))
print("[SUCCESS]", list(OUTS.values()))
