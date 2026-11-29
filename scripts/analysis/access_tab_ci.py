"""access_tab_ci.py -- bai bao (2026-11-22):
sinh hai bang phu luc (ban Viet va ban Anh), khong sua tay:
  tab_ci_s1.tex   phien 1, Accuracy, 17 doi thu cua ho Holm chinh (m = 272) va ho khong khop (m = 136):
                  theo moi doi thu, qua 6 cau hinh SEED/SEED-IV: khoang chenh lech, so cau hinh co KTC 95% > 0 / < 0,
                  so co y nghia sau Holm, trung vi r hang hai chuoi, khoang so nguoi KaPA cao hon (tren 15).
                  Nguon: results/phase3/holm_main_v4_ci.csv (order), holm_mismatch_v3_ci.csv.
  tab_notta.tex   phien 2-3, Accuracy: KaPA - No-TTA, CumBN - No-TTA, KaPA - CumBN (dong theo trial) va KaPA - No-TTA
                  (khong khop), chenh lech [KTC 95%], in dam p_Holm < 0,05 (m = 48). Nguon: results/phase5_e6/vs_notta.csv.
Ra docs/paper_access/{vi,en}/, tu choi ghi de.
"""
import csv
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTS = {lang: os.path.join(ROOT, f"docs/paper_access/{lang}") for lang in ("vi", "en")}
for lang, d in OUTS.items():
    for f in ("tab_ci_s1.tex", "tab_notta.tex"):
        if os.path.exists(os.path.join(d, f)):
            raise FileExistsError(os.path.join(d, f))

NAMES = {  # ten trong CSV -> (vi, en)
    "No-TTA": ("Không thích nghi", "No-TTA"), "BN-Adapt": ("BN-Adapt", "BN-Adapt"), "RoTTA": ("RoTTA", "RoTTA"),
    "NOTE": ("NOTE", "NOTE"), "NOTE+IABN": ("NOTE+IABN", "NOTE+IABN"), "UnMix-TNS": ("UnMix-TNS", "UnMix-TNS"),
    "CumBN": ("CumBN", "CumBN"), "CumBN+sticky": ("CumBN + HMM cố định", "CumBN + fixed HMM"),
    "CumBN+LDS": ("CumBN + LDS", "CumBN + LDS"), "CumBN+LDS-RTS(offline)": ("CumBN + LDS-RTS (không nhân quả)", "CumBN + LDS-RTS (non-causal)"),
    "CumBN+OATTA": ("CumBN + OATTA", "CumBN + OATTA"), "CumBN+OATTA-LLR": ("CumBN + OATTA-LLR", "CumBN + OATTA-LLR"),
    "CumBN+KaPA-cu": ("CumBN + biến thể khuếch đại", "CumBN + amplified variant"),
    "No-TTA+LDS": ("Không thích nghi + LDS", "No-TTA + LDS"), "No-TTA+OATTA": ("Không thích nghi + OATTA", "No-TTA + OATTA"),
    "No-TTA+OATTA-LLR": ("Không thích nghi + OATTA-LLR", "No-TTA + OATTA-LLR"),
    "No-TTA+KaPA-cu": ("Không thích nghi + biến thể khuếch đại", "No-TTA + amplified variant"),
}
ORDER = list(NAMES)


def fmt(x, lang, nd=3, sign=True):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    s = s.replace("-", "$-$")
    return s.replace(".", "{,}") if lang == "vi" else s


def load(f, scen):
    R = [r for r in csv.DictReader(open(os.path.join(ROOT, f))) if r["metric"] == "acc" and r["scenario"] == scen
         and r["dataset"] in ("SEED_s1", "SEED_IV_s1")]
    assert {int(r["m_family"]) for r in R} <= {272, 136}, {r["m_family"] for r in R}
    return R


Rm = load("results/phase3/holm_main_v4_ci.csv", "order")
Rx = load("results/phase3/holm_mismatch_v3_ci.csv", "xshuf") or load("results/phase3/holm_mismatch_v3_ci.csv", "shuf")
comps = sorted({r["comparator"] for r in Rm}, key=lambda c: ORDER.index(c))
assert len(comps) == 17, comps


def summ(R, c, lang):
    Q = [r for r in R if r["comparator"] == c]
    if not Q:
        return ["--"] * 5
    assert len(Q) == 6, (c, len(Q))
    d = [float(r["delta"]) for r in Q]
    return [fmt(min(d), lang) + "; " + fmt(max(d), lang) if lang == "vi" else fmt(min(d), lang) + ", " + fmt(max(d), lang),
            f"{sum(float(r['ci_lo']) > 0 for r in Q)}/{sum(float(r['ci_hi']) < 0 for r in Q)}",
            f"{sum(int(r['sig_holm05']) for r in Q)}",
            fmt(float(np.median([float(r['r_rb']) for r in Q])), lang, 2),
            f"{min(int(r['wins']) for r in Q)}--{max(int(r['wins']) for r in Q)}"]


TXT = {
    "vi": dict(
        cap1=('Tóm tắt các phép so của phiên 1 qua sáu cấu hình SEED/SEED-IV (Accuracy).\\tabnote{Các hàng là '
              'KaPA trừ từng đối thủ trong họ Holm chính (dòng theo thứ tự trial, $M = 272$) và họ không khớp '
              '($M = 136$). Cột KTC là số cấu hình có khoảng tin cậy bootstrap phân vị 95\\% nằm trên 0 / dưới '
              '0. Holm là số cấu hình có ý nghĩa sau Holm. $r$ là trung vị hệ số tương quan hạng hai chuỗi. '
              'Cột cuối là số người (trên 15) có KaPA cao hơn, thấp nhất đến cao nhất qua cấu hình.}'),
        hd1=" & \\multicolumn{5}{c}{Dòng theo thứ tự trial} & \\multicolumn{5}{c}{Không khớp} \\\\",
        hd2="Đối thủ & khoảng & KTC & Holm & $r$ & thắng & khoảng & KTC & Holm & $r$ & thắng \\\\",
        cap2=('Phân tích bổ sung trên phiên 2--3 (Accuracy).\\tabnote{Phân tích này không thuộc các dự đoán '
              'ghi lại trước. Mỗi ô là chênh lệch [khoảng tin cậy bootstrap phân vị 95\\%]. In đậm: có ý nghĩa '
              'sau Holm ($M = 48$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}'),
        hd3=" & \\multicolumn{3}{c}{Dòng theo thứ tự trial} & Không khớp \\\\",
        hd4="Cấu hình & KaPA $-$ Không TN & CumBN $-$ Không TN & KaPA $-$ CumBN & KaPA $-$ Không TN \\\\",
        cfg="{ds}, phiên {s}, {b}"),
    "en": dict(
        cap1=('Summary of the session-1 comparisons over the six SEED/SEED-IV configurations '
              '(Accuracy).\\tabnote{The rows give KaPA minus each competitor of the main Holm family '
              '(trial-ordered stream, $M = 272$) and of the mismatch family ($M = 136$). Column CI gives the '
              'number of configurations whose 95\\% percentile bootstrap confidence interval lies above 0 / '
              'below 0. Holm is the number of configurations significant after Holm correction. $r$ is the '
              'median rank-biserial correlation. The last column is the number of people (of 15) for whom '
              'KaPA is higher, lowest to highest over configurations.}'),
        hd1=" & \\multicolumn{5}{c}{Trial-ordered stream} & \\multicolumn{5}{c}{Mismatch} \\\\",
        hd2="Competitor & range & CI & Holm & $r$ & wins & range & CI & Holm & $r$ & wins \\\\",
        cap2=('Supplementary analysis on sessions 2--3 (Accuracy).\\tabnote{This analysis is not part of the '
              'predictions recorded beforehand. Each cell gives the difference [95\\% percentile bootstrap '
              'confidence interval]. Bold: significant after Holm correction ($M = 48$). E = EEGNet, D = '
              'DeepConvNet, S = ShallowConvNet.}'),
        hd3=" & \\multicolumn{3}{c}{Trial-ordered stream} & Mismatch \\\\",
        hd4="Configuration & KaPA $-$ No-TTA & CumBN $-$ No-TTA & KaPA $-$ CumBN & KaPA $-$ No-TTA \\\\",
        cfg="{ds}, session {s}, {b}"),
}
N = list(csv.DictReader(open(os.path.join(ROOT, "results/phase5_e6/vs_notta.csv"))))
N = [r for r in N if r["metric"] == "acc"]
COLS = [("order", "KaPA - No-TTA"), ("order", "CumBN - No-TTA"), ("order", "KaPA - CumBN"), ("mismatch", "KaPA - No-TTA")]
BB = {"eegnet": "E", "deepconvnet": "D", "shallowconvnet": "S"}
for lang, d in OUTS.items():
    T = TXT[lang]
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_ci.py -- khong sua tay.", "\\begin{table*}[!htbp]",
         "\\caption{" + T["cap1"] + "}", "\\label{tab:ci_s1}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{lrcccc|rcccc}", "\\hline", T["hd1"], T["hd2"], "\\hline"]
    for c in comps:
        L.append(NAMES[c][0 if lang == "vi" else 1] + " & " + " & ".join(summ(Rm, c, lang) + summ(Rx, c, lang)) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table*}", ""]
    if lang == "en":
        L = [x.replace("$-$", "\\textminus{}") if not x.startswith(("\\caption", "Configuration", "Competitor")) else x for x in L]
    open(os.path.join(d, "tab_ci_s1.tex"), "w", encoding="utf-8").write("\n".join(L))
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_ci.py -- khong sua tay.", "\\begin{table*}[!htbp]",
         "\\caption{" + T["cap2"] + "}", "\\label{tab:notta}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{lcccc}", "\\hline", T["hd3"], T["hd4"], "\\hline"]
    for ds in ("SEED", "SEED_IV"):
        for s in (2, 3):
            for b in ("eegnet", "deepconvnet", "shallowconvnet"):
                cells = []
                for sc, cmp in COLS:
                    r = [x for x in N if x["dataset"] == ds and int(x["session"]) == s and x["backbone"] == b
                         and x["scenario"] == sc and x["comparison"] == cmp]
                    assert len(r) == 1
                    r = r[0]
                    v = fmt(float(r["delta"]), lang)
                    if float(r["p_holm"]) < 0.05:
                        v = "\\textbf{" + v + "}"
                    sep = "; " if lang == "vi" else ", "
                    cells.append(v + " [" + fmt(float(r["ci_lo"]), lang) + sep + fmt(float(r["ci_hi"]), lang) + "]")
                name = T["cfg"].format(ds="SEED" if ds == "SEED" else "SEED-IV", s=s, b=BB[b])
                L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table*}", ""]
    if lang == "en":
        L = [x.replace("$-$", "\\textminus{}") if not x.startswith(("\\caption", "Configuration")) else x for x in L]
    open(os.path.join(d, "tab_notta.tex"), "w", encoding="utf-8").write("\n".join(L))
print("[SUCCESS]", OUTS)
