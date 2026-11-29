"""access_tab_pooled.py -- bai bao (2026-11-26, nhom 2): bang phu luc phan tich theo
nguoi gop cau hinh (ban Viet va ban Anh), khong sua tay. Nguon: results/phase7_nhom2/pooled_person.csv (scripts/analysis/
nhom2_pooled.py). Moi o: chenh lech trung binh [KTC 95% BCa], so nguoi duong/am tren 15; in dam p_Holm < 0,05 trong ho cua dong.
Ra docs/paper_access/{vi,en}/tab_pooled.tex, tu choi ghi de."""
import csv
import os

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTS = {lang: os.path.join(R, f"docs/paper_access/{lang}/tab_pooled.tex") for lang in ("vi", "en")}
for o in OUTS.values():
    if os.path.exists(o):
        raise FileExistsError(o)
P = {(r["dataset"], r["comparison"]): r for r in csv.DictReader(open(os.path.join(R, "results/phase7_nhom2/pooled_person.csv")))}
# (khoa trong CSV, (vi, en) phep so, (vi, en) dang dong, (vi, en) ho)
ROWS = [
    ("H1 order KaPA - BN-Adapt (pred 1)", ("H1: KaPA $-$ BN-Adapt", "H1: KaPA $-$ BN-Adapt"), ("theo trial", "trial-ordered")),
    ("H2 xshuf KaPA - HMM co dinh (pred 1)", ("H2: KaPA $-$ HMM cố định", "H2: KaPA $-$ fixed HMM"), ("không khớp", "mismatch")),
    ("H2 xshuf KaPA - LDS (pred 1)", ("H2: KaPA $-$ LDS", "H2: KaPA $-$ LDS"), ("không khớp", "mismatch")),
    ("H2 xshuf KaPA - OATTA (pred 1)", ("H2: KaPA $-$ OATTA", "H2: KaPA $-$ OATTA"), ("không khớp", "mismatch")),
    ("H3a block2-16 KaPA - OATTA-LLR (pred 1)", ("H3a: KaPA $-$ OATTA-LLR", "H3a: KaPA $-$ OATTA-LLR"), ("khối 2--16", "blocks 2--16")),
    ("H3b trunc8 KaPA - OATTA-LLR (pred 1)", ("H3b: KaPA $-$ OATTA-LLR", "H3b: KaPA $-$ OATTA-LLR"), ("trial ngắn 8", "truncated 8")),
    ("H4 prefix32 KaPA - OATTA-LLR (pred -1)", ("H4: KaPA $-$ OATTA-LLR", "H4: KaPA $-$ OATTA-LLR"), ("32 cửa sổ đầu", "first 32 windows")),
    None,
    ("order KaPA - No-TTA", ("KaPA $-$ Không TN", "KaPA $-$ No-TTA"), ("theo trial", "trial-ordered")),
    ("order CumBN - No-TTA", ("CumBN $-$ Không TN", "CumBN $-$ No-TTA"), ("theo trial", "trial-ordered")),
    ("order KaPA - CumBN", ("KaPA $-$ CumBN", "KaPA $-$ CumBN"), ("theo trial", "trial-ordered")),
    ("mismatch KaPA - No-TTA", ("KaPA $-$ Không TN", "KaPA $-$ No-TTA"), ("không khớp", "mismatch")),
    None,
    ("trialperm KaPA - CumBN", ("KaPA $-$ CumBN", "KaPA $-$ CumBN"), ("hoán vị trial", "trial permutation")),
    ("trialperm KaPA - No-TTA", ("KaPA $-$ Không TN", "KaPA $-$ No-TTA"), ("hoán vị trial", "trial permutation")),
]
TXT = {
    "vi": dict(cap=('Phân tích theo người (Accuracy).\\tabnote{Chênh lệch của mỗi người được lấy trung bình qua các '
                    'cấu hình của cùng bộ dữ liệu (ba mạng và hai phiên 2--3, hoặc ba phiên 1--3 với hoán vị trial) '
                    'rồi kiểm Wilcoxon trên 15 người. Mỗi ô là chênh lệch [khoảng tin cậy 95\\% BCa] và số người có '
                    'chênh lệch dương/âm. In đậm: có ý nghĩa sau Holm trong họ của nhóm dòng ($M = 14$ cho các dự '
                    'đoán xác nhận, 8 cho so với mô hình không thích nghi, 4 cho hoán vị trial). Không TN = mô hình '
                    'không thích nghi. Phân tích này không thuộc các giả thuyết ghi lại trước.}'),
               hd="Phép so & Dạng dòng & SEED & SEED-IV \\\\", dec=lambda s: s.replace(".", "{,}")),
    "en": dict(cap=('Person-level analysis (Accuracy).\\tabnote{The difference of each person is averaged over the '
                    'configurations of the same dataset (three networks and the two sessions 2--3, or the three '
                    'sessions 1--3 for the trial permutation). It is then tested with the Wilcoxon test over the 15 '
                    'people. Each cell gives the difference [95\\% BCa confidence interval] and the number of people '
                    'with a positive/negative difference. Bold: significant after Holm correction within the family '
                    'of the row group ($M = 14$ for the confirmatory predictions, 8 for the comparison with No-TTA, '
                    '4 for the trial permutation). This analysis is not among the hypotheses recorded beforehand.}'),
               hd="Comparison & Stream & SEED & SEED-IV \\\\", dec=lambda s: s),
}


def num(x):
    return f"{float(x):+.3f}".replace("-", "$-$")


for lang, out in OUTS.items():
    T = TXT[lang]
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_pooled.py -- khong sua tay.", "\\begin{table*}[!htbp]",
         "\\caption{" + T["cap"] + "}", "\\label{tab:pooled}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{llcc}", "\\hline", T["hd"], "\\hline"]
    for row in ROWS:
        if row is None:
            L.append("\\hline")
            continue
        key, cmp_, st = row
        cells = []
        for ds in ("SEED", "SEED_IV"):
            r = P[(ds, key)]
            s = T["dec"](f"{num(r['delta'])} [{num(r['bca_lo'])}, {num(r['bca_hi'])}]")
            if lang == "vi":
                s = s.replace(", ", "; ")
            s += f" {r['wins']}/{r['losses']}"
            cells.append(f"\\textbf{{{s}}}" if float(r["p_holm"]) < 0.05 else s)
        i = 0 if lang == "vi" else 1
        L.append(" & ".join([cmp_[i], st[i]] + cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table*}", ""]
    s = "\n".join(L)
    if lang == "en":
        s = "\n".join(x if x.startswith("\\caption") else x.replace("$-$", "\\textminus{}") for x in s.split("\n"))
    open(out, "w", encoding="utf-8").write(s)
print("[SUCCESS]", list(OUTS.values()))
