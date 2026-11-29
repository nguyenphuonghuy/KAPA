"""access_tab_sua.py -- bo sung (2026-11-28): hai bang bai chinh, ban Viet va ban Anh, khong sua tay.
  tab_len.tex  : KaPA, OATTA-LLR, BMA-HMM, EM truc tuyen tru CumBN khi khong khop, theo do dai dong
                 (results/phase9_sua/summary/b2_safety.csv; 18 cau hinh SEED/SEED-IV x phien 1-3, trung binh 5 hoan vi).
  tab_comp.tex : KaPA tru tung phuong an thanh phan, theo nguoi (results/phase9_sua/B1stats/b1_person.csv).
Ra docs/paper_access/{vi,en}/, tu choi ghi de. Chi thu vien chuan."""
import csv
import os

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = {(lang, t): os.path.join(R, f"docs/paper_access/{lang}/{t}.tex") for lang in ("vi", "en") for t in ("tab_len", "tab_comp")}
for o in OUT.values():
    if os.path.exists(o):
        raise FileExistsError(o)
B2 = list(csv.DictReader(open(os.path.join(R, "results/phase9_sua/summary/b2_safety.csv"))))
P = list(csv.DictReader(open(os.path.join(R, "results/phase9_sua/B1stats/b1_person.csv"))))


def num(x, lang, sign=True):
    s = f"{abs(x):.3f}"
    if lang == "vi":
        s = s.replace(".", "{,}")
    if x < 0 and round(abs(x), 3) > 0:
        return "\\textminus{}" + s
    return ("+" if sign else "") + s


FL = [("kapa_momd_n32", "KaPA", "KaPA"), ("oatta_llr", "OATTA-LLR", "OATTA-LLR"), ("hmm_bma", "BMA-HMM", "BMA-HMM"),
      ("hmm_oem", "EM trực tuyến", "Online EM")]
NS = ["32", "64", "128", "256", "full"]
TXT = {
    "vi": dict(
        cap_len=('Mức thiệt so với CumBN không lọc theo độ dài dòng khi không khớp (Accuracy).\\tabnote{Mỗi giá '
                 'trị là Accuracy của một bộ lọc trừ CumBN không lọc, tính trên $N$ cửa sổ đầu của dòng xáo '
                 'trộn. Ba khối: trung bình qua 18 cấu hình SEED/SEED-IV của ba phiên, cấu hình thấp nhất và số '
                 'cặp người--cấu hình (trên 270) thấp hơn CumBN quá 0,02. Trung bình qua năm hoán vị. $N$ cửa sổ '
                 'kéo dài $4N$ giây. Phân tích này không thuộc các giả thuyết ghi lại trước.}'),
        full="cả dòng", hN="Bộ lọc",
        cap_comp=('Bản cắt bỏ và phương án thay thế (Accuracy, phân tích theo người).\\tabnote{Chênh lệch là KaPA '
                  'trừ phương án. Với mỗi người, các cấu hình của một bộ dữ liệu được gộp qua ba mạng và ba '
                  'phiên. In đậm: có ý nghĩa sau Holm trong họ gồm hai bộ dữ liệu. Không khớp = chọn trên dòng '
                  'theo trial, kiểm thử trên dòng xáo trộn. Phân tích này không thuộc các giả thuyết ghi lại '
                  'trước.}'),
        hc="Phương án", streams=("Theo trial", "Không khớp", "Khối 4", "Trial ngắn 8", "32 cửa sổ đầu")),
    "en": dict(
        cap_len=('Loss relative to unfiltered CumBN by stream length under mismatch (Accuracy).\\tabnote{Each '
                 'value is the Accuracy of a filter minus unfiltered CumBN over the first $N$ windows of the '
                 'shuffled stream. Three blocks: mean over the 18 SEED/SEED-IV configurations of the three '
                 'sessions, worst configuration, and number of subject--configuration pairs (of 270) more than '
                 '0.02 below CumBN. Averaged over five permutations. $N$ windows last $4N$ seconds. This '
                 'analysis is not among the hypotheses recorded beforehand.}'),
        full="whole", hN="Filter",
        cap_comp=('Ablations and alternatives (Accuracy, person level).\\tabnote{Differences are KaPA minus the '
                  'alternative. For each person, the configurations of one dataset are pooled over three networks '
                  'and three sessions. Bold: significant after Holm correction within the family of the two '
                  'datasets. Mismatch = selected on trial-ordered streams, tested on shuffled streams. This '
                  'analysis is not among the hypotheses recorded beforehand.}'),
        hc="Alternative", streams=("Trial-ordered", "Mismatch", "Blocks 4", "Truncated 8", "First 32")),
}
COMP = [("kapa_abl_noc", "Mức ngẫu nhiên đều cố định", "Fixed uniform chance level"),
        ("kapa_abl_noz", "Không điều chuẩn theo nhiễu", "No noise regularization"),
        ("kapa_abl_nopr", "Không tiên nghiệm", "No prior"),
        ("kapa_abl_k1", "Kappa trễ một", "Lag-1 kappa"),
        ("kapa_lag1_n32", "Bản cắt bỏ trễ hai", "Lag-2 ablation"),
        ("kadapt", "Biến thể khuếch đại", "Amplified variant"),
        ("hmm_oem", "EM trực tuyến", "Online EM")]
ST = ["order", "shuf0", "block4", "trunc8", "prefix32"]

for lang in ("vi", "en"):
    T = TXT[lang]
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_sua.py -- khong sua tay.", "\\begin{table}[!t]",
         f"\\caption{{{T['cap_len']}}}", "\\label{tab:len}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{lccccc}", "\\hline",
         f"{T['hN']} & " + " & ".join(f"$N={n}$" if n != "full" else T["full"] for n in NS) + " \\\\", "\\hline"]
    for bi, (bvi, ben) in enumerate((("Trung bình qua 18 cấu hình", "Mean over 18 configurations"),
                                      ("Cấu hình thấp nhất", "Worst configuration"),
                                      ("Số cặp thấp hơn quá 0,02 (trên 270)", "Pairs more than 0.02 below (of 270)"))):
        L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{bvi if lang == 'vi' else ben}}}}} \\\\")
        for key, vi, en in FL:
            cells = []
            for N in NS:
                q = [r for r in B2 if r["N"] == N and r["filter"] == key]
                if len(q) != 18:
                    raise RuntimeError(f"{key} {N}: {len(q)}")
                d = [float(r["delta_vs_cumbn"]) for r in q]
                cells.append(num(sum(d) / 18, lang) if bi == 0 else num(min(d), lang) if bi == 1
                             else str(sum(int(r['n_below_002']) for r in q)))
            L.append("\\quad " + (vi if lang == "vi" else en) + " & " + " & ".join(cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table}", ""]
    open(OUT[(lang, "tab_len")], "w").write("\n".join(L))

    L = ["% Sinh tu dong boi scripts/analysis/access_tab_sua.py -- khong sua tay.", "\\begin{table*}[!t]",
         f"\\caption{{{T['cap_comp']}}}", "\\label{tab:comp}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{l" + "rr" * len(ST) + "}", "\\hline",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s}}}" for s in T["streams"]) + " \\\\",
         f"{T['hc']} & " + " & ".join(["SEED & SEED-IV"] * len(ST)) + " \\\\", "\\hline"]
    for key, vi, en in COMP:
        cells = []
        for st in ST:
            for ds in ("SEED", "SEED_IV"):
                q = [r for r in P if r["comparator"] == key and r["stream"] == st and r["dataset"] == ds]
                if len(q) != 1:
                    raise RuntimeError(f"{key} {st} {ds}: {len(q)}")
                c = num(float(q[0]["delta"]), lang)
                cells.append(f"\\textbf{{{c}}}" if q[0]["sig"] == "1" else c)
        L.append((vi if lang == "vi" else en) + " & " + " & ".join(cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table*}", ""]
    open(OUT[(lang, "tab_comp")], "w").write("\n".join(L))
print("[SUCCESS]", ", ".join(sorted(OUT.values())))
