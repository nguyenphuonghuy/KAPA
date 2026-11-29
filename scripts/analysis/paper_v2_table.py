"""paper_v2_table.py -- sinh Bang ket qua chinh cho paper_v2 (2026-11-19) tu holm_main_v4.csv va holm_mismatch_v3.csv.
Moi o: chenh lech Acc trung binh (KaPA - doi thu) tren nguoi kiem thu; dam = co y nghia sau Holm (p_holm < 0,05).
Dong dau moi khoi: Acc tuyet doi cua KaPA. Sua chu thich o day roi sinh lai, khong sua tep .tex sinh ra.
Bien moi truong: OUT_TEX (tu choi ghi de tru khi FORCE=1), METRIC (mac dinh acc)."""
import csv, os
MAIN, MM = "results/phase3/holm_main_v4.csv", "results/phase3/holm_mismatch_v3.csv"
OUT = os.environ["OUT_TEX"]; MT = os.environ.get("METRIC", "acc")
if os.path.exists(OUT) and os.environ.get("FORCE") != "1":
    raise FileExistsError(OUT)
CFG = [("SEED_s1", "eegnet"), ("SEED_s1", "deepconvnet"), ("SEED_s1", "shallowconvnet"),
       ("SEED_IV_s1", "eegnet"), ("SEED_IV_s1", "deepconvnet"), ("SEED_IV_s1", "shallowconvnet"),
       ("DREAMER_valence", "eegnet"), ("AMIGOS_valence", "eegnet")]
NAME = {"No-TTA": "Không thích nghi", "BN-Adapt": "BN-Adapt", "RoTTA": "RoTTA", "NOTE": "NOTE",
        "UnMix-TNS": "UnMix-TNS", "CumBN": "BN tích luỹ", "CumBN+sticky": "BN tích luỹ + HMM cố định",
        "CumBN+LDS": "BN tích luỹ + LDS", "CumBN+OATTA": "BN tích luỹ + OATTA",
        "CumBN+OATTA-LLR": "BN tích luỹ + OATTA-LLR", "CumBN+KaPA-cu": "BN tích luỹ + biến thể trễ một"}
BLOCKS = [("Dòng theo thứ tự trial", MAIN, "order",
           ["No-TTA", "BN-Adapt", "RoTTA", "NOTE", "UnMix-TNS", "CumBN", "CumBN+sticky", "CumBN+LDS",
            "CumBN+OATTA", "CumBN+OATTA-LLR", "CumBN+KaPA-cu"]),
          ("Không khớp kịch bản (chọn trên dòng theo trial, kiểm thử trên dòng xáo trộn)", MM, "xshuf",
           ["No-TTA", "CumBN", "CumBN+sticky", "CumBN+LDS", "CumBN+OATTA", "CumBN+OATTA-LLR", "CumBN+KaPA-cu"])]
num = lambda x, sign: (f"{float(x):+.3f}" if sign else f"{float(x):.3f}").replace(".", "{,}").replace("-", "$-$")
L = [r"\begin{table}[!htbp]",
     r"\caption{Accuracy của KaPA và chênh lệch so với từng đối thủ (KaPA trừ đối thủ) trên người kiểm thử, trung bình qua seed rồi qua người. "
     r"Số in đậm có ý nghĩa sau hiệu chỉnh Holm (Wilcoxon theo người, $\alpha = 0{,}05$; họ chính $m = 272$, họ không khớp $m = 136$). "
     r"SEED và SEED-IV có 15 người, ba mạng, năm seed; DREAMER 23 người và AMIGOS 39 người, EEGNet, ba seed. "
     r"E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}",
     r"\label{tab:main}", r"\begin{center}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{l" + "r" * len(CFG) + "}", r"\hline",
     r" & \multicolumn{3}{c}{SEED} & \multicolumn{3}{c}{SEED-IV} & DREAMER & AMIGOS \\",
     r" & E & D & S & E & D & S & E & E \\", r"\hline"]
for title, f, scen, comps in BLOCKS:
    R = [r for r in csv.DictReader(open(f)) if r["metric"] == MT and r["scenario"] == scen]
    get = lambda c, k: next(r for r in R if (r["dataset"], r["backbone"]) == c and r["comparator"] == k)
    L.append(r"\multicolumn{%d}{l}{\textit{%s}} \\" % (len(CFG) + 1, title))
    L.append("KaPA (Accuracy) & " + " & ".join(num(get(c, comps[0])["prop"], False) for c in CFG) + r" \\")
    for k in comps:
        cells = []
        for c in CFG:
            r = get(c, k); s = num(r["delta"], True)
            cells.append(r"\textbf{" + s + "}" if r["sig_holm05"] == "1" else s)
        L.append(r"\quad so với " + NAME[k] + " & " + " & ".join(cells) + r" \\")
    L.append(r"\hline")
L += [r"\end{tabular}", r"\end{center}", r"\end{table}"]
open(OUT, "w").write("\n".join(L) + "\n"); print("[SUCCESS]", OUT)
