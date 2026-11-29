"""paper_v2_tab_e1e4.py -- bang Phu luc cho paper_v2 (2026-11-19) tu CSV cua E1--E4. Khong tinh lai thong ke,
chi doc va dinh dang. Vao: results/phase4/real_summary.csv, ablation_lag1.csv, budget_summary.csv.
Ra: docs/paper_tmlr/v2_parts/tab_e1e4.tex (tu choi ghi de tru khi FORCE=1)."""
import csv
import os

OUT = "docs/paper_tmlr/v2_parts/tab_e1e4.tex"
if os.path.exists(OUT) and os.environ.get("FORCE") != "1":
    raise FileExistsError(OUT)
CFG = [("SEED_s1", "eegnet"), ("SEED_s1", "deepconvnet"), ("SEED_s1", "shallowconvnet"),
       ("SEED_IV_s1", "eegnet"), ("SEED_IV_s1", "deepconvnet"), ("SEED_IV_s1", "shallowconvnet"),
       ("DREAMER_valence", "eegnet"), ("AMIGOS_valence", "eegnet")]
HEAD = (" & \\multicolumn{3}{c}{SEED} & \\multicolumn{3}{c}{SEED-IV} & DREAMER & AMIGOS \\\\\n"
        " & E & D & S & E & D & S & E & E \\\\\n\\hline\n")


def index(path, keys):
    """Doc CSV thanh dict theo khoa; bao loi neu khoa trung (khong lang le ghi de)."""
    d = {}
    for r in csv.DictReader(open(path)):
        k = tuple(r[c] for c in keys)
        if k in d:
            raise RuntimeError(f"khoa trung {k} trong {path}")
        d[k] = r
    return d


def num(x, bold=False):
    s = f"{float(x):+.3f}".replace(".", "{,}")
    s = s.replace("-", "$-$") if s.startswith("-") else s
    return f"\\textbf{{{s}}}" if bold else s


def table(label, caption, colspec, head, body):
    return ("\\begin{table}[!htbp]\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\begin{center}\n\\footnotesize\n"
            "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{" + colspec + "}\n\\hline\n" + head + body
            + "\\hline\n\\end{tabular}\n\\end{center}\n\\end{table}\n\n")


out = "% Sinh tu dong boi scripts/analysis/paper_v2_tab_e1e4.py -- khong sua tay.\n"

# B1: tham do, KaPA - OATTA-LLR
G = index("results/phase4/real_summary.csv", ("dataset", "backbone", "variant", "comparator", "metric"))
VAR = [("block1", "khối 1 (xáo trộn)"), ("block2", "khối 2"), ("block4", "khối 4"), ("block8", "khối 8"),
       ("block16", "khối 16"), ("block64", "khối 64"), ("order", "theo trial"), ("trunc4", "trial ngắn 4"),
       ("trunc8", "trial ngắn 8"), ("trunc16", "trial ngắn 16"), ("o2s", "nửa sau xáo trộn"),
       ("shufmean", "TB 5 hoán vị, không khớp")]
for comp, lab, cap in (
        ("oatta_llr", "tab:probe_llr", "OATTA có cổng LLR"),
        ("kapa_lag1_n32", "tab:probe_lag", "bản cắt bỏ trễ hai")):
    body = ""
    for v, name in VAR:
        cells = []
        for ds, bb in CFG:
            r = G[(ds, bb, v, comp, "acc")]
            sig = float(r["p_holm"]) < 0.05 if v == "shufmean" else float(r["p"]) < 0.05
            cells.append(num(r["delta"], sig))
        body += name + " & " + " & ".join(cells) + " \\\\\n"
    out += table(lab, f"Chênh lệch Accuracy giữa KaPA và {cap} (KaPA trừ đối thủ) trên các dạng dòng thăm dò, "
                 "với BN tích luỹ chạy lại trên đúng thứ tự cửa sổ của từng dạng dòng và tham số chọn trên dòng kiểm "
                 "định theo trial. In đậm: Wilcoxon theo người $p < 0{,}05$ chưa hiệu chỉnh, riêng hàng cuối là "
                 "$p$ sau Holm ($m = 48$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.",
                 "lrrrrrrrr", HEAD, body)

# B2: cat bo tre hai, ho Holm m = 24
A = index("results/phase4/ablation_lag1.csv", ("dataset", "backbone", "scenario", "metric"))
body = ""
for sc, name in (("order", "theo trial"), ("shuf", "xáo trộn"), ("xshuf", "không khớp")):
    for mt, mn in (("acc", "Acc"), ("bal", "BalAcc")):
        cells = [num(A[(ds, bb, sc, mt)]["delta"], A[(ds, bb, sc, mt)]["sig_holm05"] == "1") for ds, bb in CFG]
        body += f"{name}, {mn} & " + " & ".join(cells) + " \\\\\n"
out += table("tab:ablag", "KaPA trừ bản cắt bỏ trễ hai, cùng lưới 48 điểm và cùng hằng số. In đậm: có ý nghĩa sau "
             "Holm (Wilcoxon theo người, mỗi chỉ số một họ gồm 8 cấu hình và 3 kịch bản, $m = 24$).",
             "lrrrrrrrr", HEAD, body)

# B3: ngan sach luoi
B = index("results/phase4/budget_summary.csv", ("dataset", "backbone", "scenario"))
NAME = {"SEED_s1": "SEED", "SEED_IV_s1": "SEED-IV", "DREAMER_valence": "DREAMER", "AMIGOS_valence": "AMIGOS"}
BB = {"eegnet": "E", "deepconvnet": "D", "shallowconvnet": "S"}
head = (" & \\multicolumn{4}{c}{Dòng theo trial} & \\multicolumn{4}{c}{Không khớp} \\\\\n"
        "Cấu hình & đầy đủ & trung vị & [nhỏ nhất, lớn nhất] & $+$/$-$ & đầy đủ & trung vị & [nhỏ nhất, lớn nhất] & $+$/$-$ \\\\\n"
        "\\hline\n")
body = ""
for ds, bb in CFG:
    cells = []
    for sc in ("order", "xshuf"):
        r = B[(ds, bb, sc)]
        cells += [num(r["delta_full"], float(r["p_full"]) < 0.05), num(r["delta_sub_median"]),
                  f"[{num(r['delta_sub_min'])}, {num(r['delta_sub_max'])}]", f"{r['n_sub_p05_pos']}/{r['n_sub_p05_neg']}"]
    body += f"{NAME[ds]}, {BB[bb]} & " + " & ".join(cells) + " \\\\\n"
out += table("tab:budget", "Chênh lệch Accuracy giữa KaPA (48 tổ hợp) và OATTA có cổng LLR chọn trên lưới đầy đủ 288 "
             "tổ hợp hoặc trên 100 lưới con ngẫu nhiên 48 tổ hợp. Cột $+$/$-$ đếm số lưới con có Wilcoxon $p < 0{,}05$ "
             "chưa hiệu chỉnh theo chiều KaPA cao hơn hoặc thấp hơn. In đậm: lưới đầy đủ có $p < 0{,}05$ chưa hiệu chỉnh.",
             "lrrcrrrcr", head, body)
open(OUT, "w", encoding="utf-8").write(out)
print("[SUCCESS]", OUT)
