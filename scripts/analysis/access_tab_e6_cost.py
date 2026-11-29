"""access_tab_e6_cost.py -- bai bao (2026-11-22): sinh hai bang LaTeX tieng Viet tu CSV, khong sua tay.

  tab_confirm.tex  tu results/phase5_e6/confirm_acc_bal.csv (metric=acc): 12 cau hinh x (KaPA Acc dong theo trial, H1,
                   H2 x3, H3a, H3b, H4). In dam = xac_nhan (p_Holm < 0,05, m = 84, dung chieu). Dau gach chan (\\underline)
                   = co y nghia nhung NGUOC chieu (du doan sai); neu khong co thi khong in chu thich do.
  tab_cost.tex     tu results/phase5_pi4/filter_latency.csv va backbone_latency.csv.
Ra OUT_DIR (mac dinh docs/paper_access/vi), tu choi ghi de.
"""
import csv
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, os.environ.get("OUT_DIR", "docs/paper_access/vi"))
O1, O2 = os.path.join(OUT, "tab_confirm.tex"), os.path.join(OUT, "tab_cost.tex")
for o in (O1, O2):
    if os.path.exists(o):
        raise FileExistsError(o)


def num(x, sign=True, nd=3):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$").replace(".", "{,}")


# ---------------- bang xac nhan ----------------
R = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/phase5_e6/confirm_acc_bal.csv"))) if r["metric"] == "acc"]
COLS = [("H1", "BN-Adapt"), ("H2", "HMM co dinh"), ("H2", "LDS"), ("H2", "OATTA"),
        ("H3a", "OATTA-LLR"), ("H3b", "OATTA-LLR"), ("H4", "OATTA-LLR")]
CFG = [(d, s, b) for d in ("SEED", "SEED_IV") for s in (2, 3) for b in ("eegnet", "deepconvnet", "shallowconvnet")]
BN = {"eegnet": "E", "deepconvnet": "D", "shallowconvnet": "S"}
idx = {(r["hyp"], r["comparator"], r["dataset"], r["backbone"]): r for r in R}
n_wrong = 0
n_conf = {c: 0 for c in COLS}
lines = []
for d, s, b in CFG:
    ds = f"{d}_s{s}"
    h1 = idx[("H1", "BN-Adapt", ds, b)]
    cells = [num(float(h1["kapa"]), sign=False)]
    for c in COLS:
        r = idx[(c[0], c[1], ds, b)]
        v = num(float(r["delta"]))
        if r["outcome"] == "xac_nhan":
            v = "\\textbf{" + v + "}"
            n_conf[c] += 1
        elif float(r["p_holm"]) < 0.05:
            v = "\\underline{" + v + "}"
            n_wrong += 1
        cells.append(v)
    name = ("SEED" if d == "SEED" else "SEED-IV") + f", phiên {s}, {BN[b]}"
    lines.append(name + " & " + " & ".join(cells) + " \\\\")
assert len(lines) == 12 and all(int(r["m_family"]) == 84 for r in R if r["hyp"] != "bao_kem")
cnt = " & ".join(f"{n_conf[c]}/12" for c in COLS)
cap = ("Kiểm xác nhận trên phiên 2--3 (Accuracy).\\tabnote{Cột KaPA là Accuracy trên dòng theo trial, các cột còn lại là KaPA trừ "
       "đối thủ theo dự đoán ở Bảng~\\ref{tab:predict}. In đậm: xác nhận dự đoán ($p_{\\mathrm{Holm}} < 0{,}05$, $M = 84$, "
       "đúng chiều).")
if n_wrong:
    cap += " Gạch chân: có ý nghĩa nhưng ngược chiều dự đoán."
cap += " E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}"
T = ["% Sinh tu dong boi scripts/analysis/access_tab_e6_cost.py -- khong sua tay.",
     "\\begin{table}[!htbp]", "\\caption{" + cap + "}", "\\label{tab:confirm}", "\\begin{center}", "\\footnotesize",
     "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lrrrrrrrr}", "\\hline",
     " & & H1 & \\multicolumn{3}{c}{H2 (không khớp)} & H3a & H3b & H4 \\\\",
     "Cấu hình & KaPA & BN-Adapt & HMM cố định & LDS & OATTA & khối 2--16 & trial ngắn 8 & 32 cửa sổ đầu \\\\",
     "\\hline"] + lines + ["\\hline", "Số cấu hình xác nhận & & " + cnt + " \\\\",
                           "\\hline", "\\end{tabular}", "\\end{center}", "\\end{table}", ""]
open(O1, "w", encoding="utf-8").write("\n".join(T))
print("[INFO] xac nhan", {f"{c[0]} {c[1]}": n_conf[c] for c in COLS}, "nguoc chieu", n_wrong)

# ---------------- bang chi phi ----------------
F = list(csv.DictReader(open(os.path.join(ROOT, "results/phase5_pi4/filter_latency.csv"))))
FN = [("kapa_momd_n32", "KaPA"), ("oatta_llr", "OATTA-LLR"), ("oatta", "OATTA"), ("sticky", "HMM cố định"), ("lds", "LDS")]
DUMPS = [("SEED_s1_eegnet_seed2025", "SEED"), ("SEED_IV_s1_eegnet_seed2025", "SEED-IV"),
         ("DREAMER_valence_eegnet_seed2025", "DREAMER")]
fi = {(r["dump"], r["filter"]): r for r in F}
rows_f = []
for k, nm in FN:
    pi = [float(fi[(d, k)]["us_pi_median"]) for d, _ in DUMPS]
    hp = [float(fi[(d, k)]["us_hpc"]) for d, _ in DUMPS]
    rows_f.append(nm + " & " + " & ".join(num(x, sign=False, nd=1) for x in pi) + " & "
                  + " & ".join(num(x, sign=False, nd=1) for x in hp) + " \\\\")
Bk = list(csv.DictReader(open(os.path.join(ROOT, "results/phase5_pi4/backbone_latency.csv"))))
bi = {(r["model"], int(r["threads"]), r["op"]): r for r in Bk}
MN = [("eegnet", "EEGNet"), ("deepconvnet", "DeepConvNet"), ("shallowconvnet", "ShallowConvNet")]
rows_b = []
for m, nm in MN:
    for th in (1, 4):
        base = float(bi[(m, th, "no_tta")]["ms_batch_median"])
        c = [num(base, sign=False, nd=0)]
        for op in ("bn_adapt", "cum_bn"):
            r = bi[(m, th, op)]
            c.append(num(float(r["ms_batch_median"]), sign=False, nd=0)
                     + " (" + f"{float(r['overhead_pct_median']):+.1f}".replace("-", "$-$").replace(".", "{,}") + "\\%)")
        rows_b.append(f"{nm} & {th} & " + " & ".join(c) + " \\\\")
T2 = ["% Sinh tu dong boi scripts/analysis/access_tab_e6_cost.py -- khong sua tay.",
      "\\begin{table}[!htbp]",
      "\\caption{Thời gian lọc trên Raspberry Pi 4 và trên CPU của HPC ($\\mu$s/cửa sổ).\\tabnote{Một luồng, bản cài đặt "
      "Python thuần, trung vị của 7 lần chạy, dòng kiểm thử đầu tiên với EEGNet. Không gồm lượt lan truyền thuận của mạng.}}",
      "\\label{tab:cost_filter}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
      "\\begin{tabular}{lrrrrrr}", "\\hline",
      " & \\multicolumn{3}{c}{Raspberry Pi 4} & \\multicolumn{3}{c}{HPC} \\\\",
      "Bộ lọc & " + " & ".join(n for _, n in DUMPS) + " & " + " & ".join(n for _, n in DUMPS) + " \\\\", "\\hline"]
T2 += rows_f + ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table}", "",
                "\\begin{table}[!htbp]",
                "\\caption{Thời gian lan truyền thuận một batch 32 cửa sổ trên Raspberry Pi 4 (ms/batch).\\tabnote{Cấu hình SEED "
                "(62 kênh, 512 mẫu), trung vị của 7 tiến trình, mỗi tiến trình 30 lần lặp. Trong ngoặc là phần tăng so với "
                "không thích nghi.}}",
                "\\label{tab:cost_pi}", "\\begin{center}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
                "\\begin{tabular}{lrrrr}", "\\hline",
                "Mạng & Luồng & Không thích nghi & BN-Adapt & CumBN \\\\", "\\hline"]
T2 += rows_b + ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table}", ""]
open(O2, "w", encoding="utf-8").write("\n".join(T2))
print(f"[SUCCESS] {O1} {O2}")
