"""access_tab_b5.py -- bai bao (2026-11-28): bang tai lieu bo sung cho kiem chuyen phien B5 (ban Viet va ban Anh),
khong sua tay. Nguon: results/b5_xsess/stats2/b5_confirm.csv (scripts/analysis/b5_stats.py). Accuracy, KaPA tru doi thu,
moi dong mot cau hinh (bo du lieu, phien dich, mang). So in dam = du doan xac nhan sau Holm (m = 72); cac cot bao kem
khong thuoc ho kiem dinh. Ra docs/paper_access/{vi,en}/tab_b5.tex, tu choi ghi de. Chi thu vien chuan."""
import csv
import os

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTS = {lang: os.path.join(R, f"docs/paper_access/{lang}/tab_b5.tex") for lang in ("vi", "en")}
for o in OUTS.values():
    if os.path.exists(o):
        raise FileExistsError(o)
ROWS = [r for r in csv.DictReader(open(os.path.join(R, "results/b5_xsess/stats2/b5_confirm.csv"))) if r["metric"] == "acc"]
CFGS = [(f"{ds}_s1to{s}", bb) for ds in ("SEED", "SEED_IV") for s in (2, 3) for bb in ("eegnet", "deepconvnet", "shallowconvnet")]
COLS = [("order", "BN-Adapt"), ("order", "CumBN"), ("order", "No-TTA"), ("order", "OATTA-LLR"), ("order", "KaPA cung phien (E6)"),
        ("xshuf", "HMM co dinh"), ("xshuf", "LDS"), ("xshuf", "OATTA"), ("xshuf", "OATTA-LLR"), ("xshuf", "CumBN")]
BB = {"eegnet": "E", "deepconvnet": "D", "shallowconvnet": "S"}


def get(cfg, sc, comp):
    q = [r for r in ROWS if (r["dataset"], r["backbone"]) == cfg and r["scenario"] == sc and r["comparator"] == comp]
    if len(q) != 1:
        raise RuntimeError(f"{cfg} {sc} {comp}: {len(q)} dong")
    return q[0]


def num(x, lang):
    s = f"{abs(x):.3f}"
    if lang == "vi":
        s = s.replace(".", "{,}")
    return ("\\textminus{}" if x < 0 else "+") + s


TXT = {
    "vi": dict(
        cap=('Kiểm chuyển phiên (Accuracy).\\tabnote{Mô hình huấn luyện trên phiên 1 của những người còn lại '
             'được dùng cho phiên 2 hoặc 3 của người kiểm thử. Cột KaPA là Accuracy của KaPA trên dòng theo '
             'trial. Các cột còn lại là KaPA trừ đối thủ. Số in đậm là dự đoán được xác nhận sau Holm ($M = '
             '72$). Hai cột OATTA-LLR, cột CumBN khi không khớp và cột cùng phiên nằm ngoài họ kiểm định. '
             'Cùng phiên = KaPA với mô hình huấn luyện trên chính phiên đích. Không TN = mô hình không thích '
             'nghi. E, D, S = EEGNet, DeepConvNet, ShallowConvNet.}'),
        h1=("Cấu hình", "Theo trial", "Không khớp"),
        h2=("Bộ", "Phiên", "Mạng", "KaPA", "BN-Adapt", "CumBN", "Không TN", "OATTA-LLR", "Cùng phiên",
            "HMM cố định", "LDS", "OATTA", "OATTA-LLR", "CumBN")),
    "en": dict(
        cap=('Cross-session check (Accuracy).\\tabnote{Models trained on session 1 of the remaining subjects '
             'are applied to session 2 or 3 of the test subject. Column KaPA gives the Accuracy of KaPA on '
             'the trial-ordered stream. The other columns give KaPA minus the competitor. Bold numbers are '
             'predictions confirmed after Holm correction ($M = 72$). The two OATTA-LLR columns, the CumBN '
             'column under mismatch and the same-session column lie outside the test family. Same session = '
             'KaPA with models trained on the target session itself. E, D, S = EEGNet, DeepConvNet, '
             'ShallowConvNet.}'),
        h1=("Configuration", "Trial order", "Mismatch"),
        h2=("Data", "Session", "Net", "KaPA", "BN-Adapt", "CumBN", "No-TTA", "OATTA-LLR", "Same session",
            "Fixed HMM", "LDS", "OATTA", "OATTA-LLR", "CumBN")),
}

for lang, out in OUTS.items():
    T = TXT[lang]
    L = ["% Sinh tu dong boi scripts/analysis/access_tab_b5.py -- khong sua tay.",
         "\\begin{table*}[!htbp]", f"\\caption{{{T['cap']}}}", "\\label{tab:b5}", "\\begin{center}", "\\footnotesize",
         "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lll|r|rrrrr|rrrrr}", "\\hline",
         f"\\multicolumn{{3}}{{c|}}{{{T['h1'][0]}}} & & \\multicolumn{{5}}{{c|}}{{{T['h1'][1]}}} & \\multicolumn{{5}}{{c}}{{{T['h1'][2]}}} \\\\",
         " & ".join(T["h2"]) + " \\\\", "\\hline"]
    for i, cfg in enumerate(CFGS):
        ds, s = cfg[0].rsplit("_s1to", 1)
        kapa = float(get(cfg, "order", "BN-Adapt")["kapa"])
        cells = [ds.replace("_", "-"), f"1$\\to${s}", BB[cfg[1]], num(kapa, lang).lstrip("+")]
        for sc, comp in COLS:
            r = get(cfg, sc, comp)
            c = num(float(r["delta"]), lang)
            cells.append(f"\\textbf{{{c}}}" if r["outcome"] == "xac_nhan" else c)
        L.append(" & ".join(cells) + " \\\\")
        if i in (5,):
            L.append("\\hline")
    L += ["\\hline", "\\end{tabular}", "\\end{center}", "\\end{table*}", ""]
    open(out, "w").write("\n".join(L))
    print("[SUCCESS]", out)
