"""paper_v2_tab_holm.py -- Phu luc B cua paper_v2 (2026-11-20): liet ke 17 doi thu cua hai ho Holm
khai bao truoc (ho chinh m = 272, ho khong khop m = 136 moi chi so) va dem so cau hinh co y nghia sau Holm cho
Accuracy. Khong tinh lai thong ke, chi doc cot sig_holm05 va dau cua delta.
Vao: results/phase3/holm_main_v4.csv, results/phase3/holm_mismatch_v3.csv.
Ra: docs/paper_tmlr/v2_parts/tab_holm.tex (tu choi ghi de tru khi FORCE=1)."""
import csv
import os
from collections import defaultdict

OUT = "docs/paper_tmlr/v2_parts/tab_holm.tex"
if os.path.exists(OUT) and os.environ.get("FORCE") != "1":
    raise FileExistsError(OUT)
# (ma trong CSV, ten trong bai, co trong Bang chinh: "cả hai" / "theo trial" / "--")
COMP = [("No-TTA", "Không thích nghi", "cả hai"),
        ("BN-Adapt", "BN-Adapt", "theo trial"),
        ("RoTTA", "RoTTA", "theo trial"),
        ("NOTE", "NOTE", "theo trial"),
        ("NOTE+IABN", "NOTE+IABN", "--"),
        ("UnMix-TNS", "UnMix-TNS", "theo trial"),
        ("CumBN", "BN tích luỹ", "cả hai"),
        ("CumBN+sticky", "BN tích luỹ + HMM cố định", "cả hai"),
        ("CumBN+LDS", "BN tích luỹ + LDS", "cả hai"),
        ("CumBN+LDS-RTS(offline)", "BN tích luỹ + LDS-RTS (không nhân quả)", "--"),
        ("CumBN+OATTA", "BN tích luỹ + OATTA", "cả hai"),
        ("CumBN+OATTA-LLR", "BN tích luỹ + OATTA-LLR", "cả hai"),
        ("CumBN+KaPA-cu", "BN tích luỹ + biến thể khuếch đại", "cả hai"),
        ("No-TTA+LDS", "Không thích nghi + LDS", "--"),
        ("No-TTA+OATTA", "Không thích nghi + OATTA", "--"),
        ("No-TTA+OATTA-LLR", "Không thích nghi + OATTA-LLR", "--"),
        ("No-TTA+KaPA-cu", "Không thích nghi + biến thể khuếch đại", "--")]
FAM = [("results/phase3/holm_main_v4.csv", "order", 272), ("results/phase3/holm_main_v4.csv", "shuf", 272),
       ("results/phase3/holm_mismatch_v3.csv", "xshuf", 136)]

cols = []
for path, sc, m_exp in FAM:
    rows = [r for r in csv.DictReader(open(path)) if r["metric"] == "acc"]
    if {int(r["m_family"]) for r in rows} != {m_exp}:
        raise RuntimeError(f"m_family khac {m_exp} trong {path}")
    comps = {r["comparator"] for r in rows}
    if comps != {c for c, _, _ in COMP}:
        raise RuntimeError(f"tap doi thu lech trong {path}: {sorted(comps ^ {c for c, _, _ in COMP})}")
    cnt, seen = defaultdict(lambda: [0, 0]), set()
    n_cfg = defaultdict(int)
    for r in rows:
        if r["scenario"] != sc:
            continue
        k = (r["comparator"], r["dataset"], r["backbone"])
        if k in seen:
            raise RuntimeError(f"khoa trung {k} {sc} trong {path}")
        seen.add(k)
        n_cfg[r["comparator"]] += 1
        if r["sig_holm05"] == "1":
            d = float(r["delta"])
            if d == 0:
                raise RuntimeError(f"co y nghia nhung delta = 0: {k} {sc}")
            cnt[r["comparator"]][0 if d > 0 else 1] += 1
    if set(n_cfg) != {c for c, _, _ in COMP} or set(n_cfg.values()) != {8}:
        raise RuntimeError(f"so cau hinh khac 8 o {sc}: {dict(n_cfg)}")
    cols.append(cnt)

body = ""
for c, name, intab in COMP:
    body += f"{name} & {intab} & " + " & ".join(f"{col[c][0]}/{col[c][1]}" for col in cols) + " \\\\\n"
out = ("% Sinh tu dong boi scripts/analysis/paper_v2_tab_holm.py -- khong sua tay.\n"
       "\\begin{table}[!htbp]\n"
       "\\caption{Mười bảy đối thủ của hai họ Holm khai báo trước. Mỗi chỉ số một họ. Họ chính gồm 8 cấu hình, dòng theo "
       "trial và dòng xáo trộn ($m = 272$), họ không khớp gồm 8 cấu hình ($m = 136$). Mỗi ô ghi số cấu hình mà KaPA "
       "cao hơn / thấp hơn đối thủ có ý nghĩa sau Holm với Accuracy, trên tổng 8 cấu hình. Cột thứ hai cho biết đối thủ "
       "có mặt ở khối nào của Bảng~\\ref{tab:main}.}\n"
       "\\label{tab:holm}\n\\begin{center}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
       "\\begin{tabular}{llccc}\n\\hline\n"
       " & & \\multicolumn{2}{c}{Họ chính} & Họ không khớp \\\\\n"
       "Đối thủ & Trong Bảng~\\ref{tab:main} & theo trial & xáo trộn & \\\\\n\\hline\n"
       + body + "\\hline\n\\end{tabular}\n\\end{center}\n\\end{table}\n")
open(OUT, "w", encoding="utf-8").write(out)
print("[SUCCESS]", OUT)
