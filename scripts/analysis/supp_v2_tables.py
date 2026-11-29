"""supp_v2_tables.py -- bang cho tai lieu bo sung cua paper_v2 (2026-11-20, giai doan 5). Khong tinh lai thong ke
(chi doc cot da co), tru bang S-sieu-tham-so dem tan suat gia tri sieu tham so KaPA duoc chon.
Vao: results/phase3/holm_main_v4.csv, holm_mismatch_v3.csv, results/phase4/real_summary.csv,
     results/phase4/budget/timing.csv, results/phase2/filters_kapad/*_filters.csv, results/phase3/mismatch_kapad/*.
Ra: docs/paper_tmlr/supp_v2/tab_s*.tex (tu choi ghi de tru khi FORCE=1)."""
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

OUTDIR = "docs/paper_tmlr/supp_v2"
os.makedirs(OUTDIR, exist_ok=True)
FORCE = os.environ.get("FORCE") == "1"
CFG = [("SEED_s1", "eegnet"), ("SEED_s1", "deepconvnet"), ("SEED_s1", "shallowconvnet"),
       ("SEED_IV_s1", "eegnet"), ("SEED_IV_s1", "deepconvnet"), ("SEED_IV_s1", "shallowconvnet"),
       ("DREAMER_valence", "eegnet"), ("AMIGOS_valence", "eegnet")]
HEAD = (" & \\multicolumn{3}{c}{SEED} & \\multicolumn{3}{c}{SEED-IV} & DREAMER & AMIGOS \\\\\n"
        " & E & D & S & E & D & S & E & E \\\\\n\\hline\n")
FOOT = "E = EEGNet, D = DeepConvNet, S = ShallowConvNet."
MNAME = {"acc": "Accuracy", "bal": "Balanced Accuracy", "auc": "AUC"}
COMP = [("No-TTA", "Không thích nghi"), ("BN-Adapt", "BN-Adapt"), ("RoTTA", "RoTTA"), ("NOTE", "NOTE"),
        ("NOTE+IABN", "NOTE+IABN"), ("UnMix-TNS", "UnMix-TNS"), ("CumBN", "BN tích luỹ"),
        ("CumBN+sticky", "BN tích luỹ + HMM cố định"), ("CumBN+LDS", "BN tích luỹ + LDS"),
        ("CumBN+LDS-RTS(offline)", "BN tích luỹ + LDS-RTS (không nhân quả)"), ("CumBN+OATTA", "BN tích luỹ + OATTA"),
        ("CumBN+OATTA-LLR", "BN tích luỹ + OATTA-LLR"), ("CumBN+KaPA-cu", "BN tích luỹ + biến thể khuếch đại"),
        ("No-TTA+LDS", "Không thích nghi + LDS"), ("No-TTA+OATTA", "Không thích nghi + OATTA"),
        ("No-TTA+OATTA-LLR", "Không thích nghi + OATTA-LLR"),
        ("No-TTA+KaPA-cu", "Không thích nghi + biến thể khuếch đại")]


def write(name, text):
    path = os.path.join(OUTDIR, name)
    if os.path.exists(path) and not FORCE:
        raise FileExistsError(path)
    open(path, "w", encoding="utf-8").write("% Sinh tu dong boi scripts/analysis/supp_v2_tables.py -- khong sua tay.\n"
                                            + text)
    print("[SUCCESS]", path)


def index(rows, keys, path):
    d = {}
    for r in rows:
        k = tuple(r[c] for c in keys)
        if k in d:
            raise RuntimeError(f"khoa trung {k} trong {path}")
        d[k] = r
    return d


def num(x, bold=False, signed=True):
    s = (f"{float(x):+.3f}" if signed else f"{float(x):.3f}").replace(".", "{,}")
    s = s.replace("-", "$-$") if s.startswith("-") else s
    return f"\\textbf{{{s}}}" if bold else s


def table(label, caption, colspec, head, body, size="\\scriptsize"):
    return ("\\begin{table}[!htbp]\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\begin{center}\n" + size + "\n"
            "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{" + colspec + "}\n\\hline\n" + head + body
            + "\\hline\n\\end{tabular}\n\\end{center}\n\\end{table}\n\n")


# ---------- S1: ho chinh (order, shuf) va ho khong khop (xshuf), moi chi so ----------
FAM = {"order": ("results/phase3/holm_main_v4.csv", 272), "shuf": ("results/phase3/holm_main_v4.csv", 272),
       "xshuf": ("results/phase3/holm_mismatch_v3.csv", 136)}
SCN = {"order": "dòng theo thứ tự trial", "shuf": "dòng xáo trộn (tham số chọn trên dòng kiểm định xáo trộn)",
       "xshuf": "kịch bản không khớp (chọn trên dòng kiểm định theo trial, kiểm thử trên dòng xáo trộn)"}
cache = {}
out = ""
for sc, (path, m_exp) in FAM.items():
    if path not in cache:
        rows = list(csv.DictReader(open(path)))
        cache[path] = index(rows, ("metric", "dataset", "backbone", "scenario", "comparator"), path)
    G = cache[path]
    for mt in ("acc", "bal", "auc"):
        body = "KaPA & " + " & ".join(num(G[(mt, ds, bb, sc, "No-TTA")]["prop"], signed=False) for ds, bb in CFG) \
            + " \\\\\n\\hline\n"
        for code, name in COMP:
            cells = []
            for ds, bb in CFG:
                r = G[(mt, ds, bb, sc, code)]
                if int(r["m_family"]) != m_exp:
                    raise RuntimeError(f"m_family {r['m_family']} != {m_exp}")
                cells.append(num(r["delta"], r["sig_holm05"] == "1"))
            body += f"so với {name} & " + " & ".join(cells) + " \\\\\n"
        cap = (f"{MNAME[mt]} của KaPA và chênh lệch so với 17 đối thủ (KaPA trừ đối thủ), {SCN[sc]}. In đậm: có ý "
               f"nghĩa sau Holm (Wilcoxon theo người, $m = {m_exp}$ cho mỗi chỉ số). "
               + ("AUC bỏ một người của AMIGOS chỉ có một lớp. " if mt == "auc" else "") + FOOT)
        out += table(f"tab:s_{sc}_{mt}", cap, "lrrrrrrrr", HEAD, body)
write("tab_s_holm.tex", out)

# ---------- S2: dang dong tham do, cac doi thu chua co trong bai chinh ----------
R = list(csv.DictReader(open("results/phase4/real_summary.csv")))
P = index(R, ("dataset", "backbone", "variant", "comparator", "metric"), "real_summary.csv")
VAR = [("order", "theo trial"), ("block1", "khối 1"), ("block2", "khối 2"), ("block4", "khối 4"),
       ("block8", "khối 8"), ("block16", "khối 16"), ("block64", "khối 64"), ("trunc4", "trial ngắn 4"),
       ("trunc8", "trial ngắn 8"), ("trunc16", "trial ngắn 16"), ("o2s", "nửa sau xáo trộn"),
       ("s2o", "nửa đầu xáo trộn"), ("shuf0", "không khớp, hoán vị 0"), ("shuf1", "không khớp, hoán vị 1"),
       ("shuf2", "không khớp, hoán vị 2"), ("shuf3", "không khớp, hoán vị 3"), ("shuf4", "không khớp, hoán vị 4"),
       ("shufmean", "TB 5 hoán vị")]
CNAME = {"none": "BN tích luỹ không lọc", "sticky": "BN tích luỹ + HMM cố định", "lds": "BN tích luỹ + LDS",
         "oatta": "BN tích luỹ + OATTA", "oatta_llr": "BN tích luỹ + OATTA có cổng LLR",
         "kapa_lag1_n32": "bản cắt bỏ trễ hai"}
out = ""
for comp in ("none", "sticky", "lds", "oatta", "oatta_llr", "kapa_lag1_n32"):
    for mt in ("acc", "bal"):
        body = ""
        for v, name in VAR:
            cells = []
            for ds, bb in CFG:
                r = P[(ds, bb, v, comp, mt)]
                sig = float(r["p_holm"]) < 0.05 if v == "shufmean" else float(r["p"]) < 0.05
                cells.append(num(r["delta"], sig))
            body += name + " & " + " & ".join(cells) + " \\\\\n"
        cap = (f"{MNAME[mt]}, KaPA trừ {CNAME[comp]} trên mọi dạng dòng thăm dò. Tham số chọn trên dòng kiểm định theo "
               "trial. BN tích luỹ chạy lại trên đúng thứ tự cửa sổ của từng dạng dòng. In đậm: Wilcoxon theo người "
               "$p < 0{,}05$ chưa hiệu chỉnh, riêng hàng cuối là $p$ sau Holm ($m = 48$). " + FOOT)
        out += table(f"tab:s_probe_{comp}_{mt}", cap, "lrrrrrrrr", HEAD, body)
write("tab_s_probe.tex", out)

# ---------- S3: khoang tin cay bootstrap cho KaPA - OATTA-LLR (Accuracy) ----------
body = ""
for v, name in VAR[:12]:
    cells = []
    for ds, bb in CFG:
        r = P[(ds, bb, v, "oatta_llr", "acc")]
        cells.append(f"[{num(r['ci_lo'])}, {num(r['ci_hi'])}]")
    body += name + " & " + " & ".join(cells) + " \\\\\n"
out = table("tab:s_probe_ci", "Khoảng tin cậy 95\\% bootstrap phân vị (2000 lần lấy mẫu lại người) cho chênh lệch "
            "Accuracy giữa KaPA và BN tích luỹ + OATTA có cổng LLR trên các dạng dòng thăm dò. " + FOOT,
            "lcccccccc", HEAD, body, size="\\tiny")
write("tab_s_probe_ci.tex", out)

# ---------- S4: sieu tham so KaPA duoc chon ----------
PAT = re.compile(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv$")
SRC = [("results/phase2/filters_kapad", {"order": "bn_cum", "shuf": "bn_cum_shuf"}),
       ("results/phase3/mismatch_kapad", {"xshuf": "bn_cum_shuf"})]
cnt = defaultdict(Counter)
ntot = Counter()
seen = set()
chosen = {}  # (ten tep, subject, scenario) -> hp, de so tung dong xshuf voi order
for d, want in SRC:
    files = sorted(glob.glob(os.path.join(d, "*_filters.csv")))
    if not files:
        raise RuntimeError(f"khong co tep trong {d}")
    for f in files:
        m = PAT.search(os.path.basename(f))
        ds = m.group(1)
        grp = {"SEED_s1": "SEED", "SEED_IV_s1": "SEED-IV"}.get(ds, "DREAMER/AMIGOS")
        for r in csv.DictReader(open(f)):
            if r["filter"] != "kapa_momd_n32" or want.get(r["scenario"]) != r["input"]:
                continue
            k = (f, r["scenario"], r["subject_id"])
            if k in seen:
                raise RuntimeError(f"trung {k}")
            seen.add(k)
            chosen[(os.path.basename(f), r["subject_id"], r["scenario"])] = r["hp"]
            hp = json.loads(r["hp"])
            key = (grp, r["scenario"])
            ntot[key] += 1
            for p in ("beta", "nu", "smax", "lam0"):
                cnt[key][(p, float(hp[p]))] += 1
# khong khop chon tren dong kiem dinh theo trial -> tung lan chon phai trung order (so tung dong, khong chi phan bo)
xo = {(f, s): h for (f, s, sc), h in chosen.items() if sc == "order"}
xx = {(f, s): h for (f, s, sc), h in chosen.items() if sc == "xshuf"}
if not xo or xo.keys() != xx.keys() or any(xo[k] != xx[k] for k in xo):
    raise RuntimeError("xshuf khac order o muc tung lan chon")
NEXP = {"SEED": 225, "SEED-IV": 225, "DREAMER/AMIGOS": 186}  # 15 x 3 mang x 5 seed; (23 + 39) x 3 seed
for g, n in NEXP.items():
    for sc in ("order", "shuf", "xshuf"):
        if ntot[(g, sc)] != n:
            raise RuntimeError(f"mau so {g} {sc} = {ntot[(g, sc)]}, can {n}")
GRP = [(g, sc) for g in ("SEED", "SEED-IV", "DREAMER/AMIGOS") for sc in ("order", "shuf")]
PN = {"beta": "$\\beta$", "nu": "$\\nu$", "smax": "$s_{\\max}$", "lam0": "$\\lambda_0$"}
GRID = {"beta": (0.97, 0.99, 0.995), "nu": (10.0, 50.0), "smax": (0.995, 0.998), "lam0": (0.0, 0.5, 0.9, 0.98)}
for key in GRP:
    for (p, v) in cnt[key]:
        if v not in GRID[p]:
            raise RuntimeError(f"gia tri ngoai luoi {p}={v}")
SCS = {"order": "theo trial", "shuf": "xáo trộn"}
head = (" & \\multicolumn{2}{c}{SEED} & \\multicolumn{2}{c}{SEED-IV} & \\multicolumn{2}{c}{DREAMER/AMIGOS} \\\\\n"
        "Tham số & " + " & ".join(SCS[sc] for _, sc in GRP) + " \\\\\n\\hline\n")
body = ""
for p, vals in GRID.items():
    for v in vals:
        vs = f"{v:g}".replace(".", "{,}")
        body += f"{PN[p]} $= {vs}$ & " + " & ".join(f"{100 * cnt[k][(p, v)] / ntot[k]:.0f}" for k in GRP) + " \\\\\n"
    body += "\\hline\n" if p != "lam0" else ""
body += "Số lần chọn & " + " & ".join(str(ntot[k]) for k in GRP) + " \\\\\n"
out = table("tab:s_hp", "Tỉ lệ phần trăm số lần mỗi giá trị siêu tham số của KaPA được chọn, đếm qua mọi người kiểm thử, "
            "mạng và seed. Mỗi lần chọn dùng Balanced Accuracy trên dòng của các người kiểm định trong fold đó, cùng dạng với "
            "dòng kiểm thử. Kịch bản không khớp dùng đúng tham số của cột theo trial.", "lrrrrrr", head, body,
            size="\\footnotesize")
write("tab_s_hp.tex", out)

# ---------- S5: thoi gian chay ----------
T = list(csv.DictReader(open("results/phase4/budget/timing.csv")))
TI = index(T, ("dump", "filter"), "timing.csv")
DUMPS = sorted({r["dump"] for r in T}, key=lambda d: ("SEED_s1" not in d, "SEED_IV" not in d, d))
FN = [("sticky", "HMM cố định"), ("lds", "LDS"), ("oatta", "OATTA"), ("oatta_llr", "OATTA có cổng LLR"),
      ("kadapt", "Biến thể khuếch đại"), ("kapa_lag1_n32", "Bản cắt bỏ trễ hai"), ("kapa_momd_n32", "KaPA")]
DN = {d: d.split("_eegnet")[0].replace("SEED_IV_s1", "SEED-IV").replace("SEED_s1", "SEED")
      .replace("DREAMER_valence", "DREAMER") for d in DUMPS}
head = "Bộ lọc & " + " & ".join(f"{DN[d]} ($K = {TI[(d, 'none')]['K']}$, {TI[(d, 'none')]['n']} cửa sổ)"
                                 for d in DUMPS) + " \\\\\n\\hline\n"
body = "".join(name + " & " + " & ".join(f"{float(TI[(d, f)]['us_per_window']):.1f}".replace(".", "{,}") for d in DUMPS)
               + " \\\\\n" for f, name in FN)
out = table("tab:s_time", "Thời gian lọc trung bình cho mỗi cửa sổ ($\\mu$s), bản cài đặt Python thuần trên một lõi CPU, "
            "trung vị của 7 lần chạy, trên dòng kiểm thử đầu tiên của từng bộ dữ liệu với EEGNet, với tổ hợp siêu tham số được "
            "chọn nhiều nhất của mỗi bộ lọc. Không gồm thời gian "
            "lan truyền thuận của mạng và của BN tích luỹ.", "l" + "r" * len(DUMPS), head, body, size="\\footnotesize")
write("tab_s_time.tex", out)
