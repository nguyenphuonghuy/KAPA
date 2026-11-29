"""access_tab_en.py -- bai bao (2026-11-22): dich 4 bang sinh tu dong (vi/tab_main, tab_app, tab_confirm, tab_cost)
sang tieng Anh bang thay chuoi (chuoi dai thay truoc), doi dau phay thap phan {,} -> . ; bao loi neu con chu co dau.
Ra docs/paper_access/en/<ten>.tex (ghi de duoc: day la ban dich sinh lai tu ban Viet)."""
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
VI, EN = os.path.join(ROOT, "docs/paper_access/vi"), os.path.join(ROOT, "docs/paper_access/en")
M = [
    ("Accuracy của KaPA và chênh lệch KaPA trừ đối thủ trên phiên 1, trung bình qua seed rồi qua người. Mọi bộ lọc đặt sau CumBN. In đậm: có ý nghĩa sau Holm (họ chính $M = 272$, họ không khớp $M = 136$).",
     "Accuracy of KaPA and differences KaPA minus competitor on session 1, averaged over seeds and then over people. All filters are placed after CumBN. Bold: significant after Holm correction (main family $M = 272$, mismatch family $M = 136$)."),
    ("\\textit{Dòng theo thứ tự trial}", "\\textit{Trial-ordered stream}"),
    ("\\textit{Không khớp (chọn trên dòng kiểm định theo trial, kiểm thử trên dòng xáo trộn)}",
     "\\textit{Mismatch (selected on trial-ordered validation streams, tested on shuffled streams)}"),
    ("so với Không thích nghi", "vs.\\ No-TTA"), ("so với biến thể khuếch đại", "vs.\\ amplified variant"),
    ("so với HMM cố định", "vs.\\ fixed HMM"), ("so với ", "vs.\\ "),
    ("Chênh lệch Accuracy giữa KaPA và OATTA-LLR (KaPA trừ đối thủ) trên các dạng dòng thăm dò, với CumBN chạy lại trên đúng thứ tự cửa sổ của từng dạng dòng và tham số chọn trên dòng kiểm định theo trial.",
     "Accuracy differences between KaPA and OATTA-LLR (KaPA minus competitor) on the probing stream types, with CumBN rerun on exactly the window order of each stream type and parameters selected on trial-ordered validation streams."),
    ("Chênh lệch Accuracy giữa KaPA và bản cắt bỏ trễ hai (KaPA trừ đối thủ) trên các dạng dòng thăm dò, với CumBN chạy lại trên đúng thứ tự cửa sổ của từng dạng dòng và tham số chọn trên dòng kiểm định theo trial.",
     "Accuracy differences between KaPA and the lag-2 ablation (KaPA minus competitor) on the probing stream types, with CumBN rerun on exactly the window order of each stream type and parameters selected on trial-ordered validation streams."),
    ("In nghiêng: Wilcoxon theo người $p < 0{,}05$ chưa hiệu chỉnh. Ở hàng cuối, in đậm là có ý nghĩa sau Holm ($M = 48$).",
     "Italic: per-person Wilcoxon uncorrected $p < 0{,}05$. In the last row, bold means significant after Holm correction ($M = 48$)."),
    ("khối 1 (xáo trộn)", "block 1 (shuffled)"), ("khối ", "block "), ("trial ngắn ", "truncated trial "),
    ("nửa sau xáo trộn", "second half shuffled"), ("TB 5 hoán vị, không khớp", "mean of 5 permutations, mismatch"),
    (('KaPA trừ bản cắt bỏ trễ hai trên phiên 1 (Accuracy và Balanced Accuracy).\\tabnote{Hai bộ lọc dùng cùng lưới 48 điểm và cùng hằng số. In '
      'đậm: có ý nghĩa sau Holm (Wilcoxon theo người, mỗi chỉ số một họ gồm 8 cấu hình và 3 kịch bản, '
      '$M = 24$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}'),
     ('KaPA minus the lag-2 ablation on session 1 (Accuracy and Balanced Accuracy).\\tabnote{Both filters use the same 48-point grid and the same '
      'constants. Bold: significant after Holm correction (per-person Wilcoxon, one family per metric '
      'with 8 configurations and 3 scenarios, $M = 24$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}')),
    ("theo trial, ", "trial-ordered, "), ("theo trial &", "trial-ordered &"), ("xáo trộn, ", "shuffled, "), ("không khớp, ", "mismatch, "),
    ("\\multicolumn{4}{c}{Dòng theo trial}", "\\multicolumn{4}{c}{Trial-ordered stream}"),
    ("\\multicolumn{4}{c}{Không khớp}", "\\multicolumn{4}{c}{Mismatch}"),
    ("Cấu hình & đầy đủ & trung vị & [nhỏ nhất, lớn nhất]", "Configuration & full & median & [min, max]"),
    ("& đầy đủ & trung vị & [nhỏ nhất, lớn nhất]", "& full & median & [min, max]"),
    ("Kiểm xác nhận trên phiên 2--3 (Accuracy). Cột KaPA là Accuracy trên dòng theo trial, các cột còn lại là KaPA trừ đối thủ theo dự đoán ở Bảng~\\ref{tab:predict}. In đậm: xác nhận dự đoán ($p_{\\mathrm{Holm}} < 0{,}05$, $M = 84$, đúng chiều).",
     "Confirmatory test on sessions 2--3 (Accuracy). Column KaPA is Accuracy on the trial-ordered stream, and the other columns are KaPA minus the competitor of the predictions in Table~\\ref{tab:predict}. Bold: prediction confirmed ($p_{\\mathrm{Holm}} < 0{,}05$, $M = 84$, predicted sign)."),
    ("H2 (không khớp)", "H2 (mismatch)"),
    ("Cấu hình & KaPA & BN-Adapt & HMM cố định & LDS & OATTA & khối 2--16 & trial ngắn 8 & 32 cửa sổ đầu",
     "Configuration & KaPA & BN-Adapt & fixed HMM & LDS & OATTA & blocks 2--16 & truncated 8 & first 32"),
    ("Số cấu hình xác nhận", "Configurations confirmed"), (", phiên 2, ", ", session 2, "), (", phiên 3, ", ", session 3, "),
    (('Thời gian lọc trên Raspberry Pi 4 và trên CPU của HPC ($\\mu$s/cửa sổ).\\tabnote{Một luồng, bản '
      'cài đặt Python thuần, trung vị của 7 lần chạy, dòng kiểm thử đầu tiên với EEGNet. Không gồm '
      'lượt lan truyền thuận của mạng.}'),
     ('Filtering time on the Raspberry Pi 4 and on the HPC CPU ($\\mu$s/window).\\tabnote{One thread, '
      'pure Python implementation, median of 7 runs, first test stream with EEGNet. The forward pass '
      'of the network is excluded.}')),
    ("Bộ lọc &", "Filter &"), ("HMM cố định &", "Fixed HMM &"),
    (('Thời gian lan truyền thuận một batch 32 cửa sổ trên Raspberry Pi 4 (ms/batch).\\tabnote{Cấu '
      'hình SEED (62 kênh, 512 mẫu), trung vị của 7 tiến trình, mỗi tiến trình 30 lần lặp. Trong '
      'ngoặc là phần tăng so với không thích nghi.}'),
     ('Forward-pass time of one batch of 32 windows on the Raspberry Pi 4 (ms/batch).\\tabnote{SEED '
      'configuration (62 channels, 512 samples), median of 7 processes, each with 30 repetitions. In '
      'parentheses is the increase relative to No-TTA.}')),
    ("Mạng & Luồng & Không thích nghi & BN-Adapt & CumBN", "Network & Threads & No-TTA & BN-Adapt & CumBN"),
    # 2026-11-29: tieu de ngan + \tabnote (ghi chu duoi bang)
    ('Accuracy của KaPA và chênh lệch KaPA trừ đối thủ trên phiên 1.\\tabnote{Giá trị lấy trung bình qua seed rồi qua người. Mọi bộ lọc đặt sau CumBN. In đậm: có ý nghĩa sau Holm (họ chính $M = 272$, họ không khớp $M = 136$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}',
     'Accuracy of KaPA and differences KaPA minus competitor on session 1.\\tabnote{Values are averaged over seeds and then over people. All filters are placed after CumBN. Bold: significant after Holm correction (main family $M = 272$, mismatch family $M = 136$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}'),
    ('KaPA trừ OATTA-LLR trên các dạng dòng thăm dò (Accuracy).\\tabnote{CumBN được chạy lại trên đúng thứ tự cửa sổ của từng dạng dòng, tham số chọn trên dòng kiểm định theo trial. In nghiêng: Wilcoxon theo người $p < 0{,}05$ chưa hiệu chỉnh. Ở hàng cuối, in đậm là có ý nghĩa sau Holm ($M = 48$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}',
     'KaPA minus OATTA-LLR on the probing stream types (Accuracy).\\tabnote{CumBN is rerun on exactly the window order of each stream type, and parameters are selected on trial-ordered validation streams. Italic: per-person Wilcoxon uncorrected $p < 0.05$. In the last row, bold means significant after Holm correction ($M = 48$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}'),
    ('KaPA trừ bản cắt bỏ trễ hai trên các dạng dòng thăm dò (Accuracy).\\tabnote{CumBN được chạy lại trên đúng thứ tự cửa sổ của từng dạng dòng, tham số chọn trên dòng kiểm định theo trial. In nghiêng: Wilcoxon theo người $p < 0{,}05$ chưa hiệu chỉnh. Ở hàng cuối, in đậm là có ý nghĩa sau Holm ($M = 48$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}',
     'KaPA minus the lag-2 ablation on the probing stream types (Accuracy).\\tabnote{CumBN is rerun on exactly the window order of each stream type, and parameters are selected on trial-ordered validation streams. Italic: per-person Wilcoxon uncorrected $p < 0.05$. In the last row, bold means significant after Holm correction ($M = 48$). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}'),
    ('KaPA trừ OATTA-LLR chọn trên lưới đầy đủ hoặc trên lưới con (Accuracy).\\tabnote{KaPA dùng 48 tổ hợp. OATTA-LLR được chọn trên lưới đầy đủ 288 tổ hợp hoặc trên 100 lưới con ngẫu nhiên 48 tổ hợp. Cột $+$/$-$ đếm số lưới con có Wilcoxon $p < 0{,}05$ chưa hiệu chỉnh theo chiều KaPA cao hơn hoặc thấp hơn. In nghiêng: lưới đầy đủ có $p < 0{,}05$ chưa hiệu chỉnh.}',
     'KaPA minus OATTA-LLR selected on the full grid or on subgrids (Accuracy).\\tabnote{KaPA uses 48 combinations. OATTA-LLR is selected on the full grid of 288 combinations or on 100 random subgrids of 48 combinations. Column $+$/\\textminus{} counts the subgrids with uncorrected Wilcoxon $p < 0.05$ in the direction of KaPA higher or lower. Italic: the full grid has uncorrected $p < 0.05$.}'),
    ('Kiểm xác nhận trên phiên 2--3 (Accuracy).\\tabnote{Cột KaPA là Accuracy trên dòng theo trial, các cột còn lại là KaPA trừ đối thủ theo dự đoán ở Bảng~\\ref{tab:predict}. In đậm: xác nhận dự đoán ($p_{\\mathrm{Holm}} < 0{,}05$, $M = 84$, đúng chiều). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}',
     'Confirmatory test on sessions 2--3 (Accuracy).\\tabnote{Column KaPA is Accuracy on the trial-ordered stream, and the other columns are KaPA minus the competitor of the predictions in Table~\\ref{tab:predict}. Bold: prediction confirmed ($p_{\\mathrm{Holm}} < 0.05$, $M = 84$, predicted sign). E = EEGNet, D = DeepConvNet, S = ShallowConvNet.}'),
]
M.sort(key=lambda p: -len(p[0]))
VN_EXTRA = re.compile(r"\b(theo|trial ngắn|khối|xáo trộn|không khớp|dòng)\b")
VN = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
bad = 0
for f in ("tab_main.tex", "tab_app.tex", "tab_confirm.tex", "tab_cost.tex"):
    s = open(os.path.join(VI, f), encoding="utf-8").read()
    for o, n in M:
        s = s.replace(o, n)
    s = "% [EN] Dich tu vi/" + f + " boi scripts/analysis/access_tab_en.py -- khong sua tay.\n" + s.replace("{,}", ".").replace("$-$", "\\textminus{}").replace("\\textit{\\textminus{}", "\\textit{$-$")
    left = [l for l in s.split("\n") if (VN.search(l) or VN_EXTRA.search(l)) and not l.lstrip().startswith("%")]
    for l in left:
        print(f, "CON CHU VIET:", l[:160]); bad += 1
    open(os.path.join(EN, f), "w", encoding="utf-8").write(s)
print("[SUCCESS]" if not bad else f"[LOI] {bad} dong")
sys.exit(1 if bad else 0)
