"""
seed_dataset.py -- Loader SEED (SJTU) rieng cho du an, KHONG dung class Seed cua EEGain
(class do hardcode sfreq=1000 trong khi Preprocessed_EEG la 200 Hz, va doc channel-order.xlsx).

Du lieu: <root>/Preprocessed_EEG/{subj}_{yyyymmdd}.mat, moi file 15 bien `<prefix>_eeg1..15`,
moi bien (62 kenh, T mau) o 200 Hz. Nhan: <root>/label.mat ['label'] = 15 gia tri trong {-1,0,1},
chung cho moi nguoi va moi phien. Phien k = file co ngay thu k (sap xep theo ngay) cua nguoi do.

Tien xu ly (giu dong nhat voi DEAP trong bai: 128 Hz, notch 50 Hz, cua so 4 s khong chong):
    200 Hz --resample_poly(16, 25)--> 128 Hz  (co loc chong chong pho)
    notch 50 Hz (iirnotch Q=30, filtfilt)
    cat cua so 4 s = 512 mau, bo phan du cuoi trial
Nhan: -1/0/1 -> 0/1/2 (negative/neutral/positive).

SEED-IV (dataset="SEED_IV"): <root>/eeg_raw_data/{phien}/{subj}_{yyyymmdd}.mat, 24 trial `<prefix>_eeg1..24`,
62 kenh, 200 Hz (kiem: trial 48-259 s, khop do dai video). Nhan 4 lop (0 neutral, 1 sad, 2 fear, 3 happy)
KHAC NHAU GIUA 3 PHIEN, chung cho moi nguoi, chep nguyen van tu <root>/ReadMe.txt (SEED_IV_LABELS).
Phien k cua SEED-IV = thu muc eeg_raw_data/k (khong suy tu ngay).

Giao dien giong EEGain EEGDataset (__get_subject_ids__/__get_subject__) de dung lai
EEGDataloader.loso() (chia validation theo nguoi, z-score theo mien nguon).
__get_subject__ tra ({trial: (n_win, 1, 62, 512) float32}, {trial: nhan}), co cache trong RAM.
"""
import glob
import os
import re

import numpy as np
import scipy.io as sio
from scipy.signal import filtfilt, iirnotch, resample_poly

SFREQ_RAW = 200
SFREQ = 128
WINDOW_S = 4
N_CHANNELS = 62


SEED_IV_LABELS = {  # ReadMe.txt cua SEED-IV, chep nguyen van
    1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}
N_CLASSES = {"SEED": 3, "SEED_IV": 4}
DEFAULT_ROOT = {"SEED": os.path.join(os.environ.get("KAPA_DATA", "data"), "SEED"), "SEED_IV": os.path.join(os.environ.get("KAPA_DATA", "data"), "SEED_IV")}


class SEEDRaw:
    def __init__(self, root, session=1, notch=50.0, max_subjects=None, dataset="SEED"):
        if dataset not in N_CLASSES:
            raise ValueError(f"dataset phai la {sorted(N_CLASSES)}")
        self.dataset = dataset
        self.root = root
        self.session = int(session)
        self.notch = notch
        if dataset == "SEED_IV":
            self._init_seed_iv(max_subjects)
            return
        files = sorted(glob.glob(os.path.join(root, "Preprocessed_EEG", "*_*.mat")))
        by_subj = {}
        for f in files:
            m = re.match(r"^(\d+)_(\d{8})\.mat$", os.path.basename(f))
            if m:
                by_subj.setdefault(int(m.group(1)), []).append((m.group(2), f))
        if not by_subj:
            raise FileNotFoundError(f"Khong tim thay file SEED trong {root}/Preprocessed_EEG")
        self.files = {}
        for s, lst in sorted(by_subj.items()):
            lst.sort()
            if len(lst) < self.session:
                raise RuntimeError(f"Nguoi {s} chi co {len(lst)} phien, khong co phien {self.session}")
            self.files[s] = lst[self.session - 1][1]
        if max_subjects:
            self.files = dict(list(self.files.items())[:max_subjects])
        lab = sio.loadmat(os.path.join(root, "label.mat"))["label"].ravel().astype(int)
        if lab.shape[0] != 15 or set(lab.tolist()) != {-1, 0, 1}:
            raise RuntimeError(f"label.mat khong hop le: {lab}")
        self.labels = {i + 1: int(v) + 1 for i, v in enumerate(lab)}  # trial 1..15 -> 0/1/2
        self.n_trials = 15
        self._common_init()

    def _init_seed_iv(self, max_subjects):
        if self.session not in SEED_IV_LABELS:
            raise RuntimeError(f"SEED-IV khong co phien {self.session}")
        files = sorted(glob.glob(os.path.join(self.root, "eeg_raw_data", str(self.session), "*_*.mat")))
        self.files = {}
        for f in files:
            m = re.match(r"^(\d+)_(\d{8})\.mat$", os.path.basename(f))
            if m:
                s = int(m.group(1))
                if s in self.files:
                    raise RuntimeError(f"Nguoi {s} co hon mot file trong phien {self.session}")
                self.files[s] = f
        if sorted(self.files) != list(range(1, 16)):
            raise RuntimeError(f"SEED-IV phien {self.session}: nguoi {sorted(self.files)} != 1..15")
        self.files = dict(sorted(self.files.items()))
        if max_subjects:
            self.files = dict(list(self.files.items())[:max_subjects])
        self.labels = {i + 1: int(v) for i, v in enumerate(SEED_IV_LABELS[self.session])}  # trial 1..24
        self.n_trials = 24
        self._common_init()

    def _common_init(self):
        self.n_classes = N_CLASSES[self.dataset]
        if set(self.labels.values()) != set(range(self.n_classes)):
            raise RuntimeError(f"Nhan khong du {self.n_classes} lop: {self.labels}")
        self._cache = {}
        if self.notch:
            self._b, self._a = iirnotch(self.notch, 30.0, fs=SFREQ)

    def __get_subject_ids__(self):
        return list(self.files.keys())

    def _trial_keys(self, mat_vars):
        keys = {}
        for name in mat_vars:
            m = re.match(r"^.+_eeg(\d+)$", name)
            if m:
                keys[int(m.group(1))] = name
        if sorted(keys) != list(range(1, self.n_trials + 1)):
            raise RuntimeError(f"Ten bien trial khong du 1..{self.n_trials}: {sorted(keys)}")
        return keys

    def _preprocess(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] != N_CHANNELS:
            raise RuntimeError(f"So kenh {x.shape[0]} != {N_CHANNELS}")
        x = resample_poly(x, 16, 25, axis=1)  # 200 -> 128 Hz
        if self.notch:
            x = filtfilt(self._b, self._a, x, axis=1)
        win = SFREQ * WINDOW_S
        n = x.shape[1] // win
        x = x[:, : n * win].reshape(N_CHANNELS, n, win).transpose(1, 0, 2)  # (n, 62, 512)
        return x[:, None].astype(np.float32)

    def __get_subject__(self, subject_index):
        s = int(subject_index)
        if s not in self._cache:
            path = self.files[s]
            names = [v[0] for v in sio.whosmat(path)]
            keys = self._trial_keys(names)
            mat = sio.loadmat(path, variable_names=list(keys.values()))
            data = {t: self._preprocess(mat[keys[t]]) for t in range(1, self.n_trials + 1)}
            self._cache[s] = (data, dict(self.labels))
        data, labels = self._cache[s]
        return dict(data), dict(labels)
