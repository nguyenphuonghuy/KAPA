"""Logic dung chung cho cac thi nghiem TTA (No-TTA | BN-Adapt | TENT) tren EEGNet.

Dung boi run_tta_dreamer.py va run_tta_amigos.py. Bam sat phuong phap trong paper
"Test-Time Adaptation for Cross-Subject EEG Emotion Recognition" (ICTA 2026).
"""

import torch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from eegain.models import DeepConvNet, EEGNet, ShallowConvNet

_MODEL_REGISTRY = {
    "eegnet": EEGNet,
    "deepconvnet": DeepConvNet,
    "shallowconvnet": ShallowConvNet,
}


def model_fn(device, channels, num_classes=2, dropout_rate=0.5, sampling_r=128, window=4,
             model_name="eegnet"):
    model_cls = _MODEL_REGISTRY.get(model_name.lower())
    if model_cls is None:
        raise ValueError(
            f"model_name khong ho tro: {model_name!r} (chi ho tro {sorted(_MODEL_REGISTRY)})"
        )
    model = model_cls(
        num_classes=num_classes,
        channels=channels,
        dropout_rate=dropout_rate,
        sampling_r=sampling_r,
        window=window,
    )
    return model.to(device)


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = loss_fn(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        all_preds.extend(torch.argmax(out, dim=1).detach().cpu().tolist())
        all_labels.extend(y.detach().cpu().tolist())
    return accuracy_score(all_labels, all_preds)


def evaluate(model, loader, device, keep_bn_train=False):
    """keep_bn_train=True: giu BN o train mode - dung cho danh gia BN-Adapt."""
    if not keep_bn_train:
        model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            all_preds.extend(torch.argmax(out, dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return all_preds, all_labels


def compute_metrics(preds, labels):
    return (
        accuracy_score(labels, preds),
        f1_score(labels, preds, average="macro", zero_division=0),
        balanced_accuracy_score(labels, preds),
    )


def apply_bn_adapt(model):
    """BN-Adapt: uoc luong lai BN stats tu test batch. Khong backprop, khong update weight."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()
            m.momentum = None
    return model


def entropy_loss(logits):
    p = F.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-8)).sum(dim=1).mean()


def apply_tent(model, test_loader, device, lr=1e-3, steps=1):
    """TENT: minimize prediction entropy, chi update BN affine params (gamma, beta)."""
    model.eval()
    # [FIX 2026-10-03] Dong bang TOAN BO tham so TRUOC, chi mo lai BN affine o
    # duoi -- truoc day khong dong bang nen backward() van lan truyen gradient
    # qua toan bo backbone/classifier (dung thua, lam sai so do computational
    # cost) du optimizer chi step tren BN. Dong bang tat ca o dau moi lan goi
    # cung loai bo rui ro "ro ri" requires_grad giua cac phuong phap TTA goi
    # lien tiep tren CUNG mot doi tuong model trong vong lap method cua
    # run_tta_*.py (vd SHOT chay truoc do co the de lai cau hinh requires_grad
    # khac tren model.blocks).
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()
            m.momentum = 0.1
            m.requires_grad_(True)
            params += list(m.parameters())
    if not params:
        print("[WARN] TENT: khong tim thay BN params.")
        return model
    optimizer = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        for x, _ in test_loader:
            x = x.to(device)
            loss = entropy_loss(model(x))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


# T3A (Test-Time Template Adjuster)
# Adapted tu domainbed/adapt_algorithms.py::T3A (Iwasawa & Matsuo, NeurIPS 2021,
# https://github.com/matsuolab/T3A). Co che HOAN TOAN khac BN-Adapt/TENT: khong
# backprop, khong dung/sua Batch Normalization -- chi dieu chinh "class template"
# (prototype) trong khong gian dac trung bang embedding cua du lieu test khong nhan
# (pseudo-label lay tu classifier GOC, khong doi trong suot qua trinh thich nghi).
#
# Khac biet so voi code goc DomainBed (can luu y neu dua vao paper -- xem thao
# luan causal-online vs transductive cho TENT trong paper, van de tuong tu ap
# dung o day):
#   1. EEGNet khong co san thuoc tinh `featurizer`/`classifier` tach roi nhu
#      DomainBed Algorithm base class -- tu tach lai tu `model.blocks` (featurizer)
#      va `model.classifierBlock[0]` (Linear cuoi, bias=False, TRUOC lop Softmax
#      noi trong forward() cua EEGNet -- dung truc tiep Linear.weight de tranh
#      double-softmax khi tinh entropy).
#   2. `apply_t3a()` duoi day dung protocol BATCH/TRANSDUCTIVE giong voi protocol
#      chinh cua BN-Adapt/TENT trong paper (Muc "Chien luoc TTA"): thich nghi
#      (mo rong support pool) qua TOAN BO batch cua test_loader TRUOC, roi du
#      doan lai tren toan bo du lieu bang prototype CUOI CUNG. Day KHONG phai
#      phien ban "vua thich nghi vua du doan cung batch" cua code goc DomainBed
#      (phien ban goc du doan mot diem NGAY SAU KHI diem do da duoc them vao pool,
#      nen cung khong hoan toan nhan qua/causal du duoc goi la "online adaptation").
#      Neu can so sanh cong bang voi BN-Adapt/TENT trong Bang 1-3 hien co, dung
#      ham nay (transductive). Neu can bien the nhan qua nghiem ngat (giong
#      causal_online_tent.py), can viet ham rieng du doan TRUOC khi them diem do
#      vao pool -- CHUA lam o day.
#   3. filter_K KHONG duoc quet/chon theo validation (khac benchmark goc, ho quet
#      filter_K trong {1,5,20,50,100,-1} va bao cao gia tri tot nhat -- gan nhu
#      oracle selection). De nhat quan voi nguyen tac "khong tinh chinh sieu tham
#      so rieng cho tung bo du lieu" da neu trong Muc Phuong phap luan, ham nay
#      dung MOT gia tri filter_K co dinh, khai bao truoc (mac dinh -1: giu toan
#      bo support, khong loc) cho tat ca cau hinh.


def _softmax_entropy(logits):
    p = F.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-8)).sum(dim=1)


def _t3a_featurize(model, x):
    z = model.blocks(x)
    return z.view(z.size(0), -1)


class T3AState:
    """Trang thai T3A cho MOT fold/subject (support pool). Tao moi cho moi lan
    goi apply_t3a() -- khong can ham reset() rieng nhu code goc vi khong tai su
    dung giua cac fold."""

    def __init__(self, model, num_classes, filter_K=-1):
        linear = model.classifierBlock[0]
        if not (isinstance(linear, nn.Linear) and linear.bias is None):
            raise RuntimeError(
                "T3A can lop cuoi la nn.Linear(bias=False) (dung EEGNet.classifier_block "
                "chuan cua eegain) -- kien truc hien tai khong khop."
            )
        with torch.no_grad():
            warmup_supports = linear.weight.data.clone()          # (C, feat_dim)
            warmup_logits = warmup_supports @ warmup_supports.T    # (C, C)
        self.supports = warmup_supports
        self.labels = F.one_hot(warmup_logits.argmax(1), num_classes).float()
        self.ent = _softmax_entropy(warmup_logits)
        self.num_classes = num_classes
        self.filter_K = filter_K
        self._classifier_weight = linear.weight  # co dinh trong suot qua trinh thich nghi

    def adapt_batch(self, z):
        """Them embedding batch z (da featurize) vao support pool, pseudo-label
        tu classifier GOC (khong doi)."""
        logits = z @ self._classifier_weight.T
        yhat = F.one_hot(logits.argmax(1), self.num_classes).float()
        ent = _softmax_entropy(logits)
        self.supports = torch.cat([self.supports, z])
        self.labels = torch.cat([self.labels, yhat])
        self.ent = torch.cat([self.ent, ent])

    def _select_supports(self):
        y_hat = self.labels.argmax(dim=1)
        idx_all = torch.arange(len(self.ent), device=self.ent.device)
        keep = []
        for c in range(self.num_classes):
            mask = y_hat == c
            if self.filter_K == -1:
                keep.append(idx_all[mask])
                continue
            order = torch.argsort(self.ent[mask])
            keep.append(idx_all[mask][order][: self.filter_K])
        keep = torch.cat(keep)
        return self.supports[keep], self.labels[keep]

    def classify(self, z):
        """Phan loai embedding z bang prototype hien tai (sau khi loc entropy).
        Tra ve diem tuong dong (khong phai xac suat) -- argmax de lay du doan."""
        supports, labels = self._select_supports()
        supports = F.normalize(supports, dim=1)
        weights = supports.T @ labels          # (feat_dim, C) -- prototype moi lop
        weights = F.normalize(weights, dim=0)
        return z @ weights                     # (batch, C)


def apply_t3a(model, test_loader, device, filter_K=-1):
    """T3A: thich nghi qua toan bo test_loader (transductive, xem ghi chu o tren),
    tra ve (preds, labels) truc tiep -- KHONG dung evaluate()/model(x) nhu
    BN-Adapt/TENT vi T3A khong phai mot phep bien doi tren `model` (khong sua
    trong so/BN, chi xay prototype rieng trong khong gian dac trung)."""
    model.eval()
    state = T3AState(model, num_classes=model.n_classes, filter_K=filter_K)

    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            z = _t3a_featurize(model, x)
            state.adapt_batch(z)

        all_preds, all_labels = [], []
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            z = _t3a_featurize(model, x)
            scores = state.classify(z)
            all_preds.extend(torch.argmax(scores, dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return all_preds, all_labels


# LAME (Laplacian Adjusted Maximum-likelihood Estimation)
# Adapted tu src/adaptation/lame.py (Boudiaf et al., CVPR 2022, "Parameter-free
# Online Test-Time Adaptation", https://github.com/fiveai/LAME). Co che khac
# CA BN-Adapt/TENT lan T3A: khong sua tham so mo hinh, khong xay prototype rieng
# -- chi dieu chinh TRUC TIEP phan phoi xac suat dau ra qua Laplacian smoothing
# tren do thi tuong dong dac trung trong TUNG batch kiem thu (khong lan truyen
# nguoc, khong trang thai tich luy qua batch).
#
# Khac biet so voi code goc can luu y neu dua vao paper:
#   1. `probas` lay truc tiep tu `model.classifierBlock(z)` (EEGNet da wrap san
#      Softmax trong classifierBlock, xem __init__.py -- khac code goc dung mot
#      model wrapper tra ve dict {"probas":...} rieng).
#   2. Affinity dung DUNG cau hinh "best" chinh thuc cua repo goc (xem
#      configs/method/best/LAME/overall_best.yaml): kernel rbf, knn=5, sigma
#      TINH TU DU LIEU theo khoang cach trung binh den lang gieng thu-k trong
#      CHINH batch dang xet (code goc cung bo qua tham so LAME_SIGMA co dinh o
#      buoc nay -- xem class rbf_affinity.__call__). filter/affinity KHONG
#      duoc quet rieng theo dataset, dung nguyen tac nhu T3A o tren.
#   3. Ap dung DOC LAP tung batch (giong BN-Adapt), vi moi batch trong protocol
#      chinh cua bai bao (Muc "Chien luoc TTA") da la mot don vi thich nghi-
#      danh gia hoan chinh (n_b=32 cua so) -- KHONG tich luy do thi tuong dong
#      qua nhieu batch nhu T3A tich luy support pool, vi Laplacian smoothing
#      von duoc thiet ke cho MOT do thi tai mot thoi diem (transductive trong
#      pham vi batch), khong phai mot trang thai online lien tuc.


def _lame_affinity_rbf(z_norm, knn):
    """rbf kNN affinity, khop cong thuc goc (rbf_affinity trong lame.py): sigma
    tinh tu khoang cach trung binh den lang gieng thu-k (bao gom ca chinh no o
    hang dau, dung y het code goc), KHONG dung tham so sigma co dinh."""
    n = z_norm.size(0)
    dist = torch.cdist(z_norm, z_norm, p=2)  # (n, n)
    n_neighbors = min(knn, n)
    kth_dist = dist.topk(n_neighbors, dim=-1, largest=False).values[:, -1]  # (n,)
    sigma = kth_dist.mean().clamp_min(1e-8)  # clamp de tranh chia 0 khi batch qua nho (n<=1)
    return torch.exp(-(dist ** 2) / (2 * sigma ** 2))


def _lame_laplacian_optimization(unary, kernel, bound_lambda=1.0, max_steps=100, tol=1e-8):
    """Bound-optimization (concave-convex procedure) giai objective LAME, khop
    ham laplacian_optimization() trong code goc (dung ca cong thuc energy E de
    kiem tra hoi tu)."""
    Y = (-unary).softmax(dim=-1)
    old_e = float("inf")
    for i in range(max_steps):
        pairwise = bound_lambda * (kernel @ Y)
        Y = (-unary + pairwise).softmax(dim=-1)
        e = (unary * Y - bound_lambda * pairwise * Y + Y * torch.log(Y.clamp_min(1e-20))).sum().item()
        # BUG DA SUA (phat hien qua kiem tra nghiem ngat, doi chieu voi code goc
        # fiveai/LAME): thieu dieu kien "i > 1" truoc khi kiem tra hoi tu khien
        # inf <= inf (True trong IEEE-754) luon dung ngay o vong lap dau tien,
        # bat ke gia tri e thuc te -- chi chay DUNG 1 buoc CCCP thay vi lap den
        # hoi tu. Dieu kien "i > 1" khop chinh xac ham laplacian_optimization()
        # trong code goc.
        if i > 1 and abs(e - old_e) <= tol * abs(old_e):
            break
        old_e = e
    return Y


# SHOT (Source Hypothesis Transfer)
# Adapted tu Liang, Hu, Wang, Feng, "Do We Really Need to Access the Source
# Data? Source Hypothesis Transfer for Unsupervised Domain Adaptation", ICML
# 2020. Co che: dong bang classifier (hypothesis), chi cap nhat feature
# extractor (model.blocks) qua gradient, toi thieu hoa dong thoi (1) Information
# Maximization (IM) loss -- entropy tung mau + "diversity" (am entropy cua xac
# suat trung binh ca batch, khuyen khich du doan khong sup do ve 1 lop) -- va
# (2) cross-entropy voi pseudo-label tu weighted k-means 2 vong (centroid khoi
# tao bang trong so softmax, gan nhan cung, tinh lai centroid, gan nhan cuoi).
#
# Khac biet so voi code goc can luu y:
#   1. Nhu T3A/LAME, dung quy uoc kien truc-vo-quan model.blocks/classifierBlock
#      thay vi featurizer/classifier rieng cua code goc.
#   2. Vi classifierBlock cua EEGNet da gom san Softmax (xem ghi chu dau file),
#      "logits" that su la xac suat da chuan hoa; entropy duoc tinh TRUC TIEP
#      tren xac suat nay (_probs_entropy), KHONG goi lai entropy_loss() (ham do
#      danh rieng cho dau vao logits chua qua softmax, dung boi apply_tent()).
#   3. Protocol batch/transductive giong TENT (Muc "Chien luoc TTA" cua paper):
#      1 epoch duy nhat qua toan bo test_loader, KHONG quet nhieu epoch nhu
#      benchmark goc (thuong 15+ epoch tren Office-Home) -- de nhat quan voi
#      nguyen tac "khong tinh chinh rieng tung cau hinh".
#   4. Pseudo-label (buoc k-means 2 vong) duoc tinh MOT LAN truoc khi cap nhat
#      gradient (dung dac trung tu mo hinh TRUOC khi thich nghi), khong cap
#      nhat lai giua chung cua epoch -- khop dung Algorithm 1 cua paper goc
#      (pseudo-label tinh truoc, co dinh trong 1 epoch cap nhat).
#   5. beta=0.3 (he so trong so CE voi pseudo-label) la gia tri mac dinh cua
#      paper goc, khong tinh chinh rieng.


def _probs_entropy(p):
    """Entropy TRUC TIEP tren xac suat p (p da qua softmax, p.sum(dim=1)==1).
    Khac entropy_loss() o tren (nhan dau vao la logits CHUA qua softmax)."""
    return -(p * torch.log(p.clamp_min(1e-8))).sum(dim=1)


def apply_shot(model, test_loader, device, lr=1e-3, beta=0.3):
    model.eval()
    for m in model.blocks.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()
            m.momentum = 0.1
    for p in model.blocks.parameters():
        p.requires_grad_(True)
    for p in model.classifierBlock.parameters():
        p.requires_grad_(False)

    # Vong 1: trich dac trung + xac suat TRUOC khi thich nghi (khong grad).
    all_z, all_p = [], []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            z = _t3a_featurize(model, x)
            all_z.append(z)
            # [FIX 2026-10-03] classifierBlock tra logits tho, can softmax.
            all_p.append(F.softmax(model.classifierBlock(z), dim=1))
    Z = torch.cat(all_z)
    P = torch.cat(all_p)
    num_classes = model.n_classes

    # Weighted k-means 2 vong de tinh pseudo-label (Algorithm 1, SHOT).
    weight_sum = P.sum(0).clamp_min(1e-8).unsqueeze(1)
    centroid0 = (P.T @ Z) / weight_sum
    z_norm = F.normalize(Z, dim=1)
    sim0 = z_norm @ F.normalize(centroid0, dim=1).T
    pseudo0 = F.one_hot(sim0.argmax(1), num_classes).float()
    count1 = pseudo0.sum(0).clamp_min(1e-8).unsqueeze(1)
    centroid1 = (pseudo0.T @ Z) / count1
    sim1 = z_norm @ F.normalize(centroid1, dim=1).T
    pseudo_labels = sim1.argmax(1).detach()  # (N,) co dinh, dung ca epoch cap nhat

    # Vong 2: cap nhat model.blocks qua IM loss + CE voi pseudo-label co dinh.
    optimizer = torch.optim.Adam(model.blocks.parameters(), lr=lr)
    offset = 0
    for x, _ in test_loader:
        bs = x.size(0)
        x = x.to(device)
        z = _t3a_featurize(model, x)
        # [FIX 2026-10-03] classifierBlock tra logits tho, can softmax.
        probs = F.softmax(model.classifierBlock(z), dim=1)
        ent = _probs_entropy(probs).mean()
        mean_p = probs.mean(0)
        div = (mean_p * torch.log(mean_p.clamp_min(1e-8))).sum()  # = -H(mean_p)
        im_loss = ent + div
        batch_pseudo = pseudo_labels[offset: offset + bs]
        ce = F.nll_loss(torch.log(probs.clamp_min(1e-8)), batch_pseudo)
        loss = im_loss + beta * ce
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        offset += bs

    for p in model.classifierBlock.parameters():
        p.requires_grad_(True)

    # Vong 3: du doan cuoi cung voi mo hinh da thich nghi (BN van o che do
    # train, dung thong ke batch hien tai, giong quy uoc BN-Adapt/TENT).
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            # [FIX 2026-10-03] model(x) tra logits tho; argmax bat bien voi
            # softmax nen ve mat du doan khong doi, nhung van ap dung softmax
            # de giu nhat quan voi quy uoc "probs" dung trong toan bo ham nay.
            probs = F.softmax(model(x), dim=1)
            all_preds.extend(torch.argmax(probs, dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return all_preds, all_labels


# ETA (Efficient Test-time Adaptation)
# Adapted tu Niu, Wu, Zhang, Chen, Zheng, Zhao, Tan, "Efficient Test-Time Model
# Adaptation without Forgetting", ICML 2022. Paper goc de xuat EATA = ETA +
# so hang chong-quen dua tren Fisher information (uoc luong tu mot tap nho
# du lieu NGUON CO NHAN). Ham duoi day cai dat ETA -- phien ban ablation cua
# chinh paper goc, KHONG co so hang Fisher -- vi hai ly do: (1) eval_tta_v2.py
# (script goi ham nay) chi nap du lieu test khong nhan cua tung fold, giong
# het eval_t3a_lame.py, khong tai tao lai tap train nguon cua fold do; (2) vi
# protocol cua paper nay nap LAI checkpoint moi cho moi fold (khong thich nghi
# lien tuc qua nhieu fold/mien nhu kich ban "wild test-time adaptation stream"
# ma EATA huong toi), loi ich chong-quen cua so hang Fisher trong dung pham vi
# 1 fold bi gioi han. Vi vay KHONG goi la "EATA" trong code/ket qua/paper de
# tranh nhan dinh sai phuong phap day du.
#
# Hai co che chinh cua ETA duoc cai dat:
#   1. Loc mau tin cay: chi tinh entropy loss tren cac mau co entropy(x) < E0,
#      E0 = e0_coef * ln(C) (e0_coef=0.4, he so mac dinh cua paper).
#   2. Trong so nghich dao-entropy cho mau da loc: w(x) = 1/exp(E(x) - E0)
#      (Phuong trinh 8 trong paper, cho mau entropy thap trong so cao hon).
# Thanh phan "giam du thua mau" (redundancy reduction qua cosine similarity
# voi EMA dac trung) cua ban goc duoc TRIEN KHAI GAN DUNG o cap do BATCH (so
# sanh vector xac suat trung binh cua batch hien tai voi EMA xac suat trung
# binh cac batch da xu ly, momentum 0.9) thay vi cap do TUNG MAU nhu paper
# goc, do khong truy cap duoc source code goc de doi chieu chinh xac cong
# thuc cap-mau trong moi truong nay -- can luu y neu dua vao paper nhu mot
# phep xap xi, khong phai sao chep nguyen van thuat toan.


def apply_eta(model, test_loader, device, lr=1e-3, e0_coef=0.4, d_margin=0.05,
              ema_momentum=0.9):
    model.eval()
    # [FIX 2026-10-03] Dong bang toan bo truoc, chi mo BN affine (xem ghi chu
    # chi tiet trong apply_tent() o tren -- ly do giong het: tranh backward
    # lan truyen thua qua backbone/classifier va tranh ro ri requires_grad
    # giua cac phuong phap TTA goi lien tiep tren cung model).
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()
            m.momentum = 0.1
            m.requires_grad_(True)
    params = [p for m in model.modules()
              if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
              for p in m.parameters()]
    if not params:
        print("[WARN] ETA: khong tim thay BN params.")
        return [], []
    optimizer = torch.optim.Adam(params, lr=lr)

    num_classes = model.n_classes
    e0 = e0_coef * torch.log(torch.tensor(float(num_classes)))
    ema_mean_prob = None

    for x, _ in test_loader:
        x = x.to(device)
        # [FIX 2026-10-03] model(x) tra logits tho, can softmax truoc khi dung
        # nhu xac suat (entropy, cosine similarity, trong so nghich dao-entropy).
        probs = F.softmax(model(x), dim=1)
        ent = _probs_entropy(probs)
        reliable = ent < e0
        if reliable.sum() == 0:
            continue
        mean_prob_batch = probs.detach().mean(0)
        if ema_mean_prob is None:
            redundant = torch.zeros_like(reliable)
        else:
            cos_sim = F.cosine_similarity(
                probs.detach(), ema_mean_prob.unsqueeze(0).expand_as(probs), dim=1
            )
            redundant = cos_sim > (1 - d_margin)
        keep = reliable & (~redundant)
        if keep.sum() == 0:
            ema_mean_prob = (mean_prob_batch if ema_mean_prob is None
                              else ema_momentum * ema_mean_prob + (1 - ema_momentum) * mean_prob_batch)
            continue
        w = (1.0 / torch.exp(ent[keep] - e0)).detach()
        loss = (w * ent[keep]).sum() / w.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema_mean_prob = (mean_prob_batch if ema_mean_prob is None
                          else ema_momentum * ema_mean_prob + (1 - ema_momentum) * mean_prob_batch)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            probs = F.softmax(model(x), dim=1)
            all_preds.extend(torch.argmax(probs, dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return all_preds, all_labels


# SAR (Sharpness-Aware and Reliable Optimization)
# Adapted tu Niu, Wu, Zhang, Wen, Chen, Zhao, Tan, "Towards Stable Test-Time
# Adaptation in Dynamic Wild World", ICLR 2023. Co che: (1) loc mau tin cay
# giong ETA (entropy < E0 = 0.4*ln(C)), (2) chi cap nhat tham so affine cua BN
# (giong TENT/ETA, paper lap luan tham so nay it nguy co sup do hon toan bo
# backbone), (3) Sharpness-Aware Minimization (SAM): nhieu tham so theo huong
# gradient tang (buoc "ascent"), tinh lai gradient tai diem nhieu, roi cap
# nhat tham so GOC bang gradient do (buoc "descent") -- tim nghiem phang
# (flat minimum) on dinh hon so voi SGD/Adam thong thuong, (4) co che phuc
# hoi: theo doi EMA cua loss entropy; neu EMA giam duoi nguong (dau hieu sup
# do mo hinh -- du doan don dieu ve 1 lop), RESET tham so BN affine ve gia tri
# TRUOC KHI thich nghi (checkpoint goc cua fold).
#
# Khac biet so voi code goc can luu y: rho=0.05 (buoc nhieu SAM) va reset
# threshold=0.2 (nguong EMA entropy kich hoat reset) la gia tri mac dinh paper
# bao cao, KHONG tinh chinh rieng; vi khong truy cap duoc source code de doi
# chieu tung dong, day la cai dat theo dung nguyen ly thuat toan mo ta trong
# paper (Thuat toan 1), khong phai sao chep nguyen van.


def apply_sar(model, test_loader, device, lr=1e-3, e0_coef=0.4, rho=0.05,
              reset_threshold=0.2, ema_momentum=0.9):
    model.eval()
    # [FIX 2026-10-03] Dong bang toan bo truoc, chi mo BN affine (xem ghi chu
    # chi tiet trong apply_tent() o tren).
    for p in model.parameters():
        p.requires_grad_(False)
    bn_modules = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    for m in bn_modules:
        m.train()
        m.momentum = 0.1
        m.requires_grad_(True)
    params = [p for m in bn_modules for p in m.parameters()]
    if not params:
        print("[WARN] SAR: khong tim thay BN params.")
        return [], []
    optimizer = torch.optim.Adam(params, lr=lr)

    # [FIX 2026-10-03] source_state truoc day CHI luu affine weight/bias.
    # Nhung BN duoc dat o m.train() voi momentum=0.1 nen running_mean/
    # running_var CUNG troi theo thoi gian khi forward qua cac batch -- reset
    # "ve checkpoint truoc khi thich nghi" ma khong khoi phuc ca buffer nay la
    # khoi phuc KHONG day du (chi affine, con thong ke BN van bi lech). Luu
    # them running_mean/running_var/num_batches_tracked cho tung BN module.
    bn_buffer_source = [
        {
            "weight": m.weight.detach().clone(),
            "bias": m.bias.detach().clone(),
            "running_mean": m.running_mean.detach().clone() if m.running_mean is not None else None,
            "running_var": m.running_var.detach().clone() if m.running_var is not None else None,
            "num_batches_tracked": m.num_batches_tracked.detach().clone() if m.num_batches_tracked is not None else None,
        }
        for m in bn_modules
    ]

    def _reset_to_source():
        """Khoi phuc BN affine + buffer VE checkpoint truoc khi thich nghi, VA
        xoa trang thai Adam (exp_avg/exp_avg_sq) -- truoc day chi copy_() affine
        weight/bias, de lai running_mean/var da troi VA optimizer van giu
        momentum cu (lam buoc dau tien SAU reset khong thuc su xuat phat tu
        trang thai "sach" nhu checkpoint goc)."""
        with torch.no_grad():
            for m, src in zip(bn_modules, bn_buffer_source):
                m.weight.copy_(src["weight"])
                m.bias.copy_(src["bias"])
                if src["running_mean"] is not None:
                    m.running_mean.copy_(src["running_mean"])
                    m.running_var.copy_(src["running_var"])
                    m.num_batches_tracked.copy_(src["num_batches_tracked"])
        optimizer.state.clear()

    num_classes = model.n_classes
    e0 = e0_coef * torch.log(torch.tensor(float(num_classes)))
    ema_loss = None

    for x, _ in test_loader:
        x = x.to(device)

        # Buoc 1: gradient tai theta.
        # [FIX 2026-10-03] model(x) tra logits tho, can softmax truoc entropy.
        probs = F.softmax(model(x), dim=1)
        ent = _probs_entropy(probs)
        reliable = ent < e0
        if reliable.sum() == 0:
            continue
        loss1 = ent[reliable].mean()
        optimizer.zero_grad()
        loss1.backward()
        grad_norm = torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None)).clamp_min(1e-12)
        eps_list = []
        with torch.no_grad():
            for p in params:
                if p.grad is None:
                    eps_list.append(None)
                    continue
                eps = rho * p.grad / grad_norm
                p.add_(eps)
                eps_list.append(eps)

        # Buoc 2: gradient tai theta + eps (diem nhieu). QUAN TRONG: phai
        # backward() TRUOC khi khoi phuc theta -- do thi tinh gradient cua
        # loss2 duoc xay tu tham so da bi nhieu (theta+eps), nen sua tham so
        # in-place (sub_) TRUOC backward() se lam PyTorch autograd bao loi
        # version mismatch (RuntimeError: modified by an inplace operation).
        probs2 = F.softmax(model(x), dim=1)
        ent2 = _probs_entropy(probs2)
        # [FIX 2026-10-03] BUG phat hien qua audit: truoc day reliable2 = ent2
        # < e0 la mot mask DOC LAP voi `reliable` (buoc 1), trong khi SAR goc
        # dung GIAO (intersection) cua ca hai buoc loc -- chi giu mau vua tin
        # cay tai theta VUA tin cay tai theta+eps -- de tranh mau "sup do" (du
        # doan qua tu tin sau nhieu SAM) lam gradient buoc 2 bi sai lech.
        reliable2 = reliable & (ent2 < e0)
        if reliable2.sum() == 0:
            with torch.no_grad():
                for p, eps in zip(params, eps_list):
                    if eps is not None:
                        p.sub_(eps)
            optimizer.zero_grad()
            continue
        loss2 = ent2[reliable2].mean()
        optimizer.zero_grad()
        loss2.backward()
        # Khoi phuc theta GOC sau khi do thi backward da duoc tieu thu (SAM:
        # gradient tinh tai theta+eps nhung cap nhat ap dung cho theta goc).
        with torch.no_grad():
            for p, eps in zip(params, eps_list):
                if eps is not None:
                    p.sub_(eps)
        optimizer.step()

        batch_loss = loss2.detach()
        ema_loss = batch_loss if ema_loss is None else ema_momentum * ema_loss + (1 - ema_momentum) * batch_loss
        if ema_loss < reset_threshold:
            _reset_to_source()
            ema_loss = None

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            probs = F.softmax(model(x), dim=1)
            all_preds.extend(torch.argmax(probs, dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return all_preds, all_labels


# CoTTA (Continual Test-Time Adaptation)
# Adapted tu Wang, Fink, Van Gool, Dai, "Continual Test-Time Domain
# Adaptation", CVPR 2022. Co che: (1) mo hinh "teacher" la EMA cua trong so
# "student" (mo hinh dang cap nhat), dung de sinh pseudo-label on dinh hon,
# (2) pseudo-label trung binh qua nhieu phien ban tang cuong (augmentation-
# averaging) cua dau vao, (3) student cap nhat TOAN BO tham so (khac TENT/
# ETA/SAR chi cap nhat BN affine) qua cross-entropy mem voi pseudo-label cua
# teacher, (4) khoi phuc ngau nhien (stochastic restore): sau moi buoc cap
# nhat, voi xac suat nho cho tung phan tu tham so, khoi phuc gia tri do ve
# dung checkpoint NGUON ban dau, giam tich luy loi qua thoi gian.
#
# Khac biet so voi code goc can luu y:
#   1. Augmentation goc danh cho anh (color jitter, lat ngang...) khong ap
#      dung duoc cho tin hieu EEG. Thay bang bo tang cuong EEG don gian, giu
#      nhan (label-preserving): nhieu Gaussian cong them tin hieu, va dich
#      thoi gian (circular shift) mot so mau ngau nhien -- pho bien trong tai
#      lieu SSL/TTA cho EEG, KHONG phai tai hien chinh xac bo augmentation
#      cua ban goc.
#   2. Bo qua co che "confidence-gated augmentation" (chi tang cuong khi
#      teacher khong chac chan, de tiet kiem tinh toan) cua ban goc -- LUON
#      tang cuong de don gian hoa cai dat, khong anh huong tinh dung dan cua
#      co che trung binh pseudo-label, chi lam tang chi phi tinh toan.
#   3. alpha=0.999 (EMA teacher) va restore_prob=0.01 la gia tri mac dinh
#      paper bao cao, khong tinh chinh rieng.


def _eeg_augment(x, noise_std=0.05, max_shift=10):
    noise = torch.randn_like(x) * noise_std
    x_aug = x + noise
    shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
    if shift != 0:
        x_aug = torch.roll(x_aug, shifts=shift, dims=-1)
    return x_aug


def apply_cotta(model, test_loader, device, lr=1e-3, alpha=0.999,
                 restore_prob=0.01, n_aug=4, noise_std=0.05, max_shift=10):
    import copy

    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()
            m.momentum = 0.1

    source_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    teacher = copy.deepcopy(model)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    for m in teacher.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.train()

    for p in model.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for x, _ in test_loader:
        x = x.to(device)

        # [FIX 2026-10-03] teacher(x)/model(x) tra logits tho; phai softmax
        # TUNG lan goi TRUOC khi cong don trung binh (trung binh logits roi
        # moi softmax KHONG tuong duong trung binh xac suat tung view).
        with torch.no_grad():
            probs_sum = F.softmax(teacher(x), dim=1)
            for _ in range(n_aug):
                probs_sum = probs_sum + F.softmax(teacher(_eeg_augment(x, noise_std, max_shift)), dim=1)
            pseudo_probs = probs_sum / (n_aug + 1)

        student_probs = F.softmax(model(x), dim=1)
        loss = -(pseudo_probs * torch.log(student_probs.clamp_min(1e-8))).sum(dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for (name, p), tp in zip(model.named_parameters(), teacher.parameters()):
                tp.mul_(alpha).add_(p, alpha=1 - alpha)
            for name, p in model.named_parameters():
                mask = torch.rand_like(p) < restore_prob
                p[mask] = source_params[name][mask]

    # [FIX 2026-10-03] BUG phat hien qua audit: du doan cuoi cung truoc day lay
    # tu `model` (student) -- CoTTA goc (Wang et al., CVPR 2022) lay du doan tu
    # `teacher` (EMA cua student), on dinh hon vi la trung binh truot cua nhieu
    # buoc cap nhat, dung chinh vai tro "mo hinh xuat ra du doan" trong thuat
    # toan goc (student chi la mo hinh DANG duoc toi uu qua gradient).
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            probs = F.softmax(teacher(x), dim=1)
            all_preds.extend(torch.argmax(probs, dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return all_preds, all_labels


def apply_lame(model, test_loader, device, knn=5, bound_lambda=1.0, max_steps=100):
    """LAME: dieu chinh xac suat dau ra qua Laplacian smoothing DOC LAP tung
    batch (xem ghi chu o tren). Tra ve (preds, labels) truc tiep, giong apply_t3a
    -- KHONG dung evaluate()/model(x) vi LAME khong phai mot phep bien doi tren
    `model` (khong sua trong so/BN)."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            z = _t3a_featurize(model, x)
            # [FIX 2026-10-03] classifierBlock gio tra LOGITS THO (xem ghi chu
            # eegnet.py), phai tu ap dung softmax de co xac suat LAME can.
            probas = F.softmax(model.classifierBlock(z), dim=1)
            z_norm = F.normalize(z, dim=1)
            kernel = _lame_affinity_rbf(z_norm, knn=knn)
            unary = -torch.log(probas.clamp_min(1e-10))
            Y = _lame_laplacian_optimization(
                unary, kernel, bound_lambda=bound_lambda, max_steps=max_steps
            )
            all_preds.extend(torch.argmax(Y, dim=1).cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return all_preds, all_labels
