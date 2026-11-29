"""noniid_tta.py -- baseline TTA cho dong co tuong quan nhan (Pha 2, 2026-11-18).
Cai lai theo MA GOC (doc truc tiep, khong theo tri nho); moi ham nhan mo hinh nguon da nap checkpoint (eval)
va mot dong X (tensor, THU TU DONG), tra ve xac suat softmax (n, K) theo dung thu tu do. Chi BatchNorm2d
(ca ba mang EEGNet/DeepConvNet/ShallowConvNet chi co BN2d).

RoTTA  (Yuan et al., CVPR 2023; github.com/BIT-DA/RoTTA core/adapter/rotta.py, utils/memory.py, bn_layers.py):
  RobustBN alpha=0.05 (train: blend source<-(1-a)source+a*batch, chuan hoa bang gia tri blend; eval: dung
  source_mean/var hien tai); CSTU bo nho 64, per_class=64/K, diem = lt/(1+exp(-age/64)) + lu*H/ln K, lt=lu=1;
  du doan = teacher (eval) TRUOC khi them vao bo nho; moi 64 mau cap nhat: student nhan augment manh, teacher
  nhan mau sach (ca hai train mode), loss = mean(sigmoid(-age/64) * CE(student, softmax(teacher))), Adam lr 1e-3
  beta1 0.9, chi tham so affine cua RobustBN; teacher EMA nu=0.001 tren parameters().
NOTE   (Gong et al., NeurIPS 2022; github.com/TaesikGong/NOTE learner/note.py, utils/memory.py, utils/iabn.py,
  tta.sh): PBRS bo nho 64 theo nhan gia; du doan tung mau o eval mode voi running stats (use_learned_stats);
  moi 64 mau: train mode, mot buoc Adam lr 1e-4 tren ca bo nho (1 epoch, 1 minibatch), loss entropy
  (mean qua batch x lop, nhu HLoss), BN momentum 0.01, chi affine BN. Bien the iabn=True: thay BN bang IABN
  k=4 o THOI DIEM KIEM THU (ma goc yeu cau huan luyen nguon voi IABN; o day KHONG huan luyen lai -> ghi ro).
UnMix-TNS (Tomar et al., ICLR 2024; github.com/devavratTomar/unmixtns tta_experiments/unmixtns.py):
  K_c=16 thanh phan/lop BN, khoi tao mu_k = mu_s + sqrt(0.5*K_c/(K_c-1))*sigma_s*N(0,1), var_k = 0.5*var_s;
  gan mem p = softmax(cos(mu_inst, mu_k)/0.07); thong ke tung mau tron theo cong thuc trong ma goc; cap nhat
  moi lan forward voi momentum 1-(1-0.1)^(bs/64). Khong lan truyen nguoc (dong UnMix-TNS doc lap trong bai goc).

Dieu chinh cho EEG (ghi trong bai): (1) augment manh cua RoTTA (anh) thay bang _eeg_augment (nhieu Gauss 0.05 +
dich thoi gian <=10 mau), giong CoTTA trong du an; (2) khi cap nhat, BN o train mode nhung Dropout giu eval
(mang nguon CIFAR cua ma goc khong co Dropout; EEGNet/Deep/Shallow co Dropout 0.5).
"""
import copy
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tta_methods import _eeg_augment


def _replace_bn(model, make):
    n = 0
    for mod in list(model.modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(mod, cname, make(child))
                n += 1
            elif isinstance(child, nn.BatchNorm1d):
                raise NotImplementedError("BatchNorm1d chua ho tro")
    if n == 0:
        raise RuntimeError("Khong tim thay BatchNorm2d")
    return n


def _train_bn_only(model):
    """BN (va lop thay the) o train mode, Dropout va moi thu khac o eval."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, RobustBN2d, IABN2d)):
            m.train()


def _softmax(logits):
    return F.softmax(logits, dim=1)


# RoTTA
class RobustBN2d(nn.Module):
    def __init__(self, bn, momentum):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("source_mean", bn.running_mean.detach().clone())
        self.register_buffer("source_var", bn.running_var.detach().clone())
        self.weight = nn.Parameter(bn.weight.detach().clone())
        self.bias = nn.Parameter(bn.bias.detach().clone())
        self.eps = bn.eps

    def forward(self, x):
        if self.training:
            b_var, b_mean = torch.var_mean(x, dim=[0, 2, 3], unbiased=False)
            mean = (1 - self.momentum) * self.source_mean + self.momentum * b_mean
            var = (1 - self.momentum) * self.source_var + self.momentum * b_var
            self.source_mean, self.source_var = mean.detach().clone(), var.detach().clone()
            mean, var = mean.view(1, -1, 1, 1), var.view(1, -1, 1, 1)
        else:
            mean, var = self.source_mean.view(1, -1, 1, 1), self.source_var.view(1, -1, 1, 1)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class CSTU:
    def __init__(self, capacity, num_class, lambda_t=1.0, lambda_u=1.0):
        self.capacity, self.num_class = capacity, num_class
        self.per_class = capacity / num_class
        self.lt, self.lu = lambda_t, lambda_u
        self.data = [[] for _ in range(num_class)]  # moi phan tu: [x, uncertainty, age]

    def score(self, age, u):
        return self.lt * 1 / (1 + math.exp(-age / self.capacity)) + self.lu * u / math.log(self.num_class)

    def occupancy(self):
        return sum(len(c) for c in self.data)

    def add(self, x, pred, u):
        if self._remove(pred, self.score(0, u)):
            self.data[pred].append([x, u, 0])
        for c in self.data:
            for it in c:
                it[2] += 1

    def _remove(self, cls, base):
        if len(self.data[cls]) < self.per_class:
            if self.occupancy() < self.capacity:
                return True
            occ = [len(c) for c in self.data]
            mx = max(occ)
            return self._remove_from([i for i, o in enumerate(occ) if o == mx], base)
        return self._remove_from([cls], base)

    def _remove_from(self, classes, base):
        best = None
        for c in classes:
            for i, it in enumerate(self.data[c]):
                s = self.score(it[2], it[1])
                if best is None or s >= best[0]:
                    best = (s, c, i)
        if best is None:
            return True
        if best[0] > base:
            self.data[best[1]].pop(best[2])
            return True
        return False

    def get(self):
        xs, ages = [], []
        for c in self.data:
            for it in c:
                xs.append(it[0]); ages.append(it[2] / self.capacity)
        return xs, ages


def run_rotta(model, X, K, device, batch=32, mem_size=64, update_freq=64, alpha=0.05, nu=0.001, lr=1e-3):
    model = copy.deepcopy(model)
    model.requires_grad_(False)
    _replace_bn(model, lambda bn: RobustBN2d(bn, alpha).to(device))
    params = []
    for m in model.modules():
        if isinstance(m, RobustBN2d):
            m.requires_grad_(True); params += [m.weight, m.bias]
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    teacher = copy.deepcopy(model)
    for p in teacher.parameters():
        p.detach_()
    mem = CSTU(mem_size, K)
    out, cnt = [], 0
    for i in range(0, len(X), batch):
        xb = X[i:i + batch].to(device)
        with torch.no_grad():
            model.eval(); teacher.eval()
            lo = teacher(xb)
            pr = _softmax(lo)
            pl = pr.argmax(1)
            ent = -(pr * torch.log(pr + 1e-6)).sum(1)
        out.append(pr.cpu())
        for j in range(len(xb)):
            mem.add(xb[j], int(pl[j]), float(ent[j]))
            cnt += 1
            if cnt % update_freq == 0:
                xs, ages = mem.get()
                if xs:
                    _train_bn_only(model); _train_bn_only(teacher)
                    sup = torch.stack(xs)
                    with torch.no_grad():
                        t_out = teacher(sup)
                    s_out = model(_eeg_augment(sup))
                    a = torch.tensor(ages, device=device, dtype=torch.float32)
                    w = torch.exp(-a) / (1 + torch.exp(-a))
                    loss = (-(t_out.softmax(1) * s_out.log_softmax(1)).sum(1) * w).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for tp, sp in zip(teacher.parameters(), model.parameters()):
                        tp.data[:] = (1 - nu) * tp.data[:] + nu * sp.data[:]
                model.eval(); teacher.eval()
    return torch.cat(out).numpy()


# NOTE
class IABN2d(nn.Module):
    """InstanceAwareBatchNorm2d (utils/iabn.py cua NOTE), _bn = BN nguon (giu running stats, affine)."""

    def __init__(self, bn, k=4.0, skip_thres=1):
        super().__init__()
        self._bn = bn
        self.k, self.skip_thres, self.eps = k, skip_thres, bn.eps

    @staticmethod
    def _softshrink(x, lbd):
        return F.relu(x - lbd) - F.relu(-(x + lbd))

    def forward(self, x):
        b, c, h, w = x.size()
        sigma2, mu = torch.var_mean(x, dim=[2, 3], keepdim=True, unbiased=True)
        if self.training:
            _ = self._bn(x)
            sigma2_b, mu_b = torch.var_mean(x, dim=[0, 2, 3], keepdim=True, unbiased=True)
        else:
            mu_b = self._bn.running_mean.view(1, c, 1, 1)
            sigma2_b = self._bn.running_var.view(1, c, 1, 1)
        if h * w <= self.skip_thres:
            mu_adj, sigma2_adj = mu_b, sigma2_b
        else:
            s_mu = torch.sqrt((sigma2_b + self.eps) / (h * w))
            s_sigma2 = (sigma2_b + self.eps) * np.sqrt(2 / (h * w - 1))
            mu_adj = mu_b + self._softshrink(mu - mu_b, self.k * s_mu)
            sigma2_adj = F.relu(sigma2_b + self._softshrink(sigma2 - sigma2_b, self.k * s_sigma2))
        x_n = (x - mu_adj) * torch.rsqrt(sigma2_adj + self.eps)
        return x_n * self._bn.weight.view(c, 1, 1) + self._bn.bias.view(c, 1, 1)


class PBRS:
    def __init__(self, capacity, num_class, rng):
        self.data = [[] for _ in range(num_class)]
        self.counter = [0] * num_class
        self.capacity, self.rng = capacity, rng

    def occupancy(self):
        return sum(len(c) for c in self.data)

    def add(self, x, cls):
        self.counter[cls] += 1
        ok = True
        if self.occupancy() >= self.capacity:
            ok = self._remove(cls)
        if ok:
            self.data[cls].append(x)

    def _remove(self, cls):
        occ = [len(c) for c in self.data]
        mx = max(occ)
        largest = [i for i, o in enumerate(occ) if o == mx]
        if cls not in largest:
            lg = self.rng.choice(largest)
            self.data[lg].pop(self.rng.randrange(0, len(self.data[lg])))
            return True
        if self.rng.uniform(0, 1) <= occ[cls] / self.counter[cls]:
            self.data[cls].pop(self.rng.randrange(0, len(self.data[cls])))
            return True
        return False

    def get(self):
        return [x for c in self.data for x in c]


def run_note(model, X, K, device, iabn=False, batch=32, mem_size=64, update_every=64, lr=1e-4,
             bn_momentum=0.01, iabn_k=4.0, seed=0):
    model = copy.deepcopy(model)
    model.requires_grad_(False)
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.track_running_stats = True
        m.momentum = bn_momentum
        m.weight.requires_grad_(True); m.bias.requires_grad_(True)
    params = [p for m in bns for p in (m.weight, m.bias)]
    if iabn:
        _replace_bn(model, lambda bn: IABN2d(bn, k=iabn_k))
    opt = torch.optim.Adam(params, lr=lr)
    mem = PBRS(mem_size, K, random.Random(seed))
    out, cnt = [], 0
    n = len(X)
    for i in range(0, n, batch):
        xb = X[i:i + batch].to(device)
        # du doan tung mau o eval mode = du doan ca lo o eval mode (BN eval doc lap tung mau); mo hinh chi doi
        # o cac diem cap nhat, nen tach lo tai cac diem do de giu dung thu tu "du doan -> them -> cap nhat".
        j0 = 0
        while j0 < len(xb):
            nxt = update_every - (cnt % update_every)
            j1 = min(len(xb), j0 + nxt)
            with torch.no_grad():
                model.eval()
                pr = _softmax(model(xb[j0:j1]))
            out.append(pr.cpu())
            for j, c in enumerate(pr.argmax(1).tolist()):
                mem.add(xb[j0 + j], c)
            cnt += j1 - j0
            if cnt % update_every == 0 or cnt == n and update_every >= n:
                xs = mem.get()
                if xs:
                    _train_bn_only(model)
                    lo = model(torch.stack(xs))
                    sm = F.softmax(lo, dim=1)
                    loss = (-sm * torch.log(sm + 1e-6)).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                    model.eval()
            j0 = j1
    return torch.cat(out).numpy()


# UnMix-TNS
class UnMixTNS2d(nn.Module):
    def __init__(self, bn, K=16, momentum=0.1, coeff=0.5, temp=0.07, gen=None):
        super().__init__()
        C = bn.num_features
        mu_s, var_s = bn.running_mean.detach().clone(), bn.running_var.detach().clone()
        if K == 1:
            coeff = 0.0
            noise = torch.zeros(K, C, device=mu_s.device)
        else:
            noise = torch.randn(K, C, generator=gen).to(mu_s.device) * math.sqrt(coeff * K / (K - 1))
        self.register_buffer("mu_k", mu_s.unsqueeze(0) + noise * torch.sqrt(var_s).unsqueeze(0))
        self.register_buffer("var_k", ((1 - coeff) * var_s).unsqueeze(0).repeat(K, 1))
        self.weight = nn.Parameter(bn.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(bn.bias.detach().clone(), requires_grad=False)
        self.K, self.momentum, self.temp, self.eps = K, momentum, temp, bn.eps

    def forward(self, x):
        B, C = x.shape[:2]
        var_i, mu_i = torch.var_mean(x, dim=[2, 3], unbiased=False)  # (B, C)
        with torch.no_grad():
            sim = F.normalize(mu_i, dim=1) @ F.normalize(self.mu_k, dim=1).t()  # (B, K)
            p = torch.softmax(sim / self.temp, dim=1).unsqueeze(-1)  # (B, K, 1)
        mean_mat = (1 - p) * self.mu_k.unsqueeze(0) + p * mu_i.unsqueeze(1)  # (B, K, C)
        var_mat = (1 - p) * self.var_k.unsqueeze(0) + p * var_i.unsqueeze(1)
        mu_bar = mean_mat.mean(1)
        var_bar = var_mat.mean(1) + (mean_mat ** 2).mean(1) - mu_bar ** 2
        with torch.no_grad():
            self.mu_k += self.momentum * (p * (mu_i.unsqueeze(1) - self.mu_k.unsqueeze(0))).mean(0)
            self.var_k += self.momentum * (p * (var_i.unsqueeze(1) - self.var_k.unsqueeze(0))).mean(0)
        xn = (x - mu_bar.view(B, C, 1, 1)) / torch.sqrt(var_bar.view(B, C, 1, 1) + self.eps)
        return xn * self.weight.view(1, C, 1, 1) + self.bias.view(1, C, 1, 1)


def run_unmix(model, X, K, device, batch=32, n_comp=16, bs_max=64, seed=0):
    model = copy.deepcopy(model)
    mom = 1 - (1 - 0.1) ** (batch / bs_max)
    gen = torch.Generator().manual_seed(seed)
    _replace_bn(model, lambda bn: UnMixTNS2d(bn, K=n_comp, momentum=mom, gen=gen))
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(_softmax(model(X[i:i + batch].to(device))).cpu())
    return torch.cat(out).numpy()
