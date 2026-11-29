"""temporal_filters.py -- bo loc theo thoi gian (nhan qua) va chi so, dung chung cho
scripts/analysis/phase1_filters.py (chon sieu tham so theo fold) va scripts/analysis/phase3_mismatch.py
(kiem khong khop kich ban). Tach ra tu phase1_filters.py ngay 2026-11-18, KHONG doi noi dung.
Bo loc kadapt la thanh phan loc cua phuong phap de xuat KaPA. Chi numpy/scipy.
"""
import itertools

import numpy as np
from scipy.stats import rankdata

EPS = 1e-8


def auc_ovr(P, y, K):
    v = []
    for c in range(K):
        pos = y == c
        n1, n0 = pos.sum(), (~pos).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(P[:, c])
        v.append((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(v)) if v else float("nan")


def metrics(P, y, K):
    pred = P.argmax(1)
    acc = float((pred == y).mean())
    rec = [float((pred[y == c] == c).mean()) for c in range(K) if (y == c).any()]
    return acc, float(np.mean(rec)), auc_ovr(P, y, K)


def f_sticky(Q, s):
    K = Q.shape[1]
    A = np.full((K, K), (1 - s) / (K - 1)); np.fill_diagonal(A, s)
    out = np.empty_like(Q); p = None
    for t, q in enumerate(Q):
        p = q.copy() if p is None else q * (A.T @ p)
        p /= max(p.sum(), EPS); out[t] = p
    return out


def f_oatta(Q, kappa, gamma, tau):
    K = Q.shape[1]
    C = kappa * np.eye(K)
    out = np.empty_like(Q); p = None; qprev = None
    for t, q in enumerate(Q):
        A = C / C.sum(1, keepdims=True)
        p = q.copy() if p is None else q * (A.T @ p)
        p /= max(p.sum(), EPS); out[t] = p
        if qprev is not None:
            H = -(q * np.log(q + EPS)).sum()
            w = np.exp(-H / tau)
            C = (1 - gamma * w) * C + gamma * w * np.outer(qprev, q)
        qprev = q
    return out


def f_kapa2(Q, beta, eta, smax, soft):
    """KaPA v2 (2026-11-19). Sua hai diem yeu cua kadapt phat hien khi tham do (khoi dong cham, lam muot qua tay
    khi do ben vua phai); thiet ke danh gia tren NGUOI KIEM DINH, khong tren nguoi kiem thu.
      v_t = q_t (mem) hoac one-hot(argmax q_t) (cung)
      a1_t = EMA_beta <v_{t-1}, v_t>, a0_t = EMA_beta <v_t, v_t>  (khoi tao 0, hieu chinh do lech 1/(1-beta^m))
      f_t  = (1-eta) f_{t-1} + eta v_t, f_0 = 1/K;  c_t = ||f_t||^2  (muc trung ngau nhien tu tan suat lop DAI HAN)
      rho_t = clip((a1_t - c_t) / (a0_t - c_t), 0, 1)   (tu tuong quan tre 1 chuan hoa theo tre 0)
      s_t = 1/K + (smax - 1/K) rho_t;  loc HMM tien nhu kadapt.
    Neu nhieu du doan doc lap giua cac cua so, rho uoc luong do ben cua nhan that (kappa cua hai nhan lien tiep),
    nen khong can he so khuech dai. Ban cung: a0 = 1 nen rho = (a1 - c)/(1 - c) (dang kappa cua kadapt)."""
    K = Q.shape[1]
    out = np.empty_like(Q); p = None; prev = None
    f = np.full(K, 1.0 / K)
    a1 = a0 = 0.0; m1 = m0 = 0
    for t, q in enumerate(Q):
        v = q if soft else np.eye(K)[int(q.argmax())]
        a0 = beta * a0 + (1 - beta) * float(v @ v); m0 += 1
        if prev is not None:
            a1 = beta * a1 + (1 - beta) * float(prev @ v); m1 += 1
        f = (1 - eta) * f + eta * v
        c = float(f @ f)
        if m1 > 0:
            A1 = a1 / (1 - beta ** m1); A0 = a0 / (1 - beta ** m0)
            den = A0 - c
            rho = float(np.clip((A1 - c) / den, 0.0, 1.0)) if den > 1e-6 else 0.0
        else:
            rho = 0.0
        s = 1.0 / K + (smax - 1.0 / K) * rho
        prev = v
        A = np.full((K, K), (1 - s) / (K - 1)); np.fill_diagonal(A, s)
        p = q.copy() if p is None else q * (A.T @ p)
        p /= max(p.sum(), EPS); out[t] = p
    return out


def _hmm_step(p, q, s, K):
    A = np.full((K, K), (1 - s) / (K - 1)); np.fill_diagonal(A, s)
    if p is None:
        out = q.copy()
    else:
        out = q * (A.T @ p)
    return out / max(out.sum(), EPS), A


def f_kapa_mom(Q, beta, eta, nu, smax, soft, lam0=0.0, delta=0.0):
    """KaPA-A (2026-11-19): uoc luong do ben bang moment hai tre, ben voi nhieu du doan.
    Chuoi Markov doi xung: phan du cua muc trung o tre l ~ lam^l, lam = (K s - 1)/(K - 1); nhieu du doan doc lap
    chi anh huong tre 0, nen lam_hat = (a2 - c)/(a1 - c).
      a_l,t = EMA_beta(<v_t, v_{t-l}>), l = 1, 2 (khoi tao 0, hieu chinh do lech)
      f_t = (1-eta) f_{t-1} + eta v_t, f_0 = 1/K; c = ||f||^2 (muc ngau nhien tu tan suat lop dai han)
      lam = (n_eff * clip((a2 - c)/(a1 - c), 0, lam_max) + nu * lam0)/(n_eff + nu); s = (1 + (K-1) lam)/K.
    delta > 0: lam_hat = (a2 - c)(a1 - c)/((a1 - c)^2 + delta^2) (dieu chuan Tikhonov, on dinh khi dong khong ben).
    lam0 = tien nghiem do ben (0: co ve khong loc; cao: loc manh ngay tu dau dong, bang chung thay dan sau ~nu cua so)."""
    K = Q.shape[1]
    lam_max = (K * smax - 1) / (K - 1)
    out = np.empty_like(Q); p = None
    f = np.full(K, 1.0 / K); a1 = a2 = 0.0; m1 = m2 = 0
    v1 = v2 = None
    for t, q in enumerate(Q):
        v = q if soft else np.eye(K)[int(q.argmax())]
        if v1 is not None:
            a1 = beta * a1 + (1 - beta) * float(v1 @ v); m1 += 1
        if v2 is not None:
            a2 = beta * a2 + (1 - beta) * float(v2 @ v); m2 += 1
        f = (1 - eta) * f + eta * v
        c = float(f @ f)
        lam = min(lam0, lam_max)
        if m2 > 0:
            A1 = a1 / (1 - beta ** m1); A2 = a2 / (1 - beta ** m2)
            den = A1 - c
            if delta > 0:  # ty so co dieu chuan: ve 0 khi muc trung tre 1 khong vuot muc ngau nhien
                lh = float(np.clip((A2 - c) * den / (den * den + delta * delta), 0.0, lam_max))
            else:
                lh = float(np.clip((A2 - c) / den, 0.0, lam_max)) if den > 1e-6 else 0.0
            n_eff = (1 - beta ** m2) / (1 - beta)
            lam = (n_eff * lh + nu * min(lam0, lam_max)) / (n_eff + nu)
        s = (1 + (K - 1) * lam) / K
        p, _ = _hmm_step(p, q, s, K)
        out[t] = p
        v2, v1 = v1, v
    return out


def f_kapa_momb(Q, beta, eta, nu, smax, soft, lam0=0.0, delta=0.0, z=0.0, cbias=False, n0=0.0, return_lam=False):
    """KaPA-B (2026-11-19): nhu f_kapa_mom (KaPA-A) nhung trong so tien nghiem giam theo SO CUA SO THUC da thay
    (m2), khong theo n_eff da bao hoa o 1/(1-beta): lam = (m2 lam_hat + nu lam0)/(m2 + nu).
    Ly do (danh gia phat trien tren nguoi kiem dinh, job 18899): voi beta=0.97, n_eff <= 33 nen tien nghiem lam0=0.98,
    nu=50 giu ~60% trong so mai mai -> loc manh ca tren dong xao tron. O day tien nghiem chi giup luc khoi dong.
    z > 0: he so Tikhonov thich nghi theo nhieu, delta_t^2 = delta^2 + z^2 se_t^2, se_t^2 = Var(<v_t, v_{t-1}>) *
    max((1-beta)/(1+beta), 1/m1) (phuong sai cua trung binh EMA; dau dong dung 1/m1).
    cbias=True (KaPA-C): f khoi tao 0 va hieu chinh do lech f/(1-(1-eta)^t) thay vi khoi tao 1/K. Ly do (chan doan tren
    nguoi kiem dinh): khi du doan lech lop, c = ||f||^2 khoi tao deu tre hang tram cua so -> A1-c va A2-c cung duong,
    ty so ~1 tren dong xao tron.
    n0 > 0 (KaPA-D, can cbias=True): c lay tu tan suat co tien nghiem deu n0 cua so gia (cung chiet khau 1-eta):
    f_c = (S_t + n0 d_t / K)/(N_t + n0 d_t), S_t = sum (1-eta)^(t-s) v_s, N_t = sum (1-eta)^(t-s), d_t = (1-eta)^(t+1).
    n0 = 0 trung voi cbias; n0 ~ 1/eta gan voi khoi tao deu cu. Ly do: voi n0 = 0, trong trial dau c ~ A1 nen lam_hat ~ 0
    (khoi dong yeu); n0 nho giu c gan 1/K vai chuc cua so dau roi bam tan suat that."""
    K = Q.shape[1]
    lam_max = (K * smax - 1) / (K - 1)
    l0 = min(lam0, lam_max)
    out = np.empty_like(Q); p = None
    lams = np.empty(len(Q))  # chan doan (return_lam=True), khong doi dau ra
    f = np.zeros(K) if cbias else np.full(K, 1.0 / K); a1 = a2 = b1 = 0.0; m1 = m2 = 0
    S = np.zeros(K); N = 0.0; dk = 1.0
    v1 = v2 = None
    r = (1 - beta) / (1 + beta)
    for t, q in enumerate(Q):
        v = q if soft else np.eye(K)[int(q.argmax())]
        if v1 is not None:
            x = float(v1 @ v)
            a1 = beta * a1 + (1 - beta) * x; b1 = beta * b1 + (1 - beta) * x * x; m1 += 1
        if v2 is not None:
            a2 = beta * a2 + (1 - beta) * float(v2 @ v); m2 += 1
        f = (1 - eta) * f + eta * v
        if cbias:
            S = (1 - eta) * S + v; N = (1 - eta) * N + 1.0; dk *= (1 - eta)
            fc = (S + n0 * dk / K) / (N + n0 * dk)
        else:
            fc = f
        c = float(fc @ fc)
        lam = l0
        if m2 > 0:
            bc = 1 - beta ** m1
            A1 = a1 / bc; A2 = a2 / (1 - beta ** m2)
            den = A1 - c
            d2 = delta * delta
            if z > 0:
                d2 += z * z * max(b1 / bc - A1 * A1, 0.0) * max(r, 1.0 / m1)
            if d2 > 0:
                lh = float(np.clip((A2 - c) * den / (den * den + d2), 0.0, lam_max))
            else:
                lh = float(np.clip((A2 - c) / den, 0.0, lam_max)) if den > 1e-6 else 0.0
            lam = (m2 * lh + nu * l0) / (m2 + nu)
        lams[t] = lam
        s = (1 + (K - 1) * lam) / K
        p, _ = _hmm_step(p, q, s, K)
        out[t] = p
        v2, v1 = v1, v
    return (out, lams) if return_lam else out


def f_kapa_lag1(Q, beta, eta, nu, smax, soft, lam0=0.0, delta=0.0, z=0.0, cbias=False, n0=0.0, return_lam=False):
    """Cat bo co kiem soat (E3, 2026-11-19): giong HET f_kapa_momb, CHI doi cap tre (1, 2) thanh (0, 1).
    lam_hat = (A1 - c)(A0 - c)/((A0 - c)^2 + delta_t^2), A0 = EMA <v_t, v_t> (tre 0), A1 = EMA <v_t, v_{t-1}>.
    Theo dong nhat thuc moment, A0 - c = rho + nhieu (nhieu du doan doc lap lam lech tre 0), A1 - c = rho lam,
    nen ty so nay bi co ve 0 khi du doan nhieu; tre 2 cua KaPA tranh duoc dieu do. delta_t dung phuong sai cua <v_t, v_t>
    (dai luong o mau so), trong so tien nghiem theo so cap tre 1 (m1). Moi hang so, c, tien nghiem, loc HMM: nhu KaPA."""
    K = Q.shape[1]
    lam_max = (K * smax - 1) / (K - 1)
    l0 = min(lam0, lam_max)
    out = np.empty_like(Q); p = None
    lams = np.empty(len(Q))
    f = np.zeros(K) if cbias else np.full(K, 1.0 / K); a0 = a1 = b0 = 0.0; m0 = m1 = 0
    S = np.zeros(K); N = 0.0; dk = 1.0
    v1 = None
    r = (1 - beta) / (1 + beta)
    for t, q in enumerate(Q):
        v = q if soft else np.eye(K)[int(q.argmax())]
        x0 = float(v @ v)
        a0 = beta * a0 + (1 - beta) * x0; b0 = beta * b0 + (1 - beta) * x0 * x0; m0 += 1
        if v1 is not None:
            a1 = beta * a1 + (1 - beta) * float(v1 @ v); m1 += 1
        f = (1 - eta) * f + eta * v
        if cbias:
            S = (1 - eta) * S + v; N = (1 - eta) * N + 1.0; dk *= (1 - eta)
            fc = (S + n0 * dk / K) / (N + n0 * dk)
        else:
            fc = f
        c = float(fc @ fc)
        lam = l0
        if m1 > 0:
            bc = 1 - beta ** m0
            A0 = a0 / bc; A1 = a1 / (1 - beta ** m1)
            den = A0 - c
            d2 = delta * delta
            if z > 0:
                d2 += z * z * max(b0 / bc - A0 * A0, 0.0) * max(r, 1.0 / m0)
            if d2 > 0:
                lh = float(np.clip((A1 - c) * den / (den * den + d2), 0.0, lam_max))
            else:
                lh = float(np.clip((A1 - c) / den, 0.0, lam_max)) if den > 1e-6 else 0.0
            lam = (m1 * lh + nu * l0) / (m1 + nu)
        lams[t] = lam
        s = (1 + (K - 1) * lam) / K
        p, _ = _hmm_step(p, q, s, K)
        out[t] = p
        v1 = v
    return (out, lams) if return_lam else out


def f_kapa_em(Q, rho, n0, smax):
    """KaPA-EM (2026-11-19, DA BO): EM truc tuyen cho MOT tham so do ben s cua HMM doi xung.
      xi_t(i,j) ∝ p_{t-1}(i) A_ij(s_{t-1}) q_t(j)       (posterior hai lat, p = posterior da loc)
      N_same = rho N_same + sum_i xi(i,i);  N = rho N + 1
      s_t = clip((N_same + n0/K) / (N + n0), 1/K, smax)  (tien nghiem Beta ky vong 1/K, do manh n0)
    Khoi dong: s_0 = 1/K (khong loc) roi tang theo bang chung."""
    K = Q.shape[1]
    out = np.empty_like(Q); p = None
    Ns = 0.0; N = 0.0; s = 1.0 / K
    for t, q in enumerate(Q):
        if p is not None:
            A = np.full((K, K), (1 - s) / (K - 1)); np.fill_diagonal(A, s)
            xi = p[:, None] * A * q[None, :]
            z = xi.sum()
            if z > EPS:
                Ns = rho * Ns + float(np.trace(xi)) / z
                N = rho * N + 1.0
                s = float(np.clip((Ns + n0 / K) / (N + n0), 1.0 / K, smax))
        p, _ = _hmm_step(p, q, s, K)
        out[t] = p
    return out


def f_oatta_llr(Q, kappa, gamma, tau, eta, W, m, tau_g):
    """OATTA co cong LLR (Kim et al. 2026, arXiv 2601.21012, Thuat toan 2 o Phu luc B.3; them 2026-11-18).
    Phan loc giong f_oatta (A_{t-1} = chuan hoa hang C_{t-1}, tien nghiem lop deu, C cap nhat bang q_{t-1} q_t^T
    co trong so entropy w_t = exp(-H(q_t)/tau)). Cong:
      pibar_t = chuan hoa((1-eta) pibar_{t-1} + eta q_t), pibar_0 = 1/K   (Eq. 11)
      Delta_t = log(<q_t, pi_t> + eps) - log(<q_t, pibar_t> + eps)        (Eq. 13), pi_t = A_{t-1}^T p_{t-1}
      LLR_t = (1 - 1/W) LLR_{t-1} + Delta_t / W, LLR_0 = 0                 (Eq. 12)
      lam_t = sigmoid((LLR_t - m) / tau_g); dau ra p_hat_t = lam_t p_t + (1 - lam_t) q_t   (Eq. 9-10)
    Bai goc dung chung ky hieu tau cho cong entropy va nhiet do sigmoid; o day tach thanh tau va tau_g.
    p_t (chua tron) duoc mang sang buoc sau, p_hat_t la dau ra (Thuat toan 2, dong 14-15).
    Buoc dau: p_0 = 1/K va A_0 = I nen pi_1 deu (giong f_oatta voi p = q o buoc dau)."""
    K = Q.shape[1]
    C = kappa * np.eye(K)
    out = np.empty_like(Q)
    p = np.full(K, 1.0 / K); pibar = np.full(K, 1.0 / K); llr = 0.0; qprev = None
    for t, q in enumerate(Q):
        A = C / C.sum(1, keepdims=True)
        pi = A.T @ p
        p = q * pi
        p /= max(p.sum(), EPS)
        pibar = (1 - eta) * pibar + eta * q
        pibar /= pibar.sum()
        delta = np.log(float(q @ pi) + EPS) - np.log(float(q @ pibar) + EPS)
        llr = (1 - 1.0 / W) * llr + delta / W
        lam = 0.5 * (1.0 + np.tanh(0.5 * (llr - m) / tau_g))  # sigmoid on dinh so hoc
        ph = lam * p + (1 - lam) * q
        out[t] = ph / max(ph.sum(), EPS)
        if qprev is not None:
            H = -(q * np.log(q + EPS)).sum()
            w = np.exp(-H / tau)
            C = (1 - gamma * w) * C + gamma * w * np.outer(qprev, q)
        qprev = q
    return out


def f_adapt(Q, beta, smax):
    K = Q.shape[1]
    out = np.empty_like(Q); p = None; a = 1.0 / K; lab_prev = None
    for t, q in enumerate(Q):
        lab = int(q.argmax())
        if lab_prev is not None:
            a = beta * a + (1 - beta) * float(lab == lab_prev)
        lab_prev = lab
        s = float(np.clip((a - 1.0 / K) / (1 - 1.0 / K), 0.0, smax))
        s = max(s, 1.0 / K)  # s = 1/K <=> khong loc
        A = np.full((K, K), (1 - s) / (K - 1)); np.fill_diagonal(A, s)
        p = q.copy() if p is None else q * (A.T @ p)
        p /= max(p.sum(), EPS); out[t] = p
    return out


def f_kadapt(Q, beta, smax, gain, soft):
    """adapt v2 (2026-11-18): do lien tuc hieu chinh theo muc trung nhau ngau nhien (kieu Cohen kappa).
    a_t = EMA_beta(dong y giua t-1 va t) (soft: q_{t-1}.q_t; hard: 1[argmax trung]);
    c_t = ||f_t||^2 voi f_t = EMA_beta(q_t hoac one-hot) (muc trung khi dong xao tron, tinh ca lech lop);
    r_t = (a_t - c_t)/(1 - c_t); s_t = 1/K + (smax - 1/K) * clip(gain * r_t, 0, 1).
    Dong xao tron: a_t ~ c_t -> r_t ~ 0 -> khong loc. Hieu chinh XAP XI (2026-11-18): a la EMA tich
    cap lien ke, c la binh phuong chuan cua EMA; phuong sai EMA lam c lech len (r lech xuong, than trong).
    Do thuc te SEED bn_cum, beta=0.99: trung vi r dong xao tron ~0 +/- 0.02, dong theo trial ~0.2-0.6."""
    K = Q.shape[1]
    out = np.empty_like(Q); p = None; prev = None
    f = np.full(K, 1.0 / K); a = 1.0 / K
    for t, q in enumerate(Q):
        v = q if soft else np.eye(K)[int(q.argmax())]
        if prev is not None:
            a = beta * a + (1 - beta) * float(prev @ v)
        f = beta * f + (1 - beta) * v
        c = float(f @ f)
        r = (a - c) / max(1 - c, EPS)
        s = 1.0 / K + (smax - 1.0 / K) * float(np.clip(gain * r, 0.0, 1.0))
        prev = v
        A = np.full((K, K), (1 - s) / (K - 1)); np.fill_diagonal(A, s)
        p = q.copy() if p is None else q * (A.T @ p)
        p /= max(p.sum(), EPS); out[t] = p
    return out


def _kalman_gains(T, q):
    """LDS buoc ngau nhien vo huong x_t = x_{t-1} + w (var q), z_t = x_t + v (var 1); P_0 = 1 (tien nghiem
    bang nhieu quan sat). Moi chieu dung chung q nen day he so Kalman va phuong sai giong nhau cho moi chieu.
    Khoi tao: trung binh dat bang z_0 (quan sat dau), phuong sai sau buoc dau = 0.5 (2026-11-18: day
    la khoi tao theo quan sat dau, khong phai hau nghiem cua tien nghiem trung binh 0)."""
    Kg, Pf, Pp = np.empty(T), np.empty(T), np.empty(T)
    P = 1.0
    for t in range(T):
        Pp[t] = P if t == 0 else P + q
        Kg[t] = Pp[t] / (Pp[t] + 1.0)
        P = (1 - Kg[t]) * Pp[t]
        Pf[t] = P
    return Kg, Pf, Pp


def _softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def f_lds(Q, q):
    """Baseline LDS nhan qua (2026-11-18): loc Kalman tren log-xac suat (LDS kieu Shi & Lu 2010 tren SEED,
    nhung dat o dau ra va chi dung qua khu). q = ti so nhieu qua trinh / nhieu quan sat."""
    Z = np.log(Q + EPS)
    Kg, _, _ = _kalman_gains(len(Z), q)
    X = np.empty_like(Z); x = Z[0]
    for t in range(len(Z)):
        x = Z[0] if t == 0 else x + Kg[t] * (Z[t] - x)
        X[t] = x
    return _softmax(X)


def f_lds_rts(Q, q):
    """Tham chieu KHONG nhan qua: lam tron RTS (dung ca tuong lai) nhu cach dung LDS offline tren SEED."""
    Z = np.log(Q + EPS)
    T = len(Z)
    Kg, Pf, Pp = _kalman_gains(T, q)
    X = np.empty_like(Z); x = Z[0]
    for t in range(T):
        x = Z[0] if t == 0 else x + Kg[t] * (Z[t] - x)
        X[t] = x
    for t in range(T - 2, -1, -1):
        J = Pf[t] / Pp[t + 1]
        X[t] = X[t] + J * (X[t + 1] - X[t])
    return _softmax(X)


GRIDS = {
    "none": [{}],
    "sticky": [dict(s=s) for s in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)],
    "oatta": [dict(kappa=k, gamma=g, tau=tau) for k, g, tau in itertools.product((1.0, 10.0), (0.01, 0.05, 0.2), (0.5, 1.0, 5.0))],
    "adapt": [dict(beta=b, smax=m) for b, m in itertools.product((0.9, 0.97, 0.99), (0.95, 0.99, 0.995))],
    "kadapt": [dict(beta=b, smax=m, gain=g, soft=so) for b, m, g, so in
               itertools.product((0.97, 0.99, 0.995), (0.99, 0.995, 0.998), (1.0, 2.0, 4.0, 8.0, 16.0), (False, True))],
    # Cong LLR: bai goc khong cho gia tri mac dinh cho eta, W, m, tau_g -> chon tren nguoi kiem dinh nhu moi bo loc.
    "oatta_llr": [dict(kappa=k, gamma=g, tau=tau, eta=e, W=w, m=mm, tau_g=tg) for k, g, tau, e, w, mm, tg in
                  itertools.product((1.0, 10.0), (0.01, 0.05, 0.2), (0.5, 1.0, 5.0), (0.01, 0.05), (20, 100),
                                    (0.0, 0.1), (0.05, 0.5))],
    "kapa2": [dict(beta=b, eta=e, smax=m, soft=so) for b, e, m, so in
              itertools.product((0.97, 0.99), (0.002, 0.01), (0.99, 0.995, 0.998), (False, True))],
    # KaPA-A (ung vien thay kadapt; 2026-11-19, thiet ke tren du lieu gia lap, CHUA danh gia tren nguoi kiem dinh)
    "kapa_mom": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01) for b, n, m, l0 in
                 itertools.product((0.97, 0.99, 0.995), (10.0, 50.0), (0.995, 0.998), (0.0, 0.5, 0.9, 0.98))],
    # KaPA-B (2026-11-19): cung luoi 48 diem voi KaPA-A; z=0 (delta co dinh) va z=1 (delta thich nghi theo nhieu)
    "kapa_momb": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01, z=0.0) for b, n, m, l0 in
                  itertools.product((0.97, 0.99, 0.995), (10.0, 50.0), (0.995, 0.998), (0.0, 0.5, 0.9, 0.98))],
    "kapa_momb_z1": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01, z=1.0) for b, n, m, l0 in
                     itertools.product((0.97, 0.99, 0.995), (10.0, 50.0), (0.995, 0.998), (0.0, 0.5, 0.9, 0.98))],
    # KaPA-C (2026-11-19): KaPA-B + c hieu chinh do lech; z co dinh theo thiet ke (1 hoac 2), khong chon theo luoi
    "kapa_momc_z1": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01, z=1.0, cbias=True)
                     for b, n, m, l0 in itertools.product((0.97, 0.99, 0.995), (10.0, 50.0), (0.995, 0.998),
                                                          (0.0, 0.5, 0.9, 0.98))],
    "kapa_momc_z2": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01, z=2.0, cbias=True)
                     for b, n, m, l0 in itertools.product((0.97, 0.99, 0.995), (10.0, 50.0), (0.995, 0.998),
                                                          (0.0, 0.5, 0.9, 0.98))],
    # KaPA-D (2026-11-19): KaPA-C + tien nghiem deu n0 cua so gia cho c (n0 co dinh theo thiet ke)
    "kapa_momd_n32": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01, z=2.0, cbias=True,
                           n0=32.0) for b, n, m, l0 in itertools.product((0.97, 0.99, 0.995), (10.0, 50.0),
                                                                          (0.995, 0.998), (0.0, 0.5, 0.9, 0.98))],
    "kapa_momd_n64": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01, z=2.0, cbias=True,
                           n0=64.0) for b, n, m, l0 in itertools.product((0.97, 0.99, 0.995), (10.0, 50.0),
                                                                          (0.995, 0.998), (0.0, 0.5, 0.9, 0.98))],
    # E3 (2026-11-19): cat bo tre 2 co kiem soat -- cung luoi 48 diem va hang so voi kapa_momd_n32
    "kapa_lag1_n32": [dict(beta=b, eta=0.002, nu=n, smax=m, soft=True, lam0=l0, delta=0.01, z=2.0, cbias=True,
                           n0=32.0) for b, n, m, l0 in itertools.product((0.97, 0.99, 0.995), (10.0, 50.0),
                                                                          (0.995, 0.998), (0.0, 0.5, 0.9, 0.98))],
    "kapa_em": [dict(rho=r, n0=n, smax=m) for r, n, m in
                itertools.product((0.98, 0.99, 0.995), (5.0, 20.0, 50.0), (0.99, 0.995, 0.998))],
    "lds": [dict(q=q) for q in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1e4)],
    "lds_rts": [dict(q=q) for q in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1e4)],
}
FUNCS = {"none": lambda Q: Q, "sticky": f_sticky, "oatta": f_oatta, "adapt": f_adapt, "kadapt": f_kadapt,
         "lds": f_lds, "lds_rts": f_lds_rts,
         "oatta_llr": f_oatta_llr, "kapa2": f_kapa2,
         "kapa_mom": f_kapa_mom, "kapa_em": f_kapa_em,
         "kapa_momb": f_kapa_momb, "kapa_momb_z1": f_kapa_momb,
         "kapa_momc_z1": f_kapa_momb, "kapa_momc_z2": f_kapa_momb,
         "kapa_momd_n32": f_kapa_momb, "kapa_momd_n64": f_kapa_momb, "kapa_lag1_n32": f_kapa_lag1}


# ---------------------------------------------------------------------------------------------------------------
# E7 (2026-11-23, thi nghiem bo sung). CHI THEM, khong doi ham cu.
def f_hmm_bma(Q, rho):
    """Doi thu HMM thich nghi truc tuyen (X2): tron Bayes cac bo loc HMM tien voi s trong luoi {1/K} + luoi HMM co dinh.
    Trong so mo hinh ~ exp(L_s), L_s = rho * L_s + log(du bao mot buoc cua q_t duoi mo hinh s), du bao = sum_k
    (A_s^T p_{s,t-1})_k q_{t,k} (q dung thay ham hop ly nhu bo loc HMM tien). Dau ra = tron cac hau nghiem loc theo
    trong so da cap nhat ca buoc hien tai. rho = 1: khong quen. s = 1/K cho phep tu tat lam muot."""
    K = Q.shape[1]
    S = [1.0 / K] + [s for s in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995) if s > 1.0 / K]
    As = []
    for s in S:
        A = np.full((K, K), (1 - s) / (K - 1)); np.fill_diagonal(A, s); As.append(A)
    L = np.zeros(len(S)); P = [None] * len(S)
    out = np.empty_like(Q)
    for t, q in enumerate(Q):
        for i, A in enumerate(As):
            if P[i] is None:
                u = q.copy()
            else:
                u = q * (A.T @ P[i])
            z = max(u.sum(), EPS)
            if P[i] is not None:
                L[i] = rho * L[i] + np.log(z)
            P[i] = u / z
        w = np.exp(L - L.max()); w /= w.sum()
        p = sum(wi * pi for wi, pi in zip(w, P))
        out[t] = p / max(p.sum(), EPS)
    return out


def f_kapa_k1(Q, beta, eta, nu, smax, soft, lam0=0.0, delta=0.0, z=0.0, cbias=False, n0=0.0, return_lam=False):
    """Ban cat bo X3(d): nhu f_kapa_momb nhung lam_hat = kappa tre mot (A1 - c)/(1 - c), cung dieu chuan Tikhonov
    (A1 - c)(1 - c)/((1 - c)^2 + delta_t^2), cung tien nghiem, tan suat va bo loc. Khong dung tre hai."""
    K = Q.shape[1]
    lam_max = (K * smax - 1) / (K - 1)
    l0 = min(lam0, lam_max)
    out = np.empty_like(Q); p = None
    lams = np.empty(len(Q))
    f = np.zeros(K) if cbias else np.full(K, 1.0 / K); a1 = b1 = 0.0; m1 = 0
    S = np.zeros(K); N = 0.0; dk = 1.0
    v1 = None
    r = (1 - beta) / (1 + beta)
    for t, q in enumerate(Q):
        v = q if soft else np.eye(K)[int(q.argmax())]
        if v1 is not None:
            x = float(v1 @ v)
            a1 = beta * a1 + (1 - beta) * x; b1 = beta * b1 + (1 - beta) * x * x; m1 += 1
        f = (1 - eta) * f + eta * v
        if cbias:
            S = (1 - eta) * S + v; N = (1 - eta) * N + 1.0; dk *= (1 - eta)
            fc = (S + n0 * dk / K) / (N + n0 * dk)
        else:
            fc = f
        c = float(fc @ fc)
        lam = l0
        if m1 > 0:
            bc = 1 - beta ** m1
            A1 = a1 / bc
            den = 1.0 - c
            d2 = delta * delta
            if z > 0:
                d2 += z * z * max(b1 / bc - A1 * A1, 0.0) * max(r, 1.0 / m1)
            lh = float(np.clip((A1 - c) * den / (den * den + d2), 0.0, lam_max)) if (den * den + d2) > 1e-12 else 0.0
            lam = (m1 * lh + nu * l0) / (m1 + nu)
        lams[t] = lam
        s = (1 + (K - 1) * lam) / K
        p, _ = _hmm_step(p, q, s, K)
        out[t] = p
        v1 = v
    return (out, lams) if return_lam else out


def _kgrid(**over):
    """Luoi 48 diem cua KaPA (kapa_momd_n32) voi mot so hang so bi thay (E7 X3, X4)."""
    base = dict(eta=0.002, soft=True, delta=0.01, z=2.0, cbias=True, n0=32.0)
    base.update(over)
    return [dict(beta=b, nu=n, smax=m, lam0=l0, **base) for b, n, m, l0 in
            itertools.product((0.97, 0.99, 0.995), (10.0, 50.0), (0.995, 0.998), (0.0, 0.5, 0.9, 0.98))]


_E7 = {
    # X3: cat bo mot thanh phan
    "kapa_abl_noc": _kgrid(n0=1e12),      # (a) c co dinh 1/K (khong tru muc trung ngau nhien theo dong)
    "kapa_abl_noz": _kgrid(z=0.0),        # (b) khong dieu chuan theo nhieu (delta co dinh)
    "kapa_abl_nopr": _kgrid(),           # (c) khong tien nghiem -- nu = 0 dat o duoi
    "kapa_abl_k1": _kgrid(),              # (d) kappa tre mot, ham f_kapa_k1
    # X4: do nhay theo hang so (doi tung hang so mot)
    "kapa_s_eta001": _kgrid(eta=0.001), "kapa_s_eta005": _kgrid(eta=0.005),
    "kapa_s_n016": _kgrid(n0=16.0), "kapa_s_n064": _kgrid(n0=64.0),
    "kapa_s_d005": _kgrid(delta=0.005), "kapa_s_d02": _kgrid(delta=0.02),
    "kapa_s_z1": _kgrid(z=1.0), "kapa_s_z3": _kgrid(z=3.0),
}
for _g in _E7["kapa_abl_nopr"]:
    _g["nu"] = 0.0
GRIDS.update(_E7)
GRIDS["hmm_bma"] = [dict(rho=r) for r in (0.9, 0.97, 0.99, 0.995, 1.0)]
FUNCS.update({k: f_kapa_momb for k in _E7})
FUNCS["kapa_abl_k1"] = f_kapa_k1
FUNCS["hmm_bma"] = f_hmm_bma

# Nhom 3 G3 (2026-11-26): doi thu EM truc tuyen cho HMM doi xung (ham f_kapa_em,
# hau nghiem hai lat, quen rho, tien nghiem Beta ky vong 1/K), luoi 27 diem chon theo fold nhu moi bo loc. CHI THEM.
GRIDS["hmm_oem"] = [dict(g) for g in GRIDS["kapa_em"]]
FUNCS["hmm_oem"] = f_kapa_em
