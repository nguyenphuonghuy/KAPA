"""stream_variants.py -- chi so cac bien the dong tham do (2026-11-19). DUNG CHUNG cho
scripts/analysis/phase4_probe.py (danh gia) va scripts/phase4_dump_variants.py (chay CumBN that tren tung bien the),
de hai ben dung CUNG thu tu cua so theo cach dung. Chi numpy.

variants(n, tr, shuffle_seed) -> list (ten, idx, nguon_xap_xi):
  idx: chi so cua so (theo thu tu dump = thu tu trial) theo thu tu dong cua bien the.
  nguon_xap_xi: cach phase4_probe cu XAP XI dau vao CumBN khi khong co CumBN that:
     'order' -> P_bn_cum[idx];  'shuf' -> P_bn_cum_shuf[idx];  'o2s' -> nua dau P_bn_cum, nua sau P_bn_cum_shuf.
extra_shuffles(n, seeds) -> list (f'shuf{s}', RandomState(s).permutation(n)) cho kiem nhieu hoan vi (E2).
"""
import numpy as np

BLOCKS = (1, 2, 4, 8, 16, 64)
TRUNCS = (4, 8, 16)


def block_perm(n, b, seed=1):
    blocks = [np.arange(i, min(i + b, n)) for i in range(0, n, b)]
    order = np.random.RandomState(seed).permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def half_point(n, batch=32):
    return (n // 2 // batch) * batch  # cat o ranh gioi batch de nua dau CumBN chinh xac


def variants(n, tr, shuffle_seed):
    V = [("order", np.arange(n), "order")]
    for b in BLOCKS:
        V.append((f"block{b}", block_perm(n, b), "shuf"))
    for L in TRUNCS:
        V.append((f"trunc{L}", np.concatenate([np.where(tr == t)[0][:L] for t in dict.fromkeys(tr.tolist())]), "order"))
    half = half_point(n)
    rest = np.setdiff1d(np.arange(n), np.arange(half))
    rs = rest[np.random.RandomState(2).permutation(len(rest))]
    V.append(("o2s", np.concatenate([np.arange(half), rs]), "o2s"))
    sperm = np.random.RandomState(shuffle_seed).permutation(n)
    first = sperm[:half]; second = np.sort(np.setdiff1d(np.arange(n), first))
    V.append(("s2o", np.concatenate([first, second]), "shuf"))
    return V


def extra_shuffles(n, seeds=(1, 2, 3, 4)):
    return [(f"shuf{s}", np.random.RandomState(s).permutation(n)) for s in seeds]


def trial_perms(tr, seeds=(1, 2, 3)):
    """E7 X6 (2026-11-23): hoan vi THU TU TRIAL (giu thu tu cua so trong moi trial), RandomState(seed)."""
    tr = np.asarray(tr)
    trials = list(dict.fromkeys(tr.tolist()))
    out = []
    for s in seeds:
        order = np.random.RandomState(s).permutation(len(trials))
        out.append((f"tperm{s}", np.concatenate([np.where(tr == trials[i])[0] for i in order])))
    return out
