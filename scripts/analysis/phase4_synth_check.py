import sys, numpy as np
sys.path.insert(0,"scripts/common")
from temporal_filters import FUNCS, GRIDS, _softmax
def make(K, L, n, noise, rng, imb=None):
    p = np.ones(K)/K if imb is None else np.array(imb)
    if L == 1: y = rng.choice(K, n, p=p)
    else: y = np.concatenate([np.full(L, rng.choice(K, p=p)) for _ in range(n//L+1)])[:n]
    return _softmax(np.eye(K)[y]*1.0 + rng.normal(0, noise, (n, K))), y
acc=lambda P,y:(P.argmax(1)==y).mean()
F=["none","kadapt","kapa_mom","oatta_llr"]
rng=np.random.default_rng(1)
for K in (3,4):
    dev=[make(K,56,840,1.3,rng) for _ in range(4)]
    best={}
    for f in F:
        g=max(GRIDS[f], key=lambda h: np.mean([acc(FUNCS[f](Q,**h),y) for Q,y in dev]))
        best[f]=g
    print(f"\n## K={K}  hp chon tren dong 'theo trial' gia lap"); [print(" ",f,best[f]) for f in F]
    regimes=[("trial56",56,840,None,None),("first32",56,840,None,32),("first128",56,840,None,128),
             ("block16",16,840,None,None),("block8",8,840,None,None),("block4",4,840,None,None),("block2",2,840,None,None),
             ("shuf",1,840,None,None),("trial8",8,840,None,None),("imb_trial",56,840,[0.6]+[0.4/(K-1)]*(K-1),None),
             ("imb_shuf",1,840,[0.6]+[0.4/(K-1)]*(K-1),None),("short_stream",56,168,None,None)]
    print("regime        "+" ".join(f"{f:>9s}" for f in F))
    for name,L,n,imb,pref in regimes:
        res=np.zeros(len(F))
        for rep in range(8):
            Q,y=make(K,L,n,1.3,rng,imb)
            for i,f in enumerate(F):
                P=FUNCS[f](Q,**best[f]); res[i]+= acc(P[:pref],y[:pref]) if pref else acc(P,y)
        res/=8; print(f"{name:13s} "+" ".join(f"{x:9.3f}" for x in res))
