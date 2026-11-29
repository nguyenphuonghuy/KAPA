"""phase2_pairwise.py -- so cap CumBN+kadapt voi doi thu tren tung nguoi (Wilcoxon, chua hieu chinh). Doc results/phase2/filters/."""
import csv,glob,os,re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
acc=defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for f in sorted(glob.glob("results/phase2/filters/*_filters.csv")):
    m=re.match(r"(.+)_(eegnet|deepconvnet|shallowconvnet)_seed(\d+)_filters\.csv",os.path.basename(f))
    for r in csv.DictReader(open(f)):
        acc[(m.group(1),m.group(2))][(r["scenario"],r["input"],r["filter"])][r["subject_id"]].append(float(r["acc"]))
P={"order":("order","bn_cum","kadapt"),"shuf":("shuf","bn_cum_shuf","kadapt")}
C={"order":[("order","rotta","none"),("order","rotta","kadapt"),("order","bn_cum","oatta"),("order","bn_cum","sticky"),("order","bn_cum","none")],
   "shuf":[("shuf","rotta_shuf","none"),("shuf","bn_cum_shuf","oatta"),("shuf","bn_cum_shuf","sticky"),("shuf","bn_adapt_shuf","none"),("shuf","bn_cum_shuf","none")]}
for key in sorted(acc):
    A=acc[key]; s=sorted(A[P["order"]])
    for sc in ("order","shuf"):
        a=np.array([np.mean(A[P[sc]][i]) for i in s]); out=[]
        for c in C[sc]:
            b=np.array([np.mean(A[c][i]) for i in s]); d=a-b
            p=wilcoxon(d).pvalue if np.any(d!=0) else 1
            out.append(f"{c[1]}+{c[2]}:{d.mean():+.3f}({int((d>0).sum())}/{len(d)},p={p:.3f})")
        print(key[0],key[1],sc," | ".join(out))
