"""e5_aggregate_pi4.py -- E5 (2026-11-20): gop ket qua do tre Raspberry Pi 4 (chi thu vien chuan, chay tren login node).

Vao: IN_DIR (mac dinh results/phase5_pi4/raw) = thu muc out/ keo ve tu Pi (run_e5_pi4.sh).
Hai cap lap: trong moi tien trinh lay trung vi cua NREP lan lap; giua 7 tien trinh doc lap bao trung vi, min, max
(va mean +- SD) cua cac trung vi do. Khong loai lan chay nao.
Ra (tu choi ghi de):
  results/phase5_pi4/backbone_latency.csv  model, threads, op, ms/batch, ms/cua so, overhead % so voi no_tta
  results/phase5_pi4/filter_latency.csv    dump, K, filter, us/cua so tren Pi, us/cua so HPC (timing.csv), ti le Pi/HPC
"""
import csv
import glob
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
IN = os.path.join(ROOT, os.environ.get("IN_DIR", "results/phase5_pi4/raw"))
OUTD = os.path.join(ROOT, "results/phase5_pi4")
O1, O2 = os.path.join(OUTD, "backbone_latency.csv"), os.path.join(OUTD, "filter_latency.csv")
for o in (O1, O2):
    if os.path.exists(o):
        raise FileExistsError(o)


def agg(v):
    return dict(n_runs=len(v), median=st.median(v), min=min(v), max=max(v), mean=st.mean(v),
                sd=st.stdev(v) if len(v) > 1 else 0.0)


rows = []
runs = {}
for f in sorted(glob.glob(os.path.join(IN, "*_t*_run*.json"))):
    d = json.load(open(f))
    runs.setdefault((d["model"], d["threads"]), []).append(d)
for (m, th), L in sorted(runs.items()):
    bs = {x["batch_size"] for x in L}
    if len(bs) != 1:
        raise RuntimeError(f"{m} t{th}: batch khac nhau")
    bs = bs.pop()
    base = agg([x["summary"]["no_tta"]["median"] for x in L])
    for op in ("no_tta", "bn_adapt", "cum_bn"):
        a = agg([x["summary"][op]["median"] for x in L])
        oh = agg([x["summary"][op]["overhead_pct_median"] for x in L])
        rows.append(dict(model=m, threads=th, op=op, n_runs=a["n_runs"], n_repeats=L[0]["n_repeats"], batch=bs,
                         ms_batch_median=round(a["median"], 2), ms_batch_min=round(a["min"], 2),
                         ms_batch_max=round(a["max"], 2), ms_batch_mean=round(a["mean"], 2), ms_batch_sd=round(a["sd"], 2),
                         ms_window_median=round(a["median"] / bs, 3),
                         overhead_pct_median=round(oh["median"], 1), overhead_pct_min=round(oh["min"], 1),
                         overhead_pct_max=round(oh["max"], 1), n_params=L[0]["n_params"]))
os.makedirs(OUTD, exist_ok=True)
with open(O1, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

hpc = {(r["dump"], r["filter"]): float(r["us_per_window"])
       for r in csv.DictReader(open(os.path.join(ROOT, "results/phase4/budget/timing.csv")))}
fr = {}
for f in sorted(glob.glob(os.path.join(IN, "timing_run*.csv"))):
    for r in csv.DictReader(open(f)):
        fr.setdefault((r["dump"], r["K"], r["filter"], r["hp"]), []).append(float(r["us_per_window"]))
rows2 = []
for (d, K, flt, hp), v in sorted(fr.items()):
    a = agg(v)
    h = hpc[(d, flt)]
    rows2.append(dict(dump=d, K=K, filter=flt, n_runs=a["n_runs"], us_pi_median=round(a["median"], 2),
                      us_pi_min=round(a["min"], 2), us_pi_max=round(a["max"], 2), us_hpc=h,
                      ratio_pi_hpc=round(a["median"] / h, 2) if h > 0 else "", hp=hp))
with open(O2, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows2[0].keys())); w.writeheader(); w.writerows(rows2)
for r in rows:
    print(f"{r['model']:15s} t{r['threads']} {r['op']:9s} {r['ms_batch_median']:8.2f} ms/batch "
          f"[{r['ms_batch_min']}, {r['ms_batch_max']}] OH {r['overhead_pct_median']:+.1f}%")
for r in rows2:
    print(f"{r['dump']:32s} {r['filter']:14s} Pi {r['us_pi_median']:7.2f} us [{r['us_pi_min']}, {r['us_pi_max']}] "
          f"HPC {r['us_hpc']}")
print(f"[SUCCESS] {O1} {O2}")
