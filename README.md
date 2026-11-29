# KaPA

Code, configurations and per-subject results for the paper

> **KaPA: Chance-Corrected Persistence Filtering for Test-Time Adaptation in EEG Emotion Recognition When the Stream Type Is Unknown**
> Thuong Duong Thi Mai and Huy Nguyen Phuong. Manuscript under review.

KaPA combines cumulative batch-normalization statistics (CumBN) with a hidden Markov filter. The self-transition probability of the filter follows a label persistence that is estimated online from the chance-corrected agreement of predictions one and two windows apart. On shuffled streams the estimate drops, so the filter smooths less.

## Repository layout

```
scripts/common/       filters, TTA methods and data loading shared by all scripts
  temporal_filters.py   KaPA and the temporal filters it is compared with
  tta_methods.py        source networks, training loop, BN-Adapt, TENT, T3A, LAME and other TTA baselines
  noniid_tta.py         RoTTA, NOTE, UnMix-TNS (reimplemented for EEG)
  stream_variants.py    stream orders (trial order, shuffled, blocks, truncated trials)
  seed_dataset.py       SEED / SEED-IV loader
scripts/              training of source models; dumping of window-level predictions for each BN input
                      (CumBN, moving-average BN, BN-Adapt and others are defined in the dump scripts)
scripts/analysis/     filtering, statistics (Wilcoxon, Holm, bootstrap CI) and table/figure generators
jobs/                 PBS job scripts used on our cluster (queue and resource lines are site specific)
results/              summary tables and per-subject results (see below)
third_party/          patch applied to EEGain
```

In `temporal_filters.py`, KaPA is the filter `kapa_momd_n32` (function `f_kapa_momb`). Its four constants are fixed in the grid definition: `eta=0.002`, `n0=32`, `delta=0.01`, `z=2.0`. The remaining entries of the grid are selected on validation subjects.

## Setup

```bash
# EEGain (CC BY 4.0) at the commit we used, with our patch
git clone https://github.com/EmotionLab/EEGain.git external/eegain
git -C external/eegain checkout d6892f5
git -C external/eegain apply ../../third_party/eegain_d6892f5.patch

# installs EEGain from external/eegain in editable mode
conda env create -f environment.yml
conda activate tta_emotion
```

The patch changes four things. EEGNet, DeepConvNet and ShallowConvNet build their classifier layer at construction time and return logits without a final softmax. The loader splits source subjects into disjoint training and validation subjects, and z-scores all sets with statistics of the source subjects. DEAP scores are no longer truncated to integers before thresholding. The patch also adds a GAMEEMO loader, which the paper does not use.

### Data

SEED, SEED-IV, DREAMER and AMIGOS are distributed by their providers under license agreements and are not included. Request them from the providers and place them under one folder:

```
$KAPA_DATA/SEED/  $KAPA_DATA/SEED_IV/  $KAPA_DATA/DREAMER.mat  $KAPA_DATA/AMIGOS/
```

`KAPA_DATA` defaults to `data/` in the repository root. Run all scripts from the repository root, or set `KAPA_ROOT`.

## Pipeline

| Step | Script | Job |
|---|---|---|
| Train source models, SEED / SEED-IV (LOSO, 15 subjects, 5 seeds) | `scripts/run_tta_seed.py` | `jobs/run_tta_seed.pbs` |
| Train source models, DREAMER / AMIGOS | `scripts/run_tta_dreamer.py`, `scripts/run_tta_amigos.py` | `jobs/run_tta_backbone_v2.pbs` |
| Dump window-level probabilities for each BN input | `scripts/phase1_dump_stream.py`, `phase4_dump_variants.py`, `phase8_dump_bnvariants.py`, `b5_build_dumps.py` | `jobs/phase1_dump*.pbs`, `phase4_dump_variants.pbs`, `phase8_dump_bnvariants.pbs` |
| Hyperparameter selection and filtering on trial-ordered streams | `scripts/analysis/phase1_filters.py` | `jobs/phase2_filters.pbs` |
| Mismatch scenario: selected on ordered streams, tested on shuffled streams | `scripts/analysis/phase3_mismatch.py`, `phase5_revmismatch.py` | `jobs/phase3_mismatch.pbs`, `jobs/e7_cpu.pbs` |
| Stream variants, ablations, budget-matched grids, timing | `scripts/analysis/phase4_*.py` | `jobs/phase4_*.pbs` |
| Statistics | `scripts/analysis/phase3_stats.py`, `e6_*.py`, `e7_*.py`, `b5_stats.py`, `nhom2_*.py`, `nhom3_*.py`, `sua_*.py`, `lambda_oracle.py` | `jobs/b5_stats.pbs`, `nhom3_cpu.pbs`, `sua_*.pbs` |
| Latency on Raspberry Pi 4 | `scripts/pi_bench_*.py`, `scripts/analysis/e5_*.py`, `phase4_timing.py` | `jobs/run_e5_pi4.sh`, `jobs/run_g5_pi4.sh` |
| Tables and figures of the paper | `scripts/analysis/access_*.py` | `jobs/sua_figs.pbs` |

Code comments are mostly in Vietnamese without diacritics.

## Results

Summary tables are stored as plain CSV under `results/<phase>/`, at the paths the analysis scripts read. Per-subject results of every configuration are compressed by phase in `results/archives/`. To restore the full layout:

```bash
cd results
for f in archives/*.tar.xz; do tar -xJf "$f"; done
```

Most per-subject files have one row per subject, scenario, BN input, filter and hyperparameter setting, with Accuracy, Balanced Accuracy and AUC. Window-level dumps and model checkpoints are not included.

| Paper element | Result file |
|---|---|
| Main session-1 comparison (Holm families) | `results/phase3/holm_main_v4.csv`, `holm_mismatch_v3.csv` and the `_ci` versions |
| Confirmation on sessions 2 and 3 | `results/phase5_e6/confirm_acc_bal.csv`, `vs_notta.csv` |
| Checks X1 to X6 and group 3 | `results/phase6_e7/e7_stats.csv`, `X5/x5_stats.csv`, `X6/x6_stats.csv`, `results/phase8_nhom3/` |
| Pooled per-person analysis | `results/phase7_nhom2/pooled_person.csv` |
| Component table and block streams | `results/phase9_sua/B1stats/b1_person.csv`, `summary/b2_safety.csv` |
| Cross-session check | `results/b5_xsess/stats2/b5_confirm.csv` |
| Latency | `results/phase5_pi4/`, `results/phase8_nhom3/G5/` |

## Reproducing the statistics

The summary tables can be rebuilt from the per-subject results without EEG data or GPUs. The analysis scripts need only NumPy and SciPy, but the Wilcoxon p-values depend on the SciPy version. The released tables were produced in two environments:

| Environment | Python | Packages | Tables |
|---|---|---|---|
| A | 3.10.20 | `reproduce/requirements_a.txt` (NumPy 2.2.5, SciPy 1.15.3) | session-1 Holm families, confirmation on sessions 2 and 3, cross-session check, component table |
| B | 3.12.7 | `reproduce/requirements_b.txt` (NumPy 1.26.4, SciPy 1.13.1) | comparison with no adaptation, checks X1 to X6, BN variants and online EM, block streams, latency |

```bash
cd results && for f in archives/*.tar.xz; do tar -xJf "$f"; done && cd ..
PY_A=/path/to/env_a/bin/python PY_B=/path/to/env_b/bin/python bash reproduce/reproduce_stats.sh
```

The script moves each released table to `reproduce/ref/`, regenerates it at the same path and compares the two cell by cell. In our check from a fresh clone, all 18 tables matched exactly, and the whole run took a few minutes on two CPU cores. With SciPy 1.15.3 in place of environment B, deltas and confidence intervals are unchanged and some p-values differ. One uncorrected p-value of a descriptive comparison then moves from 0.048 to 0.050, and no Holm-adjusted p-value crosses 0.05.

## License

Code: MIT (see `LICENSE`). The EEGain patch follows the EEGain license (CC BY 4.0). The datasets keep the licenses of their providers.
