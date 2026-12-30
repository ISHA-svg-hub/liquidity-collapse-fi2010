# Before the Book Runs Dry: Early Warning of Liquidity Collapse in Limit Order Books

Code and results for onset-level liquidity-collapse prediction on FI-2010.

**Author:** Isha Sonawane, Vishwakarma University, Pune, India

## Key findings

**1. Common evaluation shortcuts create a false sense of predictability.** With data, features and model architecture unchanged, scoring collapses already underway and shuffling overlapping windows lifts the network from ROC-AUC 0.74 to 0.99.

| Protocol (TCN+LSTM+Attention, 3 seeds) | AUC-PR | ROC-AUC |
|---|---|---|
| Strict, out-of-time onset prediction | 0.057 | 0.74 |
| Loose target, shuffled split | 0.757 | 0.99 |

**2. A two-variable baseline is hard to beat.** Logistic regression on current spread and depth reaches test AUC-PR 0.104 (5.6 times the base rate of 0.0186), against 0.054 for TCN+LSTM+Attention (5 seeds).

**3. The baseline ranking holds on unseen stocks.** In leave-one-stock-out tests, it has a higher AUC-PR than the network on all five stocks.

## What the code covers

- Onset-level labels with stock-specific thresholds taken from training data only
- Statistical, tree-based and deep baselines, including DeepLOB
- Paired block-bootstrap intervals
- Sensitivity to collapse thresholds and prediction horizon
- Evaluation-protocol audit and leave-one-stock-out tests

## Structure

    src/       pipeline and experiment scripts
    results/   result tables (CSV) and figures
    logs/      training logs from the original runs

## Data

FI-2010 (Ntakaris et al., 2018; CC BY 4.0), decimal-precision no-auction files: fold 7 training plus days 8–10. The data is not stored in this repository. From the repository root:

```bash
git clone --depth 1 https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books.git deeplob
mkdir -p data && unzip deeplob/data/data.zip -d data
python -c "import numpy as np,glob;[np.save(f[:-4]+'.npy',np.loadtxt(f)[:40].T) for f in glob.glob('data/*.txt')]"
```

## Run

CPU is enough; allow a few hours. Run from the repository root, in this order.

```bash
pip install -r requirements.txt
python src/run_main.py          # baselines and deep models
python src/run_extra.py         # post-hoc hybrid; threshold and horizon sensitivity
python src/analyze.py           # main table, bootstrap, LFI, figures
python src/matched.py           # equal-alarm-rate comparison
python src/stocks_figures.py    # per-stock and alarm-rate results, figures
python src/audit_unseen.py      # evaluation-protocol audit, leave-one-stock-out
```

`src/explore.py` and `src/freq.py` are exploratory checks of segmentation and event counts. Network results can differ slightly between machines.

## Where each result comes from

| Paper | File in `results/` |
|---|---|
| Table 3 (test results) | `main_table.csv`, `bootstrap.csv`, `matched.csv` |
| Table 4 (ablation) | `main_table.csv` |
| Table 5 (probability vs. LFI) | `lfi.csv` |
| Table 6 (sensitivity) | `sensitivity.csv` |
| Table 7 (protocol audit) | `audit.csv` |
| Table 8 (leave-one-stock-out) | `loso.csv` |
| Fig. 1, 2, 3 | `fig_pr.png`, `fig_ci.png`, `op.png` |
