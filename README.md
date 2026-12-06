# SignalClassifier: simulation design study of a 1D-CNN for photocurrent signals

This repository holds the code, simulated data and results of the simulation-based
design study of a one-dimensional convolutional neural network (1D-CNN) that is
reported in the Supporting Information (section "Simulation-Based Design Study of a
1D-CNN Classifier") of:

T. M. Vo, Y. Kim, C. W. Bark, *Solution-Processed Self-Powered ZnGa₂O₄/Cu₂O
Heterojunction Photodiodes for Temporal-Feature-Based Flame Sensing*.
The DOI will be added upon publication.

## Scope

- **All signals here are simulated.** Three AR(1) recordings (300 s at 100 Hz per
  class) model "No source", a "Lamp-like" source (weakly correlated, ρ ≈ 0.06) and a
  "Flame-like" source (turbulence-correlated, ρ ≈ 0.90). The lamp-like and flame-like
  classes share the same mean and standard deviation and differ only in temporal
  autocorrelation. No measured photocurrent data are included.
- **The simulation is a design study.** It was used to choose the CNN size and the
  window length, and to check that a small CNN learns an autocorrelation difference
  from finite training data. It is not evidence of performance on measured signals.
  A fixed threshold rule on the mean absolute first difference, with no trainable
  parameters, also classifies the simulated test set without error.
- **The measured-data analysis is reported in the main text** (five temporal
  descriptors with logistic regression, and a 1,505-parameter 1D-CNN trained on the
  measured recordings; SI Tables S3 and S4). The measured recordings and that analysis
  code are available from the corresponding author upon reasonable request.

## Numbers reported in the SI

Every simulation number and panel in the SI (Table S8, Figures S28 and S29) comes
from one deterministic re-run in a single software environment, stored in
[`simulation_rerun/`](simulation_rerun/).

| Configuration | Trainable parameters | Test windows | Test accuracy (%), mean ± s.d. over 5 seeds |
|---|---|---|---|
| Tiny CNN, 1 s windows | 771 | 267 | 99.85 ± 0.21 |
| Proposed CNN, 1 s windows | 10,755 | 267 | 99.63 ± 0.53 |
| Deep CNN, 1 s windows | 97,283 | 267 | 100.00 ± 0.00 |
| Proposed CNN, 0.5 s windows | 10,755 | 537 | 99.78 ± 0.31 |
| Proposed CNN, 2 s windows | 10,755 | 132 | 96.82 ± 2.03 |
| Threshold rule | none | 267, 537 and 132 | 100.00 at each window length |

Environment: Python 3.13.18, TensorFlow 2.21.0, NumPy 2.5.3, CPU, deterministic
operations, 2 intra-op and 1 inter-op threads. The five seeds (42, 123, 7, 2024, 99)
vary the preprocessing (augmentation noise and shuffling); the training seed is fixed
at 42. Per-seed values are in `simulation_rerun/results_v2.json` and SI Table S8.

## Repository layout

```
├── simulation_rerun/    single-environment re-run behind SI Table S8 and Figures S28 and S29
├── added_experiments/   preprocessing, models and simulated recordings used by the re-run;
│                        also earlier development runs
└── main_experiments/    original pipeline (threshold rule in baseline.py);
                         also earlier development runs
```

### simulation_rerun/ (reported in the SI)

| File | Content |
|---|---|
| `rerun_all_v2.py` | Runs every configuration in the table above; resumable |
| `results_v2.json` | Every run: accuracy, macro-F1, errors, epochs, confusion matrix, training history, environment |
| `pca_tsne_seed42.py` | Repeats seed 42, checks that it is identical to `results_v2.json`, saves the penultimate-layer features |
| `figs_v2.py` | Makes `figS28_v2.png` (SI Figure S28) and `figS29_v2.png` (SI Figure S29) |
| `seed42_dense1_test.npz`, `seed42_projections.npz` | Penultimate-layer features of the 267 test windows, and their PCA and t-SNE coordinates |
| `superseded_2026-12-01/` | An earlier re-run of the same code on another machine, kept for transparency (see `simulation_rerun/README.md`) |

### added_experiments/ and main_experiments/ (code used by the re-run, and earlier runs)

The re-run imports, unchanged at commit e8e379f, `added_experiments/preprocess.py`,
`added_experiments/models/cnn_model.py`, `added_experiments/models/capacity_variants.py`
and `threshold_classifier` from `main_experiments/baseline.py`, and reads the
simulated recordings in `added_experiments/data/raw/`.

The results, figures and weights stored in `exports/`, `exports_added/`, `weights/`
and `weights_added/` come from earlier development runs in two other environments
(TensorFlow 2.13 on macOS and Colab, and TensorFlow 2.21 on Windows). Their numbers
differ from the re-run and are **not** the numbers reported in the manuscript or the
SI, and figure and table numbers named in those files refer to an earlier draft. The
LSTM comparison, the logistic regression and random forest baselines on simulated
data, the supply-ripple and spike analyses, and the noise sweep
(`noise_robustness.py`) are not reported in the current manuscript.

## Reproducibility notes

1. **Determinism.** On the same machine and software versions, repeating a
   configuration gives identical results (`pca_tsne_seed42.py` checks seed 42).
   On another processor, individual seeds can differ: the superseded re-run on a
   second machine gave per-seed accuracies from 89.89% to 100.00% for the same code
   (`simulation_rerun/superseded_2026-12-01/results.json`).
2. **Paths.** The scripts in `simulation_rerun/` keep the absolute paths of the
   machine that ran them (`/home/claude/rerun/...`). To repeat the study, copy
   `added_experiments/` to a working folder and set `WORK`, `OUT` and the
   `main_experiments` path at the top of `rerun_all_v2.py`, then the paths in
   `pca_tsne_seed42.py` and `figs_v2.py`.
3. **One realization.** Training, validation and test windows come from one simulated
   trace per class (temporal 70, 15 and 15% split), so the accuracies describe a
   single realization of the signal model.

## License

MIT (see `LICENSE`).
