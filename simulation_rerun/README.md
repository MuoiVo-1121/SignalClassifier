# Single-environment re-run of the simulation study (2026-12-05)

Every simulation number and panel in the Supporting Information (Table S8,
Figures S28 and S29) comes from this run.

## What was run

- **Code:** `added_experiments` of this repository at commit e8e379f, unchanged.
  `rerun_all_v2.py` only calls its `preprocess.py`, its `models/` and the threshold
  rule in `main_experiments/baseline.py`.
- **Environment:** Python 3.13.18, TensorFlow 2.21.0, NumPy 2.5.3, CPU,
  `TF_DETERMINISTIC_OPS=1` with `tf.config.experimental.enable_op_determinism()`,
  2 intra-op and 1 inter-op threads.
- **Protocol (as in `added_experiments/common_runner.py`):** Adam (learning rate
  1e-3, batch 64), sparse categorical cross-entropy, at most 80 epochs, early
  stopping on validation accuracy (patience 20), ReduceLROnPlateau on validation
  loss (factor 0.5, patience 8). Training seed fixed at 42; preprocessing seeds 42,
  123, 7, 2024 and 99. The raw traces and the test set are identical across seeds.
- **Configurations:** tiny (771 parameters), proposed (10,755) and deep (97,283)
  CNN with 1 s windows; proposed CNN with 0.5 s and 2 s windows; the fixed threshold
  rule (no trainable parameters).

## Results (test accuracy, %, mean ± s.d. over five seeds)

| Configuration | Accuracy |
|---|---|
| Tiny CNN (771 parameters), 1 s | 99.85 ± 0.21 |
| Proposed CNN (10,755), 1 s | 99.63 ± 0.53 |
| Deep CNN (97,283), 1 s | 100.00 ± 0.00 |
| Proposed CNN, 0.5 s | 99.78 ± 0.31 |
| Proposed CNN, 2 s | 96.82 ± 2.03 |
| Threshold rule (no parameters) | 100.00 at every window length |

Per-seed values are in `results_v2.json` and SI Table S8.

## Files

| File | Content | In the SI |
|---|---|---|
| `rerun_all_v2.py` | Runs every configuration; resumable (skips runs already in the results file) | Table S8 |
| `results_v2.json` | Every run: accuracy, macro-F1, errors, epochs, confusion matrix, training history; the environment; the threshold rule | Table S8, Figure S29 |
| `pca_tsne_seed42.py` | Repeats seed 42 of the proposed CNN (1 s), checks that it is identical to `results_v2.json`, saves the 64 penultimate-layer features of the 267 test windows | Figure S28e and S28f |
| `seed42_dense1_test.npz` | Those features, with true and predicted labels | Figure S28e and S28f |
| `figs_v2.py` | Makes both figures from the files above | |
| `seed42_projections.npz` | PCA and t-SNE (perplexity 30) coordinates used in the figure | Figure S28e and S28f |
| `figS28_v2.png` | Signals, confusion matrix, training curves, PCA and t-SNE (seed 42) | Figure S28 |
| `figS29_v2.png` | Accuracy versus parameter count and versus window length | Figure S29 |

## Why there is a superseded run

A first re-run on 2026-12-01 used the same code and software on another machine
(`superseded_2026-12-01/results.json`). It did not save the penultimate-layer
features needed for the PCA and t-SNE panels. Repeating seed 42 on a second machine
gave a different model, because individual seeds depend on the processor. To keep
every table and panel from one run, the whole study was run again once on one
machine (this folder).

The two runs differ seed by seed. For example, seed 42 of the tiny CNN gave 89.89%
in the superseded run and 100.00% here, and seed 2024 of the proposed CNN with 2 s
windows gave 98.48% there and 93.94% here. Means over five seeds in the superseded
run: tiny 97.53 ± 4.28, proposed 99.78 ± 0.33, deep 99.63 ± 0.65, 0.5 s 99.37 ±
0.49, 2 s 99.09 ± 0.34; the threshold rule gave 100.00% in both. The SI reports
only this folder's run.

## To repeat

```bash
python -m venv .venv                 # outside the repository folder
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install tensorflow==2.21.0 numpy==2.5.3 scikit-learn pandas matplotlib
# copy added_experiments/ to a working folder, then set WORK, OUT and the
# main_experiments path at the top of rerun_all_v2.py, and the paths in
# pca_tsne_seed42.py and figs_v2.py (they still hold /home/claude/rerun/...)
python rerun_all_v2.py
python pca_tsne_seed42.py
python figs_v2.py
```

On the same TensorFlow version and processor the numbers match `results_v2.json`.
On another processor, individual seeds can differ, as the superseded run shows.
