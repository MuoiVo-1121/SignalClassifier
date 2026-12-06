import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("/home/claude/rerun/results_v2.json"))
runs = D["runs"]
def sel(key, w): return sorted([r for r in runs if r["key"] == key and r["window"] == w], key=lambda r: [42,123,7,2024,99].index(r["seed"]))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
                     "xtick.direction": "in", "ytick.direction": "in", "savefig.dpi": 300})
NAMES = ["No source", "Lamp-like", "Flame-like"]
COL = ["#4d4d4d", "#2166ac", "#d6604d"]

# ---------- Figure S24 ----------
Xte = np.load("/home/claude/rerun/work/data/processed_w100/X_test.npy")[:, :, 0]
yte = np.load("/home/claude/rerun/work/data/processed_w100/y_test.npy")
r42 = [r for r in sel("proposed", 100) if r["seed"] == 42][0]
fig, ax = plt.subplots(3, 2, figsize=(7.0, 8.4))
a = ax[0, 0]; t = np.arange(Xte.shape[1]) / 100
for c in range(3):
    idx = np.where(yte == c)[0][10]
    a.plot(t, Xte[idx], color=COL[c], lw=1.0, label=NAMES[c])
a.set_xlabel("Time (s)"); a.set_ylabel("Normalized photocurrent"); a.legend(frameon=False, fontsize=8, loc="upper right", ncol=1)
a.set_ylim(-0.05, 1.15)
a = ax[0, 1]; cm = np.array(r42["cm"])
a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
for i in range(3):
    for j in range(3):
        a.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
a.set_xticks(range(3)); a.set_yticks(range(3)); a.set_xticklabels(NAMES, fontsize=8); a.set_yticklabels(NAMES, fontsize=8)
a.set_xlabel("Predicted class"); a.set_ylabel("True class")
h = r42["history"]; ep = np.arange(1, len(h["loss"]) + 1)
a = ax[1, 0]
a.plot(ep, np.array(h["accuracy"]) * 100, color="#2166ac", lw=1.2, label="Training")
a.plot(ep, np.array(h["val_accuracy"]) * 100, color="#d6604d", lw=1.2, label="Validation")
a.set_xlabel("Epoch"); a.set_ylabel("Accuracy (%)"); a.legend(frameon=False, fontsize=8)
a = ax[1, 1]
a.plot(ep, h["loss"], color="#2166ac", lw=1.2, label="Training")
a.plot(ep, h["val_loss"], color="#d6604d", lw=1.2, label="Validation")
a.set_xlabel("Epoch"); a.set_ylabel("Cross-entropy loss"); a.legend(frameon=False, fontsize=8)
Z = np.load("/home/claude/rerun/seed42_dense1_test.npz")
assert bool(Z["identical"]), "seed-42 repeat differs from results_v2.json"
assert np.array_equal(Z["y"], yte)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
feat = Z["feat"]
pca = PCA(n_components=2).fit(feat); P2 = pca.transform(feat); evr = pca.explained_variance_ratio_
T2 = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(feat)
for a, E, xl, yl in ((ax[2, 0], P2, f"PC1 ({evr[0]*100:.0f}%)", f"PC2 ({evr[1]*100:.0f}%)"), (ax[2, 1], T2, "t-SNE 1", "t-SNE 2")):
    for c in range(3):
        a.scatter(E[yte == c, 0], E[yte == c, 1], s=8, color=COL[c], alpha=0.75, lw=0, label=NAMES[c])
    a.set_xlabel(xl); a.set_ylabel(yl)
ax[2, 0].legend(frameon=False, fontsize=8, loc="best", markerscale=1.5)
ax[2, 1].set_xticks([]); ax[2, 1].set_yticks([])
np.savez("/home/claude/rerun/seed42_projections.npz", pca=P2, tsne=T2, y=yte, evr=evr)
print("PCA explained variance", np.round(evr, 3))
for k, a in zip("abcdef", ax.flat):
    a.text(-0.2, 1.04, f"({k})", transform=a.transAxes, fontsize=10, fontweight="bold")
fig.tight_layout(); fig.savefig("/home/claude/rerun/figS28_v2.png"); plt.close(fig)

# ---------- Figure S25 ----------
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
a = ax[0]
for key in ("tiny", "proposed", "deep"):
    rr = sel(key, 100); p = rr[0]["params"]; acc = np.array([r["test_accuracy"] for r in rr]) * 100
    a.scatter([p] * len(acc), acc, s=14, color="#9e9e9e", zorder=2)
    a.errorbar(p, acc.mean(), yerr=acc.std(ddof=1), fmt="o", color="#2166ac", ms=6, capsize=3, zorder=3)
a.set_xscale("log"); a.set_xlabel("Trainable parameters"); a.set_ylabel("Test accuracy (%)")
a.axhline(100, color="#d6604d", ls="--", lw=0.9, label="Threshold rule (no trainable parameters)"); a.set_xlim(400, 2.5e5); a.legend(frameon=False, fontsize=7.5, loc="lower right")
a = ax[1]
for w in (50, 100, 200):
    rr = sel("proposed", w); acc = np.array([r["test_accuracy"] for r in rr]) * 100
    a.scatter([w / 100] * len(acc), acc, s=14, color="#9e9e9e", zorder=2)
    a.errorbar(w / 100, acc.mean(), yerr=acc.std(ddof=1), fmt="o", color="#2166ac", ms=6, capsize=3, zorder=3)
a.axhline(100, color="#d6604d", ls="--", lw=0.9)
a.set_xscale("log"); a.set_xticks([0.5, 1, 2]); a.set_xticklabels(["0.5", "1", "2"]); a.minorticks_off()
a.set_xlabel("Window length (s)"); a.set_ylabel("Test accuracy (%)")
lo = min(min(r["test_accuracy"] for r in runs) * 100 - 2, 95)
for k, a in zip("ab", ax):
    a.set_ylim(lo, 102.5); a.text(-0.2, 1.04, f"({k})", transform=a.transAxes, fontsize=10, fontweight="bold")
fig.tight_layout(); fig.savefig("/home/claude/rerun/figS29_v2.png"); plt.close(fig)
print("figs ok")
