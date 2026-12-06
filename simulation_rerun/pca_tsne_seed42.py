"""Seed 42 of the proposed CNN (1 s windows) from the single-environment re-run, repeated exactly as in
rerun_all.run(), then the penultimate-layer (dense1) features of the 267 test windows are saved for PCA and t-SNE."""
import os, sys, json, io, contextlib, time
sys.path.insert(0, "/home/claude/rerun")
import rerun_all_v2 as R                      # sets determinism, WORK and imports exactly as in the re-run
import numpy as np, tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

seed, w = 42, 100
tr, ev = R.WIN[w]
saved = {k: getattr(R.pre_mod, k) for k in ("RANDOM_SEED", "WINDOW_SIZE", "TRAIN_STEP", "EVAL_STEP")}
R.pre_mod.RANDOM_SEED, R.pre_mod.WINDOW_SIZE, R.pre_mod.TRAIN_STEP, R.pre_mod.EVAL_STEP = seed, w, tr, ev
pdir = f"data/processed_w{w}"
with contextlib.redirect_stdout(io.StringIO()):
    R.pre_mod.preprocess(raw_dir="data/raw", processed_dir=pdir)
for k, v in saved.items(): setattr(R.pre_mod, k, v)
L = lambda n: np.load(os.path.join(pdir, n))
Xtr, Xva, Xte, ytr, yva, yte = (L("X_train.npy"), L("X_val.npy"), L("X_test.npy"), L("y_train.npy"), L("y_val.npy"), L("y_test.npy"))
tf.keras.utils.set_random_seed(R.TRAIN_SEED)
model = R.build_cnn(timesteps=Xtr.shape[1])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=R.LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cb = [EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True, verbose=0),
      ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=0)]
h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=R.EPOCHS, batch_size=R.BATCH, callbacks=cb, verbose=0, shuffle=True)
yp = np.argmax(model.predict(Xte, verbose=0), axis=1)
acc, ep, cm = float(accuracy_score(yte, yp)), len(h.history["loss"]), confusion_matrix(yte, yp, labels=[0, 1, 2]).tolist()
ref = [r for r in json.load(open("/home/claude/rerun/results_v2.json"))["runs"] if r["key"] == "proposed" and r["window"] == w and r["seed"] == seed][0]
same = (acc, ep, cm) == (ref["test_accuracy"], ref["epochs"], ref["cm"])
print(f"seed 42: acc {acc:.4f} epochs {ep} cm {cm} | results.json acc {ref['test_accuracy']:.4f} epochs {ref['epochs']} | IDENTICAL={same}", flush=True)
feat = tf.keras.Model(model.input, model.get_layer("dense1").output).predict(Xte, verbose=0)
np.savez("/home/claude/rerun/seed42_dense1_test.npz", feat=feat, y=yte, yp=yp, acc=acc, epochs=ep, identical=same)
print("features", feat.shape, "saved", flush=True)
