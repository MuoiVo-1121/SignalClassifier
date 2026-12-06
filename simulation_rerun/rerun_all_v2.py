"""Single-environment re-run of the simulation study (deterministic ops).
Runs: proposed CNN (1 s) x 5 seeds, tiny and deep CNN x 5 seeds, window 0.5 s and 2 s x 5 seeds,
plus the fixed-threshold baseline. Protocol follows added_experiments/common_runner.py."""
import os, sys, json, time, platform, argparse
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
WORK = "/home/claude/rerun/work"
os.chdir(WORK); sys.path.insert(0, WORK)
import numpy as np
import tensorflow as tf
tf.config.experimental.enable_op_determinism()
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import preprocess as pre_mod
from models.cnn_model import build_cnn
from models.capacity_variants import build_tiny_cnn, build_deep_cnn
sys.path.insert(0, "/home/claude/repo/SignalClassifier/main_experiments")

SEEDS = [42, 123, 7, 2024, 99]; TRAIN_SEED = 42; EPOCHS = 80; BATCH = 64; LR = 1e-3
WIN = {50: (12, 25), 100: (25, 50), 200: (50, 100)}
OUT = "/home/claude/rerun/results_v2.json"

def run(builder, key, seed, w):
    tr, ev = WIN[w]
    saved = {k: getattr(pre_mod, k) for k in ("RANDOM_SEED", "WINDOW_SIZE", "TRAIN_STEP", "EVAL_STEP")}
    pre_mod.RANDOM_SEED, pre_mod.WINDOW_SIZE, pre_mod.TRAIN_STEP, pre_mod.EVAL_STEP = seed, w, tr, ev
    pdir = f"data/processed_w{w}"
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        pre_mod.preprocess(raw_dir="data/raw", processed_dir=pdir)
    for k, v in saved.items(): setattr(pre_mod, k, v)
    L = lambda n: np.load(os.path.join(pdir, n))
    Xtr, Xva, Xte, ytr, yva, yte = (L("X_train.npy"), L("X_val.npy"), L("X_test.npy"),
                                    L("y_train.npy"), L("y_val.npy"), L("y_test.npy"))
    tf.keras.utils.set_random_seed(TRAIN_SEED)
    model = builder(timesteps=Xtr.shape[1])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = [EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True, verbose=0),
          ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=0)]
    t0 = time.perf_counter()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=BATCH,
                  callbacks=cb, verbose=0, shuffle=True)
    dt = time.perf_counter() - t0
    yp = np.argmax(model.predict(Xte, verbose=0), axis=1)
    r = dict(key=key, seed=seed, window=w, params=int(model.count_params()),
             test_accuracy=float(accuracy_score(yte, yp)), macro_f1=float(f1_score(yte, yp, average="macro")),
             n_errors=int((yp != yte).sum()), n_test=int(len(yte)), epochs=len(h.history["loss"]),
             train_s=round(dt, 1), cm=confusion_matrix(yte, yp, labels=[0, 1, 2]).tolist(),
             history={k: [float(x) for x in v] for k, v in h.history.items() if k != "learning_rate"})
    print(f"{key:9s} w{w:<3d} seed {seed:<5d} acc {r['test_accuracy']*100:6.2f}%  err {r['n_errors']}/{r['n_test']}  "
          f"ep {r['epochs']}  {dt:.0f}s", flush=True)
    return r

def threshold_baseline():
    from baseline import threshold_classifier
    res = {}
    for w in (50, 100, 200):
        tr, ev = WIN[w]
        saved = {k: getattr(pre_mod, k) for k in ("RANDOM_SEED", "WINDOW_SIZE", "TRAIN_STEP", "EVAL_STEP")}
        pre_mod.RANDOM_SEED, pre_mod.WINDOW_SIZE, pre_mod.TRAIN_STEP, pre_mod.EVAL_STEP = 42, w, tr, ev
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            pre_mod.preprocess(raw_dir="data/raw", processed_dir=f"data/processed_w{w}")
        for k, v in saved.items(): setattr(pre_mod, k, v)
        Xte = np.load(f"data/processed_w{w}/X_test.npy"); yte = np.load(f"data/processed_w{w}/y_test.npy")
        yp = threshold_classifier(Xte)
        res[w] = dict(test_accuracy=float(accuracy_score(yte, yp)), n_test=int(len(yte)),
                      cm=confusion_matrix(yte, yp, labels=[0, 1, 2]).tolist())
        print(f"threshold w{w}: {res[w]['test_accuracy']*100:.2f}% of {len(yte)}", flush=True)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS); a = ap.parse_args()
    data = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": []}
    data["env"] = dict(python=platform.python_version(), tensorflow=tf.__version__, numpy=np.__version__,
                       platform=platform.platform(), threads="intra 2, inter 1", deterministic_ops=True)
    done = {(r["key"], r["window"], r["seed"]) for r in data["runs"]}
    plan = [("proposed", build_cnn, 100), ("tiny", build_tiny_cnn, 100), ("deep", build_deep_cnn, 100),
            ("proposed", build_cnn, 50), ("proposed", build_cnn, 200)]
    if a.only is not None:
        plan = [p for p in plan if f"{p[0]}_w{p[2]}" in a.only]
    if "threshold" not in data:
        data["threshold"] = threshold_baseline()
    for key, b, w in plan:
        for s in a.seeds:
            if (key, w, s) in done: continue
            data["runs"].append(run(b, key, s, w))
            json.dump(data, open(OUT, "w"), indent=1)
    json.dump(data, open(OUT, "w"), indent=1)
    print("DONE", flush=True)
