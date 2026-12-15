"""
run_experiments.py - reproducible testing for Stage 2, 4 and 5 of the project brief.

  python run_experiments.py                    # uses ./dataset/{fire,non_fire}
  python run_experiments.py --dataset path --seed 42

What it does (all numbers are computed from YOUR dataset - nothing is hard-coded):
  1. Stratified split into train / val / test (70/15/15) -> results/splits.csv
     (the classical method has no training, so 'train' is only used for YOLO later)
  2. Baseline detector with default parameters -> test metrics
  3. Parameter tuning on the VALIDATION set only (grid search), reported on TEST
  4. Improved detector (CLAHE pre-processing + texture filter) tuned on VALIDATION, reported on TEST
  5. Robustness test: darker / noisier / blurrier test images (baseline vs improved)
  6. Timing (ms per image), confusion matrices, failure-case images, CSV + PNG outputs in results/
"""
import argparse, itertools, json, os, time
import cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dip_tools as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
W = 480


def load(path):
    im = cv2.imread(path)
    if im is None:
        return None
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if im.shape[1] > W:
        im = cv2.resize(im, None, fx=W / im.shape[1], fy=W / im.shape[1], interpolation=cv2.INTER_AREA)
    return im


def split(items, seed, fr=(0.7, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for cls in (0, 1):
        sub = [it for it in items if it[1] == cls]
        sub = [sub[i] for i in rng.permutation(len(sub))]
        n = len(sub)
        n_tr = max(1, int(round(fr[0] * n)))
        n_va = max(1, int(round(fr[1] * n)))
        out["train"] += sub[:n_tr]
        out["val"] += sub[n_tr:n_tr + n_va]
        out["test"] += sub[n_tr + n_va:] or sub[-1:]
    return out


def run(images, labels, params):
    preds, times = [], []
    for im in images:
        t0 = time.perf_counter()
        r = T.detect_fire(im, **params)
        times.append((time.perf_counter() - t0) * 1000)
        preds.append(int(r["is_fire"]))
    return np.array(preds), float(np.mean(times))


def tune(images, labels, improved):
    best, best_f = None, -1
    grid = dict(v_min=[150, 180, 210], s_min=[50, 70, 100], min_pct=[0.5, 1.0, 2.0, 4.0])
    if improved:
        grid["texture_thr"] = [0, 15, 25]
        grid["pre"] = ["none", "clahe"]
    keys = list(grid)
    for combo in itertools.product(*grid.values()):
        p = dict(T.DEFAULT_FIRE_PARAMS)
        p.update(dict(zip(keys, combo)))
        preds, _ = run(images, labels, p)
        m = T.metrics_from_pairs(labels, preds)
        score = m["F1"] - 0.25 * m["FalseAlarmRate"]   # sensitivity vs false alarms trade-off
        if score > best_f:
            best, best_f = p, score
    return best


def perturb(im, kind):
    if kind == "darker (gamma 2.0)":
        return T.power_law(im, 2.0)
    if kind == "noise (sigma 25)":
        rng = np.random.default_rng(0)
        return T.to_uint8(im + rng.normal(0, 25, im.shape))
    if kind == "blur (k=9)":
        return cv2.GaussianBlur(im, (9, 9), 0)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(HERE, "dataset"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-class", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    items = [(f, T.label_from_path(f)) for f in T.list_images(a.dataset)]
    items = [(f, l) for f, l in items if l is not None]
    rng = np.random.default_rng(a.seed)
    cap = []
    for cls in (0, 1):
        sub = [it for it in items if it[1] == cls]
        cap += [sub[i] for i in rng.permutation(len(sub))[:a.max_per_class]]
    items = cap
    n1, n0 = sum(l for _, l in items), sum(1 - l for _, l in items)
    if n1 < 3 or n0 < 3:
        raise SystemExit(f"Need >=3 images per class (found fire={n1}, non_fire={n0}). "
                         "Run download_dataset.py first.")
    sp = split(items, a.seed)
    pd.DataFrame([(os.path.relpath(f, a.dataset), l, s) for s, v in sp.items() for f, l in v],
                 columns=["file", "label", "split"]).to_csv(os.path.join(OUT, "splits.csv"), index=False)
    print({k: len(v) for k, v in sp.items()}, "-> results/splits.csv")

    data = {}
    for s in ("val", "test"):
        ims = [load(f) for f, _ in sp[s]]
        keep = [i for i, im in enumerate(ims) if im is not None]
        data[s] = ([ims[i] for i in keep], np.array([sp[s][i][1] for i in keep]),
                   [sp[s][i][0] for i in keep])

    print("Tuning on validation set (this can take a few minutes)...")
    tuned = tune(*data["val"][:2], improved=False)
    improved = tune(*data["val"][:2], improved=True)
    configs = {"Baseline (default params)": dict(T.DEFAULT_FIRE_PARAMS),
               "Baseline tuned on val": tuned,
               "Improved (CLAHE + texture) tuned on val": improved}
    json.dump(configs, open(os.path.join(OUT, "parameters.json"), "w"), indent=2)

    ims, ys, paths = data["test"]
    rows, preds_store = [], {}
    for name, p in configs.items():
        pr, ms = run(ims, ys, p)
        preds_store[name] = pr
        m = T.metrics_from_pairs(ys, pr)
        rows.append(dict(Method=name, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
                         ms_per_image=round(ms, 1)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "test_results.csv"), index=False)
    print("\nTEST SET RESULTS\n", res.to_string(index=False))

    # robustness
    rob = []
    for kind in ("none", "darker (gamma 2.0)", "noise (sigma 25)", "blur (k=9)"):
        pim = [perturb(im, kind) for im in ims]
        for name in ("Baseline tuned on val", "Improved (CLAHE + texture) tuned on val"):
            pr, _ = run(pim, ys, configs[name])
            m = T.metrics_from_pairs(ys, pr)
            rob.append(dict(Condition=kind, Method=name, Accuracy=round(m["Accuracy"], 3),
                            F1=round(m["F1"], 3), FalseAlarmRate=round(m["FalseAlarmRate"], 3)))
    rob = pd.DataFrame(rob)
    rob.to_csv(os.path.join(OUT, "robustness.csv"), index=False)
    print("\nROBUSTNESS\n", rob.to_string(index=False))

    # chart
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(4)
    for i, r in enumerate(rows):
        ax.bar(x + i * 0.27, [r["Accuracy"], r["Precision"], r["Recall"], r["F1"]], 0.27, label=r["Method"])
    ax.set_xticks(x + 0.27)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7)
    ax.set_title("Test-set comparison")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "comparison.png"), dpi=150)

    # failure cases of the improved method
    last = list(configs)[-1]
    pr = preds_store[last]
    for tag, (tr, pd_) in {"false_alarm": (0, 1), "missed_fire": (1, 0)}.items():
        idx = [i for i in range(len(ys)) if ys[i] == tr and pr[i] == pd_][:6]
        for k, i in enumerate(idx):
            r = T.detect_fire(ims[i], **configs[last])
            cv2.imwrite(os.path.join(OUT, f"{tag}_{k}.jpg"), cv2.cvtColor(r["annotated"], cv2.COLOR_RGB2BGR))
    print("\nSaved CSVs, comparison.png and failure-case images in", OUT)


if __name__ == "__main__":
    main()
