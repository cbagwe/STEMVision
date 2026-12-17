"""Final step: train the height models, choose the best candidate of every image, and score the test images.

The weights of the choice are learned by cross-validation on the training images: each image is judged with height
models that have not seen its structure. The test images are only used for the final scores.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.optimize import minimize

from .heights import HeightNet, corrected, predict_heights, prepare, train_heights
from .metrics import evaluate, rmsd
from .structure import Structure

FOLDS, MODELS_PER_FOLD = 4, 2
FEATURES = ("image_match", "image_similarity", "chemical_distance", "unusual_orientation", "expected_z_error")


# ------------------------------------------------------------------ training on one or several GPUs
def _worker(rank: int, jobs: list, items_path: str, devices: list, epochs: int, batch: int):
    torch.set_num_threads(2)  # several processes share the CPU
    with open(items_path, "rb") as fh:
        items = pickle.load(fh)
    for path, rows, seed in jobs[rank::len(devices)]:
        name = os.path.basename(path)
        log = lambda text, **kw: print(f"[{name}] {text}", flush=True)
        state = train_heights([items[i] for i in rows], devices[rank], epochs=epochs, batch=batch, seed=seed, log=log)
        torch.save(state, path + ".part")
        os.replace(path + ".part", path)


def _load(paths: list, device) -> list:
    models = [HeightNet().to(device) for _ in paths]
    for m, p in zip(models, paths):
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
    return models


# ------------------------------------------------------------------ choice of the candidate
def features(item: list, expected: np.ndarray) -> np.ndarray:
    """One row per candidate with the values named in ``FEATURES``; the first three compare with the image's best candidate."""
    g = np.array([c["glob"] for c in item])
    return np.c_[g[:, 8], g[:, 9], g[:, 10], 1 - g[:, 3], expected * 5]


def learn_choice(feats: list, errors: list) -> np.ndarray:
    """Weights with the lowest mean RMSD(x, y, z) when every candidate is chosen with probability softmax(features @ weights)."""
    k = max(map(len, feats))
    X, E, M = np.zeros((len(feats), k, len(FEATURES))), np.ones((len(feats), k)), np.zeros((len(feats), k), bool)
    for i, (f, e) in enumerate(zip(feats, errors)):
        if len(f):
            X[i, :len(f)], M[i, :len(f)] = f, True
            E[i, :len(f)] = np.minimum(np.where(np.isnan(e), 1, e), 1.5)  # wrong number of atoms counts as 1 A

    def loss(w):
        s = np.where(M, X @ w, -1e9)
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        mean = (p * E).sum(1)
        return mean.mean() + 1e-4 * (w @ w), np.einsum("nk,nkj->j", p * (E - mean[:, None]), X) / len(X) + 2e-4 * w

    return min((minimize(loss, np.array([1, .5, -.5, -.3, 0]) * s, jac=True, method="L-BFGS-B") for s in (1, 4)), key=lambda r: r.fun).x


def choose(fitted: list, feats: np.ndarray, z: list, weights: np.ndarray) -> Structure:
    if not fitted:  # no training structure has this ratio of elements
        return Structure([3, 3, 18, 90, 90, 90], [], np.zeros((0, 3)))
    k = int(np.argmax(feats @ weights))
    return corrected(fitted[k], z[k])


def without_height_model(fitted: list, item: list) -> Structure:
    """For comparison: heights of the template, candidate chosen by a simple fixed score."""
    if not fitted:
        return Structure([3, 3, 18, 90, 90, 90], [], np.zeros((0, 3)))
    k = int(np.argmax([c["base"] for c in item]))
    return corrected(fitted[k], item[k]["z"])


# ------------------------------------------------------------------ everything together
def run(train_ds, test_ds, out_dir: str, devices: list, epochs: int, batch: int, models: int, parallel: int = 1, workers: int | None = None, log=print) -> tuple:
    """Returns (predicted test structures, results). ``parallel``: models trained at the same time on each device."""
    fits, items = {}, {}
    for name in ("train", "test"):
        path = os.path.join(out_dir, f"fits_{name}.pkl")
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found: run `python -m stemvision fit` first")
        with open(path, "rb") as fh:
            raw = fh.read()
        fits[name] = pickle.loads(raw)["fits"]
        if name == "train":
            key = hashlib.sha256(raw + repr((epochs, batch)).encode()).hexdigest()[:8]  # new fits or settings need new models
    log("preparing the candidates", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        items["train"] = list(pool.map(prepare, zip(fits["train"], train_ds.structures), chunksize=8))
        items["test"] = list(pool.map(prepare, ((f, None) for f in fits["test"]), chunksize=8))  # true test structures are not used

    n = len(items["train"])
    fold = np.random.default_rng(0).permutation(n) % FOLDS
    folder = os.path.join(out_dir, f"height_models_{key}")
    os.makedirs(folder, exist_ok=True)
    final = [(os.path.join(folder, f"final_{s}.pt"), np.arange(n), s) for s in range(models)]
    cv = {f: [(os.path.join(folder, f"fold{f}_{s}.pt"), np.flatnonzero(fold != f), s) for s in range(MODELS_PER_FOLD)] for f in range(FOLDS)}
    jobs = [j for j in [*final, *(j for f in cv.values() for j in f)] if not os.path.exists(j[0])]
    if jobs:
        log(f"training {len(jobs)} height models on {len(devices)} device(s): {', '.join(devices)}", flush=True)
        path = os.path.join(folder, "training_input.pkl")
        with open(path, "wb") as fh:
            pickle.dump(items["train"], fh)
        torch.multiprocessing.spawn(_worker, args=(jobs, path, devices * parallel, epochs, batch), nprocs=len(devices) * parallel)
        os.remove(path)

    # cross-validation: correct every training image with models that have not seen it
    device, res = devices[0], [None] * n
    for f, js in cv.items():
        rows = np.flatnonzero(fold == f)
        for i, r in zip(rows, predict_heights(_load([j[0] for j in js], device), [items["train"][i] for i in rows], device)):
            res[i] = r
    feats = [features(it, r[1]) if it else np.zeros((0, len(FEATURES))) for it, r in zip(items["train"], res)]
    new = [[corrected(c, z) for c, z in zip(f, r[0])] for f, r in zip(fits["train"], res)]
    with ProcessPoolExecutor(workers) as pool:
        errors = list(pool.map(_errors, zip(new, train_ds.structures), chunksize=16))
    cv_preds = [None] * n
    for f in range(FOLDS):  # weights from the other folds only
        w = learn_choice([feats[i] for i in np.flatnonzero(fold != f)], [errors[i] for i in np.flatnonzero(fold != f)])
        for i in np.flatnonzero(fold == f):
            cv_preds[i] = choose(fits["train"][i], feats[i], res[i][0], w)
    weights = learn_choice(feats, errors)
    result = {"weights_of_the_choice": dict(zip(FEATURES, weights.tolist())),
              "cross_validation_on_training_images": {
                  "without_height_model": evaluate([without_height_model(f, it) for f, it in zip(fits["train"], items["train"])], train_ds.structures),
                  "final_method": evaluate(cv_preds, train_ds.structures)}}

    out = predict_heights(_load([j[0] for j in final], device), items["test"], device)
    preds = [choose(f, features(it, r[1]) if it else None, r[0], weights) for f, it, r in zip(fits["test"], items["test"], out)]
    if test_ds.labelled:
        result["test"] = {"without_height_model": evaluate([without_height_model(f, it) for f, it in zip(fits["test"], items["test"])], test_ds.structures),
                          "final_method": evaluate(preds, test_ds.structures)}
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return preds, result


def _errors(args) -> np.ndarray:
    candidates, true = args
    return np.array([rmsd(c, true) for c in candidates])
