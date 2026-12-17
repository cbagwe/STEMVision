"""Confusion matrix and training curves."""
from __future__ import annotations

import csv
import json
import os

import numpy as np


def save_confusion_matrix(true: np.ndarray, pred: np.ndarray, names: list, path: str, title: str) -> dict:
    """Write ``path`` (png) and the same table as csv. Colour = share of the true class, numbers = images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = np.zeros((len(names), len(names)), int)
    np.add.at(m, (true, pred), 1)
    used = np.where(m.sum(0) + m.sum(1) > 0)[0]  # leave out classes that do not occur
    m, names = m[np.ix_(used, used)], [names[i] for i in used]
    with open(path.rsplit(".", 1)[0] + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true \\ predicted", *names])
        w.writerows([n, *row] for n, row in zip(names, m.tolist()))

    total = m.sum(1)
    share = m / np.maximum(total, 1)[:, None]
    acc = float(np.trace(m) / m.sum())
    balanced = float(np.diag(share)[total > 0].mean())
    size = max(6.0, 0.42 * len(names) + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.92))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(m)):
        ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7, color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), [f"{n}  ({t})" for n, t in zip(names, total)], fontsize=7)
    ax.set_xlabel("predicted structure type")
    ax.set_ylabel("true structure type (number of images)")
    ax.set_title(f"{title}\naccuracy {acc:.1%}, mean per-class accuracy {balanced:.1%}", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04, label="share of the true type")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"accuracy": acc, "mean_per_class_accuracy": balanced, "n": int(m.sum())}


_BLUE, _GREY, _INK, _GRID = "#257de0", "#8a8984", "#52514e", "#e6e5e0"


def _read_log(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "train_log.csv")) as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _style(ax, title):
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(_GRID)
    ax.tick_params(colors=_INK, labelsize=8, length=0)


def _log_axis(ax):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_training(out_dir: str) -> str:
    """Loss, MAE(a) and MAE(gamma) per epoch, with the best epoch marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = _read_log(out_dir)
    with open(os.path.join(out_dir, "best_epoch.json")) as fh:
        best = json.load(fh)["best_epoch"]["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, title in zip(axes, ("loss", "mae_a", "mae_gamma"), ("Loss (log scale)", "MAE of a (\u00c5)", "MAE of gamma (degrees)")):
        _style(ax, title)
        ax.plot(d["epoch"], d[f"train_{key}"], color=_GREY, lw=2, label="training images")
        if np.isfinite(d[f"test_{key}"]).any():
            ax.plot(d["epoch"], d[f"test_{key}"], color=_BLUE, lw=2, label="test images")
        ax.axvline(best, color=_INK, lw=1, ls=":", label=f"best epoch ({best})")
        ax.set_xlabel("epoch", fontsize=9, color=_INK)
        if key == "loss":
            _log_axis(ax)
        else:
            ax.set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Training over {len(d['epoch'])} epochs", x=0.01, ha="left", fontsize=12)
    fig.legend(h, l, loc="upper right", ncols=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(out_dir, "loss_curve.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
