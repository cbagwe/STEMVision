"""Optional check of the predictions with abTEM, a physical (multislice) STEM simulation.

The predicted and the true structure are placed on the image (rotation and shift only), simulated with abTEM and compared
with the image. Match = normalised correlation, 1 = identical. The true structure does not reach 1 either, because the
dataset images were not made with abTEM: compare the prediction with the true structure. A third simulation stretches the
true structure by 20% along z and shows how little the image depends on the heights.

The dataset gives no microscope settings. The values below are usual for 2D materials.
"""
from __future__ import annotations

import csv
import multiprocessing
import os

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .fit import _rotations
from .metrics import rmsd
from .simulate import SAMPLING, place
from .structure import Structure, lattice_matrix

ENERGY, CONVERGENCE, DETECTOR = 80e3, 30, (80, 200)  # eV, mrad, mrad (HAADF)
PHONONS, VIBRATION = 8, 0.08                         # number of frozen phonons, size of the vibration in Angstrom
MARGIN, STEP = 5.0, 0.2                              # Angstrom: atoms around the field of view, distance of the scan points
BLURS = np.arange(0.10, 0.61, 0.05)                  # Angstrom: source sizes to try


def find_pose(image: np.ndarray, s: Structure) -> dict:
    """Rotation and shift with the best match of our simple simulation."""
    best = None
    for mirrored in (False, True):  # some cells are drawn with x and y swapped
        img = (image.T if mirrored else image).astype(float)
        for r in _rotations(s):
            p = {**place(img, s, r, SAMPLING), "mirrored": mirrored}
            if best is None or p["ncc"] > best["ncc"] + 1e-4:
                best = p
    return best


def atoms_in_view(s: Structure, pose: dict, size: int, stretch: float = 1.0):
    """ASE atoms of the field of view plus a margin; x = image column, y = image row."""
    from ase import Atoms

    th = np.radians(pose["rotation"])
    m = lattice_matrix(s.lattice)[:2, :2] @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    k = int(np.ceil(60 / min(s.lattice[:2]))) + 1
    cells = np.stack(np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1)), -1).reshape(-1, 1, 2)
    xy = ((s.frac[:, :2] + cells) @ m).reshape(-1, 2) - np.array(pose["shift"]) * SAMPLING
    if pose["mirrored"]:
        xy = xy[:, ::-1]
    xy = xy + MARGIN
    z = s.heights() * stretch
    z = z - z.min() + 2
    side = size * SAMPLING + 2 * MARGIN
    keep = ((xy >= 0) & (xy < side)).all(1)
    pos = np.c_[xy, np.tile(z, len(cells))][keep]
    return Atoms(np.tile(s.species, len(cells))[keep], positions=pos, cell=[side, side, z.max() + 2])


def multislice(atoms, size: int) -> np.ndarray:
    """abTEM image with the pixels of the dataset."""
    import abtem

    potential = abtem.Potential(abtem.FrozenPhonons(atoms, PHONONS, VIBRATION, seed=1), sampling=0.05, slice_thickness=1.0)
    n = int(size * SAMPLING / STEP) + 3
    scan = abtem.GridScan((MARGIN - STEP,) * 2, (MARGIN + (n - 1) * STEP,) * 2, gpts=n, endpoint=False)
    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=CONVERGENCE)
    a = probe.scan(potential, scan=scan, detectors=abtem.AnnularDetector(*DETECTOR)).compute(progress_bar=False).array
    a = np.asarray(a.get() if hasattr(a, "get") else a, float)
    a = a.mean(0) if a.ndim == 3 else a
    g = 1 + np.arange(size) * SAMPLING / STEP
    return map_coordinates(a.T, np.meshgrid(g, g, indexing="ij"), order=3, mode="nearest")


def _start(queue) -> None:
    gpu = queue.get()
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import abtem

    abtem.config.set({"device": "cpu" if gpu is None else "gpu"})


def _simulate(job) -> tuple:
    k, image, pred, true = job
    pose, size = find_pose(image, true), len(image)
    return k, [multislice(atoms_in_view(pred, find_pose(image, pred), size), size),
               multislice(atoms_in_view(true, pose, size), size), multislice(atoms_in_view(true, pose, size, 1.2), size)]


def _match(a, b) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def select(xy: np.ndarray, xyz: np.ndarray) -> list:
    """Ten test images as (index, group): good, typical and wrong predictions."""
    rng, ok = np.random.default_rng(0), np.isfinite(xy)
    middle = np.abs(xyz - np.nanmedian(xyz))
    groups = (("very good", ok & (xyz < np.nanpercentile(xyz, 10)), 2), ("typical", ok & (middle <= np.nanpercentile(middle, 15)), 3),
              ("wrong in z only", ok & (xy < 0.05) & (xyz > 0.15), 2), ("wrong in x, y", ok & (xy > 0.15), 2), ("wrong elements", ~ok, 1))
    return [(int(k), name) for name, m, n in groups for k in rng.choice(np.flatnonzero(m), min(n, m.sum()), replace=False)]


def run(test, preds: list, out_dir: str, gpus: int, everything: bool = False) -> str:
    """Simulate the selected (or all) test images; writes matches.csv, summary.md and images.png and returns the summary."""
    xy, xyz = (np.array([rmsd(p, t, use_z) for p, t in zip(preds, test.structures)]) for use_z in (False, True))
    picks = [(k, "") for k in range(len(test))] if everything else select(xy, xyz)
    keys = [k for k, _ in picks]
    ctx = multiprocessing.get_context("spawn")
    queue, sims = ctx.Queue(), {}
    for g in range(gpus) if gpus else [None]:
        queue.put(g)
    with ctx.Pool(max(gpus, 1), _start, (queue,)) as pool:
        for k, s in pool.imap_unordered(_simulate, [(k, test.images[k], preds[k], test.structures[k]) for k in keys]):
            sims[k] = s
            print(f"  {len(sims)}/{len(keys)} {test.ids[k]}", flush=True)

    # one blur for all images: the one that fits the true structures best
    blur = max(BLURS, key=lambda b: np.mean([_match(gaussian_filter(sims[k][1], b / SAMPLING), test.images[k]) for k in keys]))
    sims = {k: [gaussian_filter(s, blur / SAMPLING) for s in v] for k, v in sims.items()}
    m = np.array([[_match(sims[k][0], test.images[k]), _match(sims[k][1], test.images[k]), _match(sims[k][2], test.images[k])] for k in keys])

    os.makedirs(out_dir, exist_ok=True)
    head = ["id", "group", "match_prediction", "match_true", "match_true_stretched_20_percent_in_z", "rmsd_xy", "rmsd_xyz"]
    rows = [[test.ids[k], g, *(f"{v:.4f}" for v in (*r, xy[k], xyz[k]))] for (k, g), r in zip(picks, m)]
    with open(os.path.join(out_dir, "matches.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([head, *rows])
    text = ["# Check with abTEM", "", f"{len(keys)} test images, blur {blur:.2f} Å. Match: 1 = identical to the input image.", "",
            f"- Median match: prediction {np.median(m[:, 0]):.3f}, true structure {np.median(m[:, 1]):.3f}",
            f"- Predictions that match as well as the true structure (within 0.01): {(m[:, 0] > m[:, 1] - 0.01).sum()} of {len(keys)}",
            f"- Largest change of the match when the true structure is stretched by 20% in z: {np.abs(m[:, 2] - m[:, 1]).max():.4f}"]
    if not everything:
        text += ["", "| Structure | Prediction is | Match, prediction | Match, true structure | RMSD x, y (Å) | RMSD x, y, z (Å) |", "|---|---|---|---|---|---|"]
        text += [f"| {test.ids[k].split('-')[0]} | {g} | {r[0]:.3f} | {r[1]:.3f} | {xy[k]:.3f} | {xyz[k]:.3f} |" for (k, g), r in zip(picks, m)]
    text = "\n".join(text) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf8") as fh:
        fh.write(text)
    shown = np.argsort(m[:, 0] - m[:, 1])[:10] if everything else range(len(keys))  # all images: the largest differences
    _plot([(test.ids[keys[i]].split("-")[0], test.images[keys[i]], sims[keys[i]], m[i]) for i in shown], os.path.join(out_dir, "images.png"))
    return text


def _plot(rows: list, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(len(rows), 3, figsize=(7.2, 2.5 * len(rows)), squeeze=False)
    for (name, image, sims, m), row in zip(rows, ax):
        for a, im, title in zip(row, (image, *sims[:2]), ("input image", f"abTEM, prediction: {m[0]:.3f}", f"abTEM, true structure: {m[1]:.3f}")):
            a.imshow(im, cmap="gray")
            a.set_title(title, fontsize=9)
            a.set_xticks([]); a.set_yticks([])
        row[0].set_ylabel(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
