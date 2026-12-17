"""Fit templates to an image: find the size and orientation, then correct lattice and x, y with the detected atoms.

For every image, the most promising templates are drawn with the formula's elements and compared with the image over a
range of lattice sizes and orientations. The best ones are fitted more finely and kept as candidates. Their height z is
still the one of the template, because it cannot be seen from above; see ``heights.py``.
"""
from __future__ import annotations

import hashlib
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .peaks import find_peaks
from .simulate import SAMPLING, Z_EXP, place
from .structure import Structure, Z_OF, lattice_matrix

SCALES = np.arange(-8, 9) / 100  # lattice sizes to try: -8% to +8%
CHEM_WEIGHT, ROTATION_PENALTY = 0.005, 0.005  # for choosing which templates are fitted more finely
MERGE = 0.10  # Angstrom: atoms closer than this, seen from above, are one column


def untruncate(s: Structure) -> Structure:
    """Gamma is stored rounded down in the dataset: 119 with a = b is really 120."""
    lat = s.lattice.copy()
    if abs(lat[5] - 119) < 0.5 and abs(lat[0] - lat[1]) < 0.02:
        lat[5] = 120.0
    return s.with_lattice(lat)


def _rotations(s: Structure) -> tuple:
    """Rotations (degrees) to try for this kind of lattice."""
    g = s.lattice[5]
    if abs(g - 90) < 0.5:
        return tuple(range(0, 360, 45))  # some square cells are drawn rotated by 45 degrees
    return (30, 90, 150, 210, 270, 330) if abs(g - 120) < 0.5 else tuple(range(0, 360, 30))


def merge_columns(s: Structure, cell: np.ndarray, sampling: float) -> tuple:
    """Atoms above each other form one column: (fractional xy, brightness, atom indices) of each column."""
    frac, weight = s.frac[:, :2] % 1.0, np.array([Z_OF[e] ** Z_EXP for e in s.species])
    cols, w, members = [], [], []
    for i in np.argsort(-weight, kind="stable"):  # heaviest first; lighter atoms join an existing column
        for k, c in enumerate(cols):
            d = frac[i] - c
            d -= np.round(d)
            if np.hypot(*(d @ cell)) * sampling < MERGE:
                cols[k] = c + d * weight[i] / (w[k] + weight[i])
                w[k] += weight[i]
                members[k].append(i)
                break
        else:
            cols.append(frac[i]); w.append(weight[i]); members.append([i])
    return np.array(cols), np.array(w), members


def cell_in_pixels(lattice, rotation: float, sampling: float) -> np.ndarray:
    """Rows: lattice vectors a and b in pixels."""
    th = np.radians(rotation)
    return lattice_matrix(lattice)[:2, :2] @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) / sampling


def usual_orientation(s: Structure, rotation: float) -> bool:
    """Most hexagonal cells are drawn at 30 (150, 270) degrees, right-angled cells at 0 (or 180) degrees."""
    r, g = rotation % 360, s.lattice[5]
    if abs(g - 90) < 0.5:
        return r in ((0, 90, 180, 270) if abs(s.lattice[0] - s.lattice[1]) < 0.02 else (0, 180))
    return r in (30, 150, 270) if abs(g - 120) < 0.5 else True


def _scaled(s: Structure, fa: float, fb: float, dg: float = 0.0) -> Structure:
    return s.with_lattice(s.lattice * [fa, fb, 1, 1, 1, 1] + [0, 0, 0, 0, 0, dg])


def _tied(s: Structure) -> bool:
    return abs(s.lattice[0] - s.lattice[1]) < 0.02


def coarse_fits(small: np.ndarray, s: Structure) -> list:
    """Best lattice scale for the usual and for the other orientations, on the image reduced 2x."""
    best: dict = {}
    for rot in _rotations(s):
        kind = usual_orientation(s, rot)
        for f in SCALES:
            t = place(small, _scaled(s, 1 + f, 1 + f), rot, 2 * SAMPLING)
            if kind not in best or t["ncc"] > best[kind]["ncc"]:
                best[kind] = {**t, "scale": (1 + f, 1 + f), "usual": kind}
    return list(best.values())


def refine_lattice(image: np.ndarray, s: Structure, fit: dict, sampling: float) -> tuple:
    """Fine adjustment of a, b (and gamma for slanted cells) to the highest correlation."""
    slanted = abs(s.lattice[5] - 90) > 0.5 and abs(s.lattice[5] - 120) > 0.5
    build = lambda v: _scaled(s, v[0], v[0] if _tied(s) else v[1], v[-1] * 100 if slanted else 0.0)
    x0 = [fit["scale"][0]] + ([] if _tied(s) else [fit["scale"][1]]) + ([0.005] if slanted else [])
    simplex = np.array([x0] + [[v + (0.012 if i == j else 0) for j, v in enumerate(x0)] for i in range(len(x0))])
    res = minimize(lambda v: -place(image, build(v), fit["rotation"], sampling)["ncc"], x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxfev": 45, "xatol": 3e-4, "fatol": 1e-5})
    out = build(res.x)
    return out, place(image, out, fit["rotation"], sampling)


def fit_to_peaks(s: Structure, reg: dict, peaks: np.ndarray, shape=(256, 256), radius: float = 0.3) -> Structure:
    """Least squares: peak = i * a + j * b + column position. Unseen columns keep their fractional position."""
    cell = cell_in_pixels(s.lattice, reg["rotation"], SAMPLING)
    cols, _, members = merge_columns(s, cell, SAMPLING)
    if len(peaks) < 4:
        return s
    A, pos = cell.copy(), cols @ cell - reg["shift"]
    tree = cKDTree(peaks)
    seen = np.zeros(len(cols), bool)
    H, W = shape
    for _ in range(3):
        n = int(np.ceil(2.5 * max(shape) / min(np.linalg.norm(A, axis=1)))) + 2
        ij = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij"), -1).reshape(-1, 2)
        p = pos[None] + (ij @ A)[:, None]
        ok = (p[..., 0] > 4) & (p[..., 0] < W - 5) & (p[..., 1] > 4) & (p[..., 1] < H - 5)
        t, c = np.nonzero(ok)
        d, k = tree.query(p[t, c])
        hit = d * SAMPLING < radius
        t, c, k = t[hit], c[hit], k[hit]
        if len(t) < 4:
            return s
        X = np.zeros((len(t) + 2 + len(cols), 2 + len(cols)))  # last rows: weak pull towards the starting values
        X[np.arange(len(t)), 0], X[np.arange(len(t)), 1], X[np.arange(len(t)), 2 + c] = ij[t, 0], ij[t, 1], 1
        X[len(t):] = 0.3 * np.eye(2 + len(cols))
        Y = np.concatenate([peaks[k], 0.3 * A, 0.3 * pos])
        sol = np.linalg.lstsq(X, Y, rcond=None)[0]
        A, pos = sol[:2], sol[2:]
        seen = np.bincount(c, minlength=len(cols)) > 0
    a, b = np.linalg.norm(A, axis=1) * SAMPLING
    if max(abs(a / s.lattice[0] - 1), abs(b / s.lattice[1] - 1)) > 0.03:
        return s  # the peaks do not support this cell
    lat = s.lattice.copy()
    lat[:2] = (a + b) / 2 if _tied(s) else (a, b)
    if abs(lat[5] - 90) > 0.5 and abs(lat[5] - 120) > 0.5:
        lat[5] = np.degrees(np.arccos(np.clip(A[0] @ A[1] / (a * b) * SAMPLING ** 2, -1, 1)))
    new = pos @ np.linalg.inv(A)
    old = (cols @ cell - reg["shift"]) @ np.linalg.inv(cell)
    move = new - old
    move -= np.round(move)
    move[~seen] = np.average(move[seen], axis=0) if seen.any() else 0.0
    frac = s.frac.copy()
    for m, ids in zip(move, members):
        frac[ids, :2] += m
    return Structure(lat, s.species, frac, s.miller)


def fit_image(job: tuple, n_refine: int) -> list:
    """``job``: image and list of candidates (see ``TemplateLibrary.candidates``). Returns the fitted candidates."""
    image, cands = job
    img = image.astype(float)
    small = img.reshape(128, 2, 128, 2).mean((1, 3))
    fits = []
    for s, chem, sim, before in cands:
        stored, s = float(s.lattice[5]), untruncate(s)
        fits += [(f["ncc"] - CHEM_WEIGHT * chem - (0 if f["usual"] else ROTATION_PENALTY), s, chem, sim, before, f, stored) for f in coarse_fits(small, s)]
    fits.sort(key=lambda t: -t[0])
    peaks, out = find_peaks(image), []
    for _, s, chem, sim, before, f, stored in fits[:n_refine]:
        t, _ = refine_lattice(small, s, f, 2 * SAMPLING)
        reg = place(img, t, f["rotation"], SAMPLING)
        out.append({"structure": fit_to_peaks(t, reg, peaks), "ncc": reg["ncc"], "chem": chem, "sim": sim,
                    "usual": f["usual"], "gamma_stored": stored, "template_lattice": s.lattice, "template_species": before})
    return out


def fit_all(images, cands: list, n_refine: int, workers: int | None = None, log=print) -> list:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"  # one thread per process; read by the new processes when they start
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for res in pool.map(partial(fit_image, n_refine=n_refine), zip(images, cands), chunksize=2):
            out.append(res)
            if len(out) % 100 == 0:
                done = time.time() - t0
                log(f"  {len(out)}/{len(images)} images, {done / 60:.1f} min, about {done / len(out) * (len(images) - len(out)) / 60:.0f} min left", flush=True)
    return out


def run(library, train_ds, test_ds, out_dir: str, checkpoint: str, n_candidates: int, n_refine: int, workers: int | None = None, log=print) -> None:
    """Fit all images and save the candidates. Training images are fitted without their own structure as a template."""
    with open(checkpoint, "rb") as fh:
        settings = (hashlib.sha256(fh.read()).hexdigest(), n_candidates, n_refine)
    for name, ds in (("test", test_ds), ("train", train_ds)):
        path = os.path.join(out_dir, f"fits_{name}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                if pickle.load(fh)["settings"] == settings:
                    log(f"already done: {path}")
                    continue
        emb, own = (library.embeddings, range(len(ds))) if name == "train" else (library.embed(ds.images), [None] * len(ds))
        cands = [library.candidates(e, f, n_candidates, exclude=i) for e, f, i in zip(emb, ds.formulas, own)]
        log(f"fitting {len(ds)} {name} images", flush=True)
        fits = fit_all(ds.images, cands, n_refine, workers, log)
        with open(path, "wb") as fh:
            pickle.dump({"settings": settings, "fits": fits}, fh)
        log("wrote", path)
