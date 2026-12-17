"""Errors of the lattice, and the RMSD between predicted and true atom positions at the best overlay.

Challenge targets: mean error of a < 0.3 A and RMSD < 0.1 A.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .structure import Structure, lattice_matrix

LATTICE_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")


def overlay(pred: Structure, true: Structure, use_z: bool = True) -> np.ndarray | None:
    """Error (dx, dy, dz) in Angstrom of every predicted atom at the best overlay; None if the elements differ.

    The structures may be shifted, but not turned. Every atom is paired with a true atom of the same element.
    ``use_z=False`` ignores the heights completely (dz = 0).
    """
    if sorted(pred.species) != sorted(true.species):
        return None
    m = lattice_matrix(true.lattice)[:2, :2]
    inv = np.linalg.inv(m)
    r_t = np.c_[true.frac[:, :2] @ m, true.heights() * use_z]
    r_p = np.c_[pred.frac[:, :2] @ lattice_matrix(pred.lattice)[:2, :2], pred.heights() * use_z]
    same = np.array(pred.species)[:, None] == np.array(true.species)[None]
    best, out = np.inf, None
    for i, j in zip(*np.nonzero(same)):  # start from every pair of atoms of the same element
        shift = r_p[i] - r_t[j]
        for _ in range(8):
            d = r_p[:, None] - r_t[None] - shift
            f = d[..., :2] @ inv
            d[..., :2] = (f - np.round(f)) @ m  # nearest periodic image
            rows, cols = linear_sum_assignment(np.where(same, (d ** 2).sum(-1), 1e6))
            e = d[rows, cols]
            if (e ** 2).sum() < best - 1e-12:
                best, out = (e ** 2).sum(), e
            if np.abs(e.mean(0)).max() < 1e-9:
                break
            shift = shift + e.mean(0)
    return out - out.mean(0)


def rmsd(pred: Structure, true: Structure, use_z: bool = True) -> float:
    """RMSD(x, y, z), or RMSD(x, y) with ``use_z=False``, in Angstrom; NaN if the elements differ."""
    e = overlay(pred, true, use_z)
    return float("nan") if e is None else float(np.sqrt((e ** 2).sum(1).mean()))


def evaluate(preds: list, trues: list) -> dict:
    """Scores of a list of predicted structures. Structures with wrong elements have no RMSD."""
    lattice = np.abs([p.lattice - t.lattice for p, t in zip(preds, trues)]).mean(0)
    xyz, xy = (np.array([rmsd(p, t, use_z) for p, t in zip(preds, trues)]) for use_z in (True, False))
    ok = np.isfinite(xyz)
    out = {"images": len(preds), "correct_elements": float(ok.mean()), **{f"mae_{k}": float(v) for k, v in zip(LATTICE_KEYS, lattice)}}
    if ok.any():
        for name, r in (("rmsd_xyz", xyz[ok]), ("rmsd_xy", xy[ok])):
            out.update({f"{name}_mean": float(r.mean()), f"{name}_median": float(np.median(r)), f"{name}_below_0.1": float((r < 0.1).mean())})
    return out
