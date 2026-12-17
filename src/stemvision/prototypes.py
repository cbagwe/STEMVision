"""Structure types (prototypes) found by clustering the training structures by geometry.

Two structures have the same type when they have the same element counts (ignoring which elements), the same kind of
2D lattice, and atoms that overlap within ``tol`` Angstrom once drawn on the same lattice. Seeing the layer from above
or below makes no difference, because an image cannot show it. Rare types are merged into "other".
The types are a training target for the models and the classes of the confusion matrix.
"""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .structure import Structure, lattice_matrix

_HEIGHT = 30.0         # common cell height (A), so that different vacuum sizes do not matter
_MAX_RELABELLINGS = 24  # limit for elements with equal counts


def lattice_kind(s: Structure) -> str:
    a, b, g = s.lattice[0], s.lattice[1], s.lattice[5]
    if abs(g - 90) < 2:
        return "square" if abs(a - b) < 0.1 else "rect"
    if abs(g - 120) < 2:  # stored as 119 or 120
        return "hex"
    return "hex60" if abs(g - 60) < 2 else "oblique"


def family(s: Structure) -> tuple:
    return tuple(sorted(Counter(s.species).values(), reverse=True)), lattice_kind(s)


def _variants(s: Structure, all_variants: bool = True) -> list:
    """``s`` with elements replaced by A, B, C... (all orders of equally frequent elements) and both sides up."""
    z = s.frac[:, 2] - np.angle(np.exp(2j * np.pi * s.frac[:, 2]).mean()) / (2 * np.pi)
    z = (z - np.round(z)) * s.lattice[2] / _HEIGHT
    lat = [s.lattice[0], s.lattice[1], _HEIGHT, 90, 90, s.lattice[5]]
    groups: dict = {}
    for e, n in sorted(Counter(s.species).items(), key=lambda t: (-t[1], t[0])):
        groups.setdefault(n, []).append(e)
    orders = itertools.product(*(itertools.permutations(g) for g in groups.values()))
    out = []
    for order in itertools.islice(orders, _MAX_RELABELLINGS if all_variants else 1):
        name = {e: chr(65 + i) for i, e in enumerate(itertools.chain(*order))}
        for sign in (1, -1) if all_variants else (1,):
            out.append(Structure(lat, [name[e] for e in s.species], np.c_[s.frac[:, :2], sign * z]))
    return out


def _quick_rmsd(pred: Structure, true: Structure) -> float:
    """RMSD in Angstrom with both structures on the lattice of ``true``; NaN if the elements differ."""
    if sorted(pred.species) != sorted(true.species):
        return float("nan")
    m_true = lattice_matrix(true.lattice)
    r_t = true.frac @ m_true
    r_p = pred.frac @ m_true
    inv_t = np.linalg.inv(m_true)
    sp_t = np.array(true.species)
    sp_p = np.array(pred.species)
    groups = [(np.where(sp_p == s)[0], np.where(sp_t == s)[0]) for s in sorted(set(true.species))]
    # translation candidates: align first atom of the rarest species to each true atom of that species
    ip, it = min(groups, key=lambda g: len(g[0]))
    cands = [r_p[ip[0]] - r_t[j] for j in it]

    def wrapped(d):
        f = d @ inv_t
        f -= np.round(f)
        return f @ m_true

    best = np.inf
    for T in cands:
        for _ in range(2):  # assign, then refine translation once
            sq = 0.0
            diffs = []
            for gp, gt in groups:
                D = wrapped(r_p[gp][:, None, :] - r_t[gt][None, :, :] - T)
                cost = (D ** 2).sum(-1)
                rows, cols = linear_sum_assignment(cost)
                sq += cost[rows, cols].sum()
                diffs.append(D[rows, cols])
            best = min(best, sq)
            T = T + np.concatenate(diffs).mean(0)
        # final evaluation at refined T
        sq = 0.0
        for gp, gt in groups:
            D = wrapped(r_p[gp][:, None, :] - r_t[gt][None, :, :] - T)
            cost = (D ** 2).sum(-1)
            rows, cols = linear_sum_assignment(cost)
            sq += cost[rows, cols].sum()
        best = min(best, sq)
    return float(np.sqrt(best / pred.n_atoms))


class Prototypes:
    """``fit`` on the training structures, then ``label`` gives the class index of any structure."""

    def __init__(self, tol: float = 0.5, min_count: int = 15, max_classes: int = 30):
        self.tol, self.min_count, self.max_classes = tol, min_count, max_classes
        self.reps: dict = {}       # family -> list of representative structures
        self.class_of: dict = {}   # (family, number within family) -> class index
        self.names = ["other"]     # "other" is always the last class

    def _match(self, s: Structure) -> int | None:
        reps = self.reps.get(family(s), [])
        if reps:
            variants = _variants(s)
            for i, r in enumerate(reps):
                if any(_quick_rmsd(v, r) < self.tol for v in variants):
                    return i
        return None

    def fit(self, structures: list) -> np.ndarray:
        """Find the types; return the class index of every structure."""
        keys = []
        for s in structures:
            fam, i = family(s), self._match(s)
            if i is None:
                self.reps.setdefault(fam, []).append(_variants(s, all_variants=False)[0])
                i = len(self.reps[fam]) - 1
            keys.append((fam, i))
        common = [k for k, n in Counter(keys).most_common(self.max_classes) if n >= self.min_count]
        self.class_of = {k: c for c, k in enumerate(common)}
        self.names, seen = [], Counter()
        for fam, _ in common:
            seen[fam] += 1
            formula = "".join(f"{chr(65 + i)}{n if n > 1 else ''}" for i, n in enumerate(fam[0]))
            self.names.append(f"{formula} {fam[1]} #{seen[fam]}")
        self.names.append("other")
        return np.array([self.class_of.get(k, len(common)) for k in keys])

    def label(self, structures: list) -> np.ndarray:
        other = len(self.names) - 1
        return np.array([self.class_of.get((family(s), self._match(s)), other) for s in structures])
