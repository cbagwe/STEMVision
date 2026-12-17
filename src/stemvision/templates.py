"""Find known structures (templates) that could explain an image, and put the right elements on their sites."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .elements import element_distance
from .structure import Structure
from .train import load_model, run_model

CHEM_WEIGHT = 0.03  # ranking of the templates = image similarity - CHEM_WEIGHT * chemical distance


def formula_compatible(template: Structure, formula: dict) -> bool:
    """True if the template has the element counts of the formula, e.g. PtS2 for IrS2."""
    n_f = sum(formula.values())
    if not formula or template.n_atoms % n_f:
        return False
    k = template.n_atoms // n_f
    return sorted(Counter(template.species).values()) == sorted(k * c for c in formula.values())


def match_elements(template: Structure, formula: dict) -> tuple:
    """Map template elements to formula elements with equal counts so that the chemical distance is smallest.

    Returns ({template element: formula element}, mean distance per atom)."""
    k = template.n_atoms // sum(formula.values())
    by_t, by_f = defaultdict(list), defaultdict(list)
    for e, c in Counter(template.species).items():
        by_t[c].append(e)
    for e, c in formula.items():
        by_f[c * k].append(e)
    mapping, total = {}, 0.0
    for c, ts in by_t.items():
        cost = np.array([[element_distance(x, y) for y in by_f[c]] for x in ts])
        rows, cols = linear_sum_assignment(cost)
        mapping.update((ts[r], by_f[c][q]) for r, q in zip(rows, cols))
        total += c * cost[rows, cols].sum()
    return mapping, total / template.n_atoms


def assign_species(template: Structure, formula: dict) -> list:
    """Put the formula's elements on the template's sites."""
    mapping, _ = match_elements(template, formula)
    return [mapping[e] for e in template.species]


class TemplateLibrary:
    """The training structures together with the network's embedding of their images."""

    def __init__(self, checkpoint: str, images: np.ndarray, structures: list, device: str | None = None):
        self.model, ck, self.device = load_model(checkpoint, device)
        self.epoch, self.types = ck["epoch"], ck["types"]
        self.structures = structures
        self.embeddings = self.embed(images)

    def embed(self, images: np.ndarray) -> np.ndarray:
        """One vector of length 1 per image; the product of two vectors is the similarity of the images."""
        e = run_model(self.model, images, self.device)[0]
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)

    def candidates(self, embedding: np.ndarray, formula: dict, n: int, exclude: int | None = None) -> list:
        """The ``n`` most promising templates with the formula's elements:
        (structure, chemical distance, image similarity, elements of the template before).

        ``exclude``: index of a training structure that must not be used (for a fair test on its own image)."""
        sims, out = self.embeddings @ embedding, []
        for j, t in enumerate(self.structures):
            if j != exclude and formula_compatible(t, formula):
                chem = match_elements(t, formula)[1]
                out.append((sims[j] - CHEM_WEIGHT * chem, chem, float(sims[j]), t))
        out.sort(key=lambda t: -t[0])
        return [(Structure(t.lattice, assign_species(t, formula), t.frac, t.miller), chem, sim, t.species) for _, chem, sim, t in out[:n]]
