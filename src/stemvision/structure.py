"""Crystal structure container plus parser/formatter for the dataset's text format.

The dataset ``answer`` field is a flat text block:

    3.25 3.25 18.23
    90 90 120
    Mo 0.000 0.000 0.505
    S 0.667 0.333 0.589
    Se 0.667 0.333 0.411
    The miller index is (0 0 1).

``parse_answer`` also accepts commas, parentheses and extra words. ``format_answer`` writes the form shown above.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu"
).split()
Z_OF = {el: i + 1 for i, el in enumerate(ELEMENTS)}

_FLOAT = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|[-+]?\.\d+"
_ATOM_RE = re.compile(
    rf"(?<![A-Za-z])([A-Z][a-z]?)(?![a-z])[\s:(,]+({_FLOAT})[\s,]+({_FLOAT})[\s,]+({_FLOAT})\)?"
)
_FLOAT_RE = re.compile(_FLOAT)
_MILLER_RE = re.compile(r"\(\s*(-?\d+)[\s,]+(-?\d+)[\s,]+(-?\d+)\s*\)")


@dataclass
class Structure:
    """lattice = (a, b, c, alpha, beta, gamma) in Angstrom / degrees."""

    lattice: np.ndarray
    species: list
    frac: np.ndarray
    miller: tuple | None = None

    def __post_init__(self):
        self.lattice = np.asarray(self.lattice, dtype=float).reshape(6)
        self.frac = np.asarray(self.frac, dtype=float).reshape(-1, 3)
        self.species = list(self.species)
        if len(self.species) != len(self.frac):
            raise ValueError("species and frac length mismatch")

    @property
    def n_atoms(self) -> int:
        return len(self.species)

    def with_lattice(self, lattice) -> "Structure":
        return Structure(np.array(lattice, float), list(self.species), self.frac.copy(), self.miller)

    def heights(self) -> np.ndarray:
        """z in Angstrom from the mean height; a layer that crosses the cell border is joined first."""
        z = np.sort(self.frac[:, 2] % 1)
        bottom = z[(np.diff(np.r_[z, z[0] + 1]).argmax() + 1) % len(z)]  # first atom above the vacuum
        h = ((self.frac[:, 2] - bottom + 1e-9) % 1) * self.lattice[2]
        return h - h.mean()


_FORMULA_RE = re.compile(r"chemical formula is\s+([A-Za-z0-9]+)")
_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(question: str) -> dict:
    """'The chemical formula is Ca2CuS2Br2. ...' -> {'Ca': 2, 'Cu': 1, 'S': 2, 'Br': 2} ({} if absent)."""
    m = _FORMULA_RE.search(question or "")
    if not m:
        return {}
    out: dict = {}
    for el, n in _TOKEN_RE.findall(m.group(1)):
        if el in Z_OF:
            out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def lattice_matrix(lat) -> np.ndarray:
    """Rows: lattice vectors a (along x), b (in the xy plane) and c in Angstrom."""
    a, b, c, al, be, ga = [float(x) for x in lat]
    al, be, ga = np.radians([al, be, ga])
    # guard against degenerate predicted angles
    sg = max(np.sin(ga), 1e-3)
    ax = np.array([a, 0.0, 0.0])
    bx = np.array([b * np.cos(ga), b * sg, 0.0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / sg
    cz2 = c * c - cx * cx - cy * cy
    cz = np.sqrt(max(cz2, 1e-6))
    return np.array([ax, bx, [cx, cy, cz]])


def parse_answer(text: str) -> Structure:
    """Parse the dataset answer text into a Structure. Raises ValueError on failure."""
    atoms = [m for m in _ATOM_RE.finditer(text) if m.group(1) in Z_OF]
    if not atoms:
        raise ValueError(f"no atoms found in: {text[:80]!r}")
    pre = text[: atoms[0].start()]
    nums = [float(x) for x in _FLOAT_RE.findall(pre)]
    if len(nums) < 6:
        raise ValueError(f"lattice needs 6 numbers, found {len(nums)} in: {pre[:80]!r}")
    lattice = nums[-6:]
    species = [m.group(1) for m in atoms]
    frac = [[float(m.group(i)) for i in (2, 3, 4)] for m in atoms]
    post = text[atoms[-1].end():]
    mm = _MILLER_RE.search(post)
    miller = tuple(int(x) for x in mm.groups()) if mm else None
    return Structure(lattice, species, frac, miller)


def format_answer(s: Structure, nd: int = 3, miller: bool = True) -> str:
    """Canonical text form (same layout as the dataset answers)."""
    lat = s.lattice
    lines = [
        " ".join(f"{x:.{nd}f}" for x in lat[:3]),
        " ".join(f"{x:.{nd}f}".rstrip("0").rstrip(".") if abs(x - round(x)) < 1e-9 else f"{x:.{nd}f}" for x in lat[3:]),
    ]
    for el, f in zip(s.species, s.frac):
        lines.append(f"{el} " + " ".join(f"{x:.{nd}f}" for x in f))
    if miller:
        m = s.miller if s.miller is not None else (0, 0, 1)
        lines.append(f"The miller index is ({m[0]} {m[1]} {m[2]}).")
    return "\n".join(lines)
