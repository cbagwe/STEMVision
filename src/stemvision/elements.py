"""Chemical similarity of elements, used to choose templates and to put elements on template sites."""
from __future__ import annotations

import numpy as np

# element : Pauling electronegativity : atomic radius (A) : group : period   (1.5 where no value is tabulated; source: pymatgen)
_TABLE = """
H:2.2:0.25:1:1 He:1.5:1.5:18:1 Li:0.98:1.45:1:2 Be:1.57:1.05:2:2 B:2.04:0.85:13:2 C:2.55:0.7:14:2 N:3.04:0.65:15:2
O:3.44:0.6:16:2 F:3.98:0.5:17:2 Ne:1.5:1.5:18:2 Na:0.93:1.8:1:3 Mg:1.31:1.5:2:3 Al:1.61:1.25:13:3 Si:1.9:1.1:14:3
P:2.19:1:15:3 S:2.58:1:16:3 Cl:3.16:1:17:3 Ar:1.5:0.71:18:3 K:0.82:2.2:1:4 Ca:1:1.8:2:4 Sc:1.36:1.6:3:4
Ti:1.54:1.4:4:4 V:1.63:1.35:5:4 Cr:1.66:1.4:6:4 Mn:1.55:1.4:7:4 Fe:1.83:1.4:8:4 Co:1.88:1.35:9:4 Ni:1.91:1.35:10:4
Cu:1.9:1.35:11:4 Zn:1.65:1.35:12:4 Ga:1.81:1.3:13:4 Ge:2.01:1.25:14:4 As:2.18:1.15:15:4 Se:2.55:1.15:16:4 Br:2.96:1.15:17:4
Kr:3:1.5:18:4 Rb:0.82:2.35:1:5 Sr:0.95:2:2:5 Y:1.22:1.8:3:5 Zr:1.33:1.55:4:5 Nb:1.6:1.45:5:5 Mo:2.16:1.45:6:5
Tc:1.9:1.35:7:5 Ru:2.2:1.3:8:5 Rh:2.28:1.35:9:5 Pd:2.2:1.4:10:5 Ag:1.93:1.6:11:5 Cd:1.69:1.55:12:5 In:1.78:1.55:13:5
Sn:1.96:1.45:14:5 Sb:2.05:1.45:15:5 Te:2.1:1.4:16:5 I:2.66:1.4:17:5 Xe:2.6:1.5:18:5 Cs:0.79:2.6:1:6 Ba:0.89:2.15:2:6
La:1.1:1.95:3:6 Ce:1.12:1.85:3:6 Pr:1.13:1.85:3:6 Nd:1.14:1.85:3:6 Pm:1.13:1.85:3:6 Sm:1.17:1.85:3:6 Eu:1.2:1.85:3:6
Gd:1.2:1.8:3:6 Tb:1.1:1.75:3:6 Dy:1.22:1.75:3:6 Ho:1.23:1.75:3:6 Er:1.24:1.75:3:6 Tm:1.25:1.75:3:6 Yb:1.1:1.75:3:6
Lu:1.27:1.75:3:6 Hf:1.3:1.55:4:6 Ta:1.5:1.45:5:6 W:2.36:1.35:6:6 Re:1.9:1.35:7:6 Os:2.2:1.3:8:6 Ir:2.2:1.35:9:6
Pt:2.28:1.35:10:6 Au:2.54:1.35:11:6 Hg:2:1.5:12:6 Tl:1.62:1.9:13:6 Pb:2.33:1.8:14:6 Bi:2.02:1.6:15:6 Po:2:1.9:16:6
At:2.2:1.5:17:6 Rn:2.2:1.5:18:6 Fr:0.7:1.5:1:7 Ra:0.9:2.15:2:7 Ac:1.1:1.95:3:7 Th:1.3:1.8:3:7 Pa:1.5:1.8:3:7
U:1.38:1.75:3:7 Np:1.36:1.75:3:7 Pu:1.28:1.75:3:7
"""
_SCALE = np.array([0.5, 0.25, 4.0, 2.0])  # differences that count as "one unit" for each property
PROPS = {r.split(":")[0]: np.array(r.split(":")[1:], float) / _SCALE for r in _TABLE.split()}
_CACHE: dict = {}


def element_distance(a: str, b: str) -> float:
    """0 for the same element, small for chemically similar ones (S-Se), large for a metal and a halogen."""
    if a == b:
        return 0.0
    key = (a, b) if a < b else (b, a)
    if key not in _CACHE:
        _CACHE[key] = float(np.linalg.norm(PROPS[a] - PROPS[b]))
    return _CACHE[key]
