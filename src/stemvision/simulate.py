"""Simulated STEM (HAADF) images, and how well a structure matches a real image.

Every atom becomes a Gaussian spot that is brighter for heavier elements (Z ** 1.7). This is much simpler than a
multislice simulation, but fast enough to compare thousands of candidates with an image.
"""
from __future__ import annotations

import numpy as np

from .structure import Structure, Z_OF, lattice_matrix

SAMPLING = 0.05  # Angstrom per pixel, the same for all images of the dataset
SIGMA = 0.4      # width of an atom in Angstrom
Z_EXP = 1.7      # brightness = atomic number ** Z_EXP


def simulate_haadf(s: Structure, sampling: float, shape=(256, 256), rotation: float = 0.0) -> np.ndarray:
    """Image (float32, 0..1) of the periodic structure seen from above, repeated over the whole frame.

    sampling: Angstrom per pixel; rotation: in-plane rotation of the structure in degrees.
    """
    H, W = shape
    m = lattice_matrix(s.lattice)
    if rotation:
        th = np.radians(rotation)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        m = m.copy()
        m[:, :2] = m[:, :2] @ R.T
    va, vb = m[0, :2], m[1, :2]
    cart = (s.frac @ m)[:, :2]
    w = np.array([Z_OF[e] ** Z_EXP for e in s.species], float)
    # tiles needed to cover the frame
    corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], float) * sampling
    B = np.stack([va, vb], 1)  # columns = lattice vectors
    Binv = np.linalg.inv(B)
    fr = (corners @ Binv.T)
    lo = np.floor(fr.min(0)).astype(int) - 2
    hi = np.ceil(fr.max(0)).astype(int) + 2
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    shifts = ii.ravel()[:, None] * va + jj.ravel()[:, None] * vb  # (T,2)
    pos = (cart[None, :, :] + shifts[:, None, :]).reshape(-1, 2)
    wt = np.tile(w, len(shifts))
    px = pos[:, 0] / sampling
    py = pos[:, 1] / sampling
    keep = (px > -2) & (px < W + 1) & (py > -2) & (py < H + 1)
    px, py, wt = px[keep], py[keep], wt[keep]
    img = np.zeros((H, W), float)
    x0 = np.floor(px).astype(int)
    y0 = np.floor(py).astype(int)
    fx, fy = px - x0, py - y0
    for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        np.add.at(img, (yi[ok], xi[ok]), (wt * ww)[ok])
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    sig_px = SIGMA / sampling
    gauss = np.exp(-2 * (np.pi * sig_px) ** 2 * (kx ** 2 + ky ** 2))
    img = np.fft.ifft2(np.fft.fft2(img) * gauss).real
    img -= img.min()
    mx = img.max()
    return (img / mx if mx > 0 else img).astype(np.float32)


def _ncc_windows(img: np.ndarray, big: np.ndarray) -> np.ndarray:
    """Normalised correlation of ``img`` with every equally large window of ``big`` (no wrap-around)."""
    h, w = img.shape
    a = img - img.mean()
    num = np.fft.irfft2(np.fft.rfft2(big) * np.conj(np.fft.rfft2(a, s=big.shape)), s=big.shape)
    num = num[: big.shape[0] - h + 1, : big.shape[1] - w + 1]

    def window_sum(x):
        c = np.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]

    var = window_sum(big ** 2) - window_sum(big) ** 2 / (h * w)
    return num / np.sqrt(np.maximum((a ** 2).sum() * var, 1e-12))


def _vertex(m, c, p) -> float:
    """Sub-pixel offset of the maximum of a parabola through three neighbouring values."""
    d = m - 2 * c + p
    return float(np.clip(0.5 * (m - p) / d, -0.5, 0.5)) if d < 0 else 0.0


def place(img: np.ndarray, s: Structure, rotation: float, sampling: float) -> dict:
    """Best position of ``s`` on the image at this rotation: correlation ``ncc`` and shift (x, y) in pixels."""
    extra = int(np.ceil((s.lattice[0] + s.lattice[1]) / sampling)) + 2  # covers every possible origin within one cell
    big = simulate_haadf(s, sampling, (img.shape[0] + extra, img.shape[1] + extra), rotation).astype(float)
    q = _ncc_windows(img, big)
    y, x = np.unravel_index(q.argmax(), q.shape)
    fx = _vertex(q[y, x - 1], q[y, x], q[y, x + 1]) if 0 < x < q.shape[1] - 1 else 0.0
    fy = _vertex(q[y - 1, x], q[y, x], q[y + 1, x]) if 0 < y < q.shape[0] - 1 else 0.0
    return {"ncc": float(q[y, x]), "rotation": float(rotation), "shift": (x + fx, y + fy)}
