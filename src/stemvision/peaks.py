"""Find the atoms in an image: Gaussian blur against the noise, local maxima, then a joint fit of 2D Gaussians.

Pixel (column x, row y) has its centre at integer coordinates. Positions are arrays of (x, y).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def local_maxima(image: np.ndarray, blur: float, min_distance: int, threshold: float) -> np.ndarray:
    """Whole-pixel maxima of the blurred image that are brighter than ``threshold`` x its range."""
    x = image.astype(float)
    x = gaussian_filter(x, blur, mode="nearest")
    x = (x - x.min()) / (np.ptp(x) + 1e-9)
    # a tiny extra blur breaks ties on plateaus of the 8-bit image
    t = x + 1e-6 * gaussian_filter(x, 3, mode="nearest")
    y, c = np.nonzero((t == maximum_filter(t, size=2 * min_distance + 1, mode="nearest")) & (x > threshold))
    return np.stack([c, y], 1).astype(float)


def fit_gaussians(image: np.ndarray, peaks: np.ndarray, sigma: float = 8.0, iterations: int = 8, max_move: float = 4.0) -> np.ndarray:
    """Sub-pixel positions: fit all spots together (position and height each, one width, one background).

    Fitting together matters because neighbouring spots overlap. Works on the image reduced 2x, which loses nothing as
    the spots are ~8 px wide.
    """
    if len(peaks) == 0:
        return peaks
    H, W = (n // 2 * 2 for n in image.shape)
    y = image[:H, :W].astype(float).reshape(H // 2, 2, W // 2, 2).mean((1, 3)) / 255.0
    gx, gy = np.arange(W // 2) * 2 + 0.5, np.arange(H // 2) * 2 + 0.5
    p0, p, n = peaks, peaks.copy(), len(peaks)
    s, bg = sigma, float(y.min())
    col, row = (np.clip(np.round(v / 2).astype(int), 0, m - 1) for v, m in ((p[:, 0], W // 2), (p[:, 1], H // 2)))
    h = np.maximum(y[row, col] - bg, 0.01)
    for _ in range(iterations):
        dx, dy = gx[None] - p[:, :1], gy[None] - p[:, 1:]
        ex, ey = np.exp(-dx ** 2 / (2 * s * s)), np.exp(-dy ** 2 / (2 * s * s))
        outer = lambda a, b: np.einsum("ni,nj->nij", a, b).reshape(n, -1)  # rows = y
        g = outer(ey, ex)
        gdx, gdy = outer(ey, ex * dx / s ** 2) * h[:, None], outer(ey * dy / s ** 2, ex) * h[:, None]
        ds = (h[:, None] * (outer(ey, ex * dx ** 2) + outer(ey * dy ** 2, ex)) / s ** 3).sum(0)
        J = np.concatenate([gdx, gdy, g, ds[None], np.ones((1, y.size))])
        r = y.ravel() - bg - h @ g
        A = J @ J.T
        step = np.linalg.solve(A + np.diag(1e-3 * np.diag(A) + 1e-9), J @ r)
        p = p0 + np.clip(p + np.clip(np.stack([step[:n], step[n:2 * n]], 1), -2, 2) - p0, -max_move, max_move)
        h = np.maximum(h + step[2 * n:3 * n], 0.0)
        s = float(np.clip(s + np.clip(step[3 * n], -1, 1), 4.0, 14.0))
        bg += step[3 * n + 1]
    return p


def find_peaks(image: np.ndarray, blur: float = 3.0, min_distance: int = 4, threshold: float = 0.1) -> np.ndarray:
    """Positions (x, y) in pixels of all atom columns that are visible in the image."""
    return fit_gaussians(image, local_maxima(image, blur, min_distance, threshold))
