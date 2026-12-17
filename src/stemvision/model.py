"""Residual CNN that reads a STEM image and predicts lattice, elements, structure type and gamma.

Its 128 numbers per image (the embedding) are also used to find training images that look similar, see ``templates.py``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def lattice_to_target(lat: np.ndarray) -> np.ndarray:
    """(…,6) a,b,c,alpha,beta,gamma -> log-lengths and angles/90."""
    lat = np.asarray(lat, float)
    return np.concatenate([np.log(lat[..., :3]), lat[..., 3:] / 90.0], -1)


def target_to_lattice(t) -> np.ndarray:
    t = np.asarray(t, float)
    return np.concatenate([np.exp(t[..., :3]), t[..., 3:] * 90.0], -1)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        g = lambda c: nn.GroupNorm(min(8, c), c)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = g(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = g(cout)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), g(cout))

    def forward(self, x):
        y = F.gelu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.gelu(y + (x if self.skip is None else self.skip(x)))


def _stem(w):
    return nn.Sequential(nn.Conv2d(1, w, 5, 2, 2, bias=False), nn.GroupNorm(min(8, w), w), nn.GELU())


def _body(w, mults):
    chans = [w] + [m * w for m in mults]
    layers = []
    for cin, cout in zip(chans[:-1], chans[1:]):
        layers += [_Block(cin, cout, 2), _Block(cout, cout, 1)]
    return nn.Sequential(*layers)


def _pool(h):
    return torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)  # avg + max pooling


class StemNet(nn.Module):
    """forward(x) -> embedding, lattice, element logits, structure-type logits, gamma logits."""

    def __init__(self, n_elements: int, n_types: int, n_gammas: int, width: int = 32, embed_dim: int = 128):
        super().__init__()
        self.stem = _stem(width)
        self.body = _body(width, (2, 4, 8, 8))
        self.embed = nn.Linear(16 * width, embed_dim)
        self.lat_head = nn.Sequential(nn.GELU(), nn.Linear(embed_dim, 6))
        self.el_head = nn.Sequential(nn.GELU(), nn.Linear(embed_dim, n_elements))
        self.type_head = nn.Sequential(nn.GELU(), nn.Linear(embed_dim, n_types))
        self.gamma_head = nn.Sequential(nn.GELU(), nn.Linear(embed_dim, n_gammas))

    def features(self, x):
        return _pool(self.body(self.stem(x)))

    def forward(self, x):
        e = self.embed(self.features(x))
        return e, self.lat_head(e), self.el_head(e), self.type_head(e), self.gamma_head(e)


def gamma_from_logits(logits, values) -> np.ndarray:
    """The angle with the smallest expected absolute error: the median of the predicted distribution over ``values`` (sorted)."""
    z = np.asarray(logits, float)
    p = np.exp(z - z.max(1, keepdims=True))
    cdf = np.cumsum(p / p.sum(1, keepdims=True), 1)
    return np.asarray(values)[np.minimum((cdf < 0.5).sum(1), len(values) - 1)]


def prep_batch(u8: torch.Tensor, pool: int = 1) -> torch.Tensor:
    """uint8 (B,H,W) -> float (B,1,H,W), average-pooled by ``pool`` and per-image standardised."""
    x = u8.float().unsqueeze(1) / 255.0
    if pool > 1:
        x = F.avg_pool2d(x, pool)
    m = x.mean((2, 3), keepdim=True)
    s = x.std((2, 3), keepdim=True) + 1e-6
    return (x - m) / s
