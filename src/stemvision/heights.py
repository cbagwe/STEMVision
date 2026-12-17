"""Height model: a graph network that corrects the z of the fitted candidates.

The image does not show z, so a fitted candidate still has the heights of its template, a material with other elements.
The network learns from the training structures how heights change with the elements and the lattice. Nodes are the atoms
(element now, and element of the template), edges are neighbours in the periodic layer. Turning the layer upside down
also turns the correction: features ``s`` stay the same, features ``v`` change sign.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .elements import PROPS
from .metrics import overlay
from .structure import Structure, Z_OF, lattice_matrix

CUTOFF = 6.5  # Angstrom, seen from above


# ------------------------------------------------------------------ data
def prepare(args) -> dict:
    """Network input for all candidates of one image. ``args``: fitted candidates, true structure (None if unknown)."""
    fitted, true = args
    out = []
    for c in fitted:
        s, t = c["structure"], c["template_lattice"]
        m, n = lattice_matrix(s.lattice)[:2, :2], s.n_atoms
        k = int(np.ceil(CUTOFF / min(abs(np.linalg.det(m)) / np.linalg.norm(m, axis=1)))) + 1
        g = np.stack(np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1), indexing="ij"), -1).reshape(-1, 2)
        xy = s.frac[:, :2] @ m
        d = np.linalg.norm(xy[None, :, None] - xy[:, None, None] + (g @ m)[None, None], axis=-1)
        i, j, q = np.nonzero(d < CUTOFF)
        keep = ~((i == j) & (d[i, j, q] < 1e-6))
        e = overlay(s, true) if true is not None else None
        out.append({"el": [Z_OF[x] for x in s.species], "site": [Z_OF[x] for x in c["template_species"]], "z": s.heights(),
                    "i": i[keep], "j": j[keep], "d": d[i, j, q][keep], "err": np.zeros((n, 3)) if e is None else e, "match": e is not None,
                    "glob": [(c["ncc"] - 0.97) * 30, c["sim"] * 3 - 2, c["chem"], float(c["usual"]), np.log(s.lattice[0] / t[0]) * 20,
                             np.log(s.lattice[1] / t[1]) * 20, s.lattice[0] / 5 - 1, s.lattice[1] / 5 - 1]})
    if out:  # compared with the best candidate of the same image; ``base`` is a simple overall score
        ncc, sim, chem = (np.array([c[k] for c in fitted]) for k in ("ncc", "sim", "chem"))
        base = ncc - 0.03 * chem + 0.5 * sim - 0.003 * np.array([not c["usual"] for c in fitted])
        for c, *g in zip(out, (ncc - ncc.max()) * 100, (sim - sim.max()) * 10, chem - chem.min(), (base - base.max()) * 50):
            c["glob"] += g
            c["base"] = g[3] / 50
    return out


class Batch:
    """All candidates of several images as flat tensors."""

    def __init__(self, items: list, device):
        cands = [c for it in items for c in it]
        n = np.array([len(c["z"]) for c in cands])
        start = np.r_[0, n.cumsum()[:-1]]
        cat = lambda k, dt: torch.as_tensor(np.concatenate([np.asarray(c[k]) for c in cands]), dtype=dt, device=device)
        self.el, self.site, self.z, self.err = cat("el", torch.long), cat("site", torch.long), cat("z", torch.float32), cat("err", torch.float32)
        e = np.array([len(c["i"]) for c in cands])
        off = torch.as_tensor(np.repeat(start, e), device=device)
        self.i, self.j, self.d = cat("i", torch.long) + off, cat("j", torch.long) + off, cat("d", torch.float32)
        self.glob = torch.as_tensor(np.clip([c["glob"] for c in cands], -4, 4), dtype=torch.float32, device=device)
        self.match = torch.as_tensor([c["match"] for c in cands], device=device)
        self.n = torch.as_tensor(n, device=device)
        self.cand = torch.as_tensor(np.repeat(np.arange(len(cands)), n), device=device)  # candidate of each atom

    def mean(self, x):
        """Mean over the atoms of each candidate."""
        return torch.zeros(len(self.n), *x.shape[1:], device=x.device, dtype=x.dtype).index_add_(0, self.cand, x) / self.n.view(-1, *[1] * (x.dim() - 1))

    def centre(self, x):
        return x - self.mean(x)[self.cand]


# ------------------------------------------------------------------ network
def _mlp(*dims, drop=0.0):
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.SiLU(), nn.Dropout(drop)]
    return nn.Sequential(*layers[:-2])


class _Layer(nn.Module):
    def __init__(self, h, hv, n_rbf, drop):
        super().__init__()
        self.msg = _mlp(2 * h + 2 * n_rbf + 3 * hv, h, h + 3 * hv, drop=drop)
        self.upd = _mlp(2 * h + hv, h, h + hv, drop=drop)
        self.mix, self.step = nn.Linear(hv, hv, bias=False), nn.Linear(hv, 1, bias=False)
        self.norm, self.h, self.hv = nn.LayerNorm(h), h, hv

    def forward(self, s, v, z, b, rbf, cut):
        dz = z[b.j] - z[b.i]
        u = (dz / (1 + dz.abs()))[:, None]
        sn = self.norm(s)
        m = self.msg(torch.cat([sn[b.i], sn[b.j], rbf(b.d), rbf((b.d ** 2 + dz ** 2 + 1e-6).sqrt()), v[b.i] * u, v[b.j] * u, v[b.i] * v[b.j]], 1)) * cut
        ms, a, c, g = m.split([self.h, self.hv, self.hv, self.hv], 1)
        agg = torch.zeros_like(s).index_add_(0, b.i, ms.to(s.dtype)) / 4
        av = torch.zeros_like(v).index_add_(0, b.i, (a * u + c * v[b.j] + g * dz[:, None]).to(v.dtype)) / 8
        v = v + av
        v = v / (1 + (v ** 2).mean(1, keepdim=True)).sqrt()  # keeps the values bounded
        w = self.mix(v)
        ds, gate = self.upd(torch.cat([sn, agg, v * w], 1)).split([self.h, self.hv], 1)
        v = v * torch.tanh(gate) + w * 0.5
        return s + ds, v, z + b.centre(self.step(v)[:, 0])


class HeightNet(nn.Module):
    def __init__(self, h=128, hv=32, layers=4, n_rbf=24, drop=0.1):
        super().__init__()
        table = torch.zeros(120, 4)
        for e, p in PROPS.items():
            table[Z_OF[e]] = torch.as_tensor(p, dtype=torch.float32)
        self.register_buffer("props", (table - table[1:95].mean(0)) / table[1:95].std(0))
        self.register_buffer("mu", torch.linspace(0, CUTOFF + 1, n_rbf))
        self.emb = nn.Embedding(120, 16)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.inp = _mlp(4 * 3 + 32 + 12, h, h)
        self.layers = nn.ModuleList(_Layer(h, hv, n_rbf, drop) for _ in range(layers))
        for l in self.layers:
            nn.init.zeros_(l.step.weight)
        self.error = _mlp(2 * h + hv + 12 + 1, h, 1, drop=drop)  # expected size of the remaining z error
        self.hv, self.width = hv, (CUTOFF + 1) / n_rbf

    def rbf(self, d):
        return torch.exp(-0.5 * ((d[:, None] - self.mu) / self.width) ** 2)

    def forward(self, b: Batch):
        """(corrected heights of all atoms, expected z RMSD of every candidate)"""
        p, q = self.props[b.el], self.props[b.site]
        s = self.inp(torch.cat([p, q, p - q, self.emb(b.el), self.emb(b.site), b.glob[b.cand]], 1))
        v, z = s.new_zeros(len(s), self.hv), b.z
        cut = (0.5 * (torch.cos(np.pi * b.d / CUTOFF) + 1))[:, None]
        for l in self.layers:
            s, v, z = l(s, v, z, b, self.rbf, cut)
        x = torch.cat([b.mean(s), (b.mean(s ** 2) + 1e-6).sqrt(), b.mean(v ** 2), b.glob, b.mean((z - b.z)[:, None] ** 2)], 1)
        return z, nn.functional.softplus(self.error(x.detach())[:, 0] - 2)


# ------------------------------------------------------------------ training
def train_heights(items: list, device, epochs=80, batch=48, lr=1.5e-3, seed=0, noise=0.1, log=print) -> dict:
    """Train on prepared images; returns the averaged weights (EMA)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    items = [it for it in items if it and any(c["match"] for c in it)]
    model = HeightNet().to(device)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps = epochs * int(np.ceil(len(items) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for ep in range(1, epochs + 1):
        model.train()
        perm, tot = rng.permutation(len(items)), 0.0
        for q in range(0, len(perm), batch):
            b = Batch([items[r] for r in perm[q:q + batch]], device)
            if noise:  # change the thickness of the layer and single atoms a little; the target stays the same
                scale = 1 + noise * torch.randn(len(b.n), device=device) * (torch.rand(len(b.n), device=device) < 0.5)
                z = b.centre(b.z * scale[b.cand] + 0.3 * noise * torch.randn_like(b.z) * (scale[b.cand] != 1))
                b.err = torch.cat([b.err[:, :2], (b.err[:, 2] + z - b.z)[:, None]], 1)
                b.z = z
            z, expected = model(b)
            xy = b.mean((b.err[:, :2] ** 2).sum(1))
            zz = b.mean(b.centre(b.err[:, 2] + z - b.z) ** 2)  # squared z error after the correction
            good = (b.match & (xy < 0.25)).float()  # atoms can only be paired reliably if x, y are about right
            e = (zz + 1e-4).sqrt()
            loss = ((e + 0.2 * (expected - e.detach()).abs()) * good).sum() / good.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                opt.step()
            sched.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].lerp_(v, 0.005) if v.is_floating_point() else ema[k].copy_(v)
            tot += loss.item() * len(items[q:q + batch])
        if ep % 20 == 0 or ep == epochs:
            log(f"epoch {ep:3d} of {epochs}, loss {tot / len(items):.3f}", flush=True)
    return {k: v.cpu() for k, v in ema.items()}


@torch.no_grad()
def predict_heights(models: list, items: list, device, batch=64) -> list:
    """Per image: (corrected heights of every candidate, expected z RMSD of every candidate), averaged over the models."""
    out = []
    for q in range(0, len(items), batch):
        part = items[q:q + batch]
        b = Batch([it for it in part if it], device)
        res = [m.eval()(b) for m in models]
        z = np.split(torch.stack([a for a, _ in res]).mean(0).cpu().numpy(), np.cumsum(b.n.cpu().numpy())[:-1])
        e, pos = torch.stack([a for _, a in res]).mean(0).cpu().numpy(), 0
        for it in part:
            out.append((z[pos:pos + len(it)], e[pos:pos + len(it)]))
            pos += len(it)
    return out


def corrected(c: dict, z: np.ndarray) -> Structure:
    """The fitted structure with new heights; gamma as stored for the template."""
    s = c["structure"]
    lat, frac = s.lattice.copy(), s.frac.copy()
    lat[5] = c["gamma_stored"]
    frac[:, 2] = 0.5 + (z - z.mean()) / lat[2]
    return Structure(lat, s.species, frac, s.miller)
