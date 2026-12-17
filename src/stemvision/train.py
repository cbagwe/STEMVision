"""Train the network (image -> lattice, elements, structure type, gamma) on the CPU, one GPU or several GPUs.

All training images are used. The test images are only measured after each epoch; they never influence the
weights or which epoch is kept. The kept (best) epoch has the lowest score on the training images, where

    score = MAE(a) / spread(a) + MAE(gamma) / spread(gamma)

and spread is the MAE of always answering the training median. Both errors therefore count equally.

Gamma is learned as a class (the labels are whole degrees, nearly always 90, 119 or 120).

Several GPUs: one process per GPU (DistributedDataParallel). ``batch`` is the total batch size, split
across the GPUs, so the learning rate and number of steps do not depend on the number of GPUs.
"""
from __future__ import annotations

import csv
import json
import os
import socket
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import StemDataset
from .model import StemNet, gamma_from_logits, lattice_to_target, prep_batch, target_to_lattice
from .prototypes import Prototypes


def element_vocab(structures) -> list:
    return sorted({s for st in structures for s in st.species})


def multi_hot(structures, vocab) -> np.ndarray:
    idx = {e: i for i, e in enumerate(vocab)}
    y = np.zeros((len(structures), len(vocab)), np.float32)
    for r, st in enumerate(structures):
        for e in st.species:
            if e in idx:
                y[r, idx[e]] = 1.0
    return y


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_gpus(n: int) -> int:
    """Validate a requested number of GPUs (0 = CPU)."""
    have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n < 0 or n > have:
        raise SystemExit(f"requested {n} GPU(s), but PyTorch can use {have} (check nvidia-smi and that a CUDA build of torch is installed)")
    return n


@torch.no_grad()
def run_model(model, images_u8: np.ndarray, device, batch: int = 64):
    """Return (embedding, lattice(6, normalised), element_probs, structure_type_logits, gamma_logits) for all images."""
    model.eval()
    embs, lats, els, types, gammas = [], [], [], [], []
    for i in range(0, len(images_u8), batch):
        x = prep_batch(torch.from_numpy(images_u8[i:i + batch]).to(device), model.pool)
        e, l, el, ty, ga = model(x)
        embs.append(e.cpu()); lats.append(l.cpu()); els.append(torch.sigmoid(el).cpu()); types.append(ty.cpu()); gammas.append(ga.cpu())
    return tuple(torch.cat(v).float().numpy() for v in (embs, lats, els, types, gammas))


def checkpoint_path(out_dir: str) -> str:
    return os.path.join(out_dir, "model.pt")


def train(
    train_ds: StemDataset,
    test_ds: StemDataset | None,
    out_dir: str,
    epochs: int = 60,
    batch: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    width: int = 32,
    pool: int = 1,
    max_roll: int = 8,
    noise: float = 0.03,
    elem_weight: float = 0.5,
    type_weight: float = 0.1,
    gamma_weight: float = 0.2,
    device: str | None = None,
    seed: int = 0,
    log=print,
    gpus: int | None = None,
) -> str:
    """Train and return the checkpoint path. ``gpus``: None = use ``device``, 0 = CPU, N = that many GPUs."""
    os.makedirs(out_dir, exist_ok=True)
    if gpus is not None:
        device = "cuda" if check_gpus(gpus) else "cpu"
    t0 = time.time()
    types = Prototypes()
    labels = types.fit(train_ds.structures)
    log(f"{len(types.names) - 1} common structure types + 'other' ({np.mean(labels == len(types.names) - 1):.0%} of the images), found in {time.time() - t0:.0f}s")
    kw = dict(types=types, labels=labels, type_weight=type_weight, gamma_weight=gamma_weight, epochs=epochs, batch=batch,
              lr=lr, weight_decay=weight_decay, width=width, pool=pool, max_roll=max_roll, noise=noise, elem_weight=elem_weight, device=device, seed=seed, log=log)
    if gpus is not None and gpus > 1:
        _spawn(gpus, (train_ds, test_ds, out_dir), kw)
    else:
        _train(train_ds, test_ds, out_dir, **kw)
    return checkpoint_path(out_dir)


def _spawn(world: int, args: tuple, kw: dict):
    with socket.socket() as s:  # free local port for the processes to find each other
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(world, port, args, kw), nprocs=world)


def _worker(rank: int, world: int, port: int, args: tuple, kw: dict):
    dist = torch.distributed
    if kw["device"] == "cuda":
        torch.cuda.set_device(rank)
        kw = {**kw, "device": f"cuda:{rank}"}
    backend = "nccl" if kw["device"].startswith("cuda") else "gloo"
    dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        _train(*args, **kw, rank=rank, world=world)
    finally:
        dist.destroy_process_group()


def _train(train_ds, test_ds, out_dir, *, types, labels, type_weight, gamma_weight, epochs, batch, lr, weight_decay,
           width, pool, max_roll, noise, elem_weight,
           device, seed, log, rank: int = 0, world: int = 1):
    """Training loop of one process; only rank 0 measures the test images, logs and saves."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)  # same on every rank: all ranks agree on the shuffling
    dev = pick_device(device)
    st_tr = train_ds.structures
    vocab = element_vocab(st_tr)
    lat_t = lattice_to_target(np.stack([s.lattice for s in st_tr])).astype(np.float32)
    mu, sd = lat_t.mean(0), lat_t.std(0) + 1e-6
    gammas = np.unique([s.lattice[5] for s in st_tr])
    a_tr, g_tr = (np.array([s.lattice[k] for s in st_tr]) for k in (0, 5))
    spread_a, spread_g = (max(float(np.abs(v - np.median(v)).mean()), 1e-6) for v in (a_tr, g_tr))

    def targets(structures, type_labels):
        lat = lattice_to_target(np.stack([s.lattice for s in structures])).astype(np.float32)
        g = np.array([s.lattice[5] for s in structures])
        return (torch.from_numpy((lat - mu) / sd), torch.from_numpy(multi_hot(structures, vocab)), torch.from_numpy(type_labels).long(),
                torch.from_numpy(np.abs(g[:, None] - gammas[None]).argmin(1)).long())

    def loss_fn(pl, pe, pt, pg, yl, ye, yt, yg):
        return (F.smooth_l1_loss(pl.float(), yl) + elem_weight * F.binary_cross_entropy_with_logits(pe.float(), ye)
                + type_weight * F.cross_entropy(pt.float(), yt) + gamma_weight * F.cross_entropy(pg.float(), yg))

    def measure(ds, y):
        """Loss and errors of the network itself on a data set, without augmentation."""
        _, lp, p_el, p_ty, p_g = run_model(model, ds.images, dev)
        lat = target_to_lattice(lp * sd + mu)
        lat[:, 5] = gamma_from_logits(p_g, gammas)
        mae = np.abs(lat - np.stack([s.lattice for s in ds.structures])).mean(0)
        loss = loss_fn(torch.from_numpy(lp), torch.logit(torch.from_numpy(p_el), eps=1e-6), torch.from_numpy(p_ty), torch.from_numpy(p_g), *y)
        return {"loss": float(loss), "mae_a": mae[0], "mae_b": mae[1], "mae_c": mae[2], "mae_gamma": mae[5],
                "score": mae[0] / spread_a + mae[5] / spread_g, "elem_exact": float(((p_el > 0.5) == (y[1].numpy() > 0.5)).all(1).mean())}

    cpu_train = targets(st_tr, labels)
    y_train = [v.to(dev) for v in cpu_train]
    has_test = test_ds is not None
    cpu_test = targets(test_ds.structures, types.label(test_ds.structures)) if has_test and rank == 0 else None
    X = torch.from_numpy(train_ds.images).to(dev)  # uint8, ~0.2 GB for the full dataset: no data loader needed

    model = StemNet(len(vocab), len(types.names), len(gammas), width=width).to(dev)
    model.pool = pool
    net = model
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None)
        torch.manual_seed(seed + rank)  # different noise on each rank
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * int(np.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    log_path = os.path.join(out_dir, "train_log.csv")
    best, best_test = {"train_score": np.inf}, {"test_score": np.inf}
    with open(log_path if rank == 0 else os.devnull, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss", "test_loss", "train_mae_a", "train_mae_gamma", "train_score", "test_mae_a", "test_mae_b",
                    "test_mae_c", "test_mae_gamma", "test_score", "test_elem_exact", "seconds"])
        for ep in range(1, epochs + 1):
            model.train()
            t0 = time.time()
            perm = rng.permutation(len(X))
            tot, seen = torch.zeros((), device=dev), 0
            for i in range(0, len(perm), batch):
                b = perm[i:i + batch]
                if len(b) % world:  # equal shards: repeat a few samples in the last batch
                    b = np.concatenate([b, np.resize(b, world - len(b) % world)])
                b = torch.from_numpy(b[rank::world]).to(dev)
                xb = X[b]
                if max_roll > 0:  # images are views of a periodic lattice: small circular shifts are label-preserving
                    dy, dx = rng.integers(-max_roll, max_roll + 1, size=2)
                    xb = torch.roll(xb, shifts=(int(dy), int(dx)), dims=(1, 2))
                xb = prep_batch(xb, pool)
                if noise > 0:
                    xb = xb + noise * torch.randn_like(xb)
                with torch.autocast(device_type=dev.type, enabled=amp):
                    loss = loss_fn(*net(xb)[1:], *(y[b] for y in y_train))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.detach() * len(b)
                seen += len(b)
            if world > 1:
                torch.distributed.all_reduce(tot)
            if rank != 0:
                continue
            train_loss = tot.item() / (seen * world)
            tr = measure(train_ds, cpu_train)
            te = measure(test_ds, cpu_test) if has_test else dict.fromkeys(tr, np.nan)
            sec = time.time() - t0
            w.writerow([ep, train_loss, te["loss"], tr["mae_a"], tr["mae_gamma"], tr["score"], te["mae_a"], te["mae_b"], te["mae_c"],
                        te["mae_gamma"], te["score"], te["elem_exact"], sec]); fh.flush()
            log(f"epoch {ep:3d}  loss train {train_loss:.4f} test {te['loss']:.4f}  MAE a train {tr['mae_a']:.3f} test {te['mae_a']:.3f}  "
                f"MAE gamma train {tr['mae_gamma']:.3f} test {te['mae_gamma']:.3f}  score train {tr['score']:.4f} test {te['score']:.4f}  ({sec:.0f}s)")
            info = {"epoch": ep, "train_loss": train_loss, "train_score": float(tr["score"]), "train_mae_a": float(tr["mae_a"]),
                    "train_mae_gamma": float(tr["mae_gamma"])}
            if has_test:
                info.update(test_loss=te["loss"], test_score=float(te["score"]), test_mae_a=float(te["mae_a"]), test_mae_gamma=float(te["mae_gamma"]))
                if info["test_score"] < best_test["test_score"]:
                    best_test = info
            if info["train_score"] < best["train_score"]:
                best = info
                torch.save({"state": model.state_dict(), "epoch": ep, "width": width, "pool": pool, "vocab": vocab,
                            "mu": mu, "sd": sd, "types": types, "gammas": gammas}, checkpoint_path(out_dir))
    if rank == 0:
        log(f"BEST EPOCH: {best['epoch']} of {epochs}, lowest combined MAE(a) + MAE(gamma) score on the training images; this model is kept")
        summary = {"epochs": epochs, "score": f"MAE(a) / {spread_a:.4f} + MAE(gamma) / {spread_g:.4f}", "best_epoch": best}
        if has_test:
            log(f"for information only: lowest score on the test images at epoch {best_test['epoch']} "
                f"(MAE a {best_test['test_mae_a']:.3f} A, MAE gamma {best_test['test_mae_gamma']:.3f} deg)")
            summary["best_on_test_for_information_only"] = best_test
        with open(os.path.join(out_dir, "best_epoch.json"), "w") as fh:
            json.dump(summary, fh, indent=2)


def load_model(path: str, device: str | None = None):
    dev = pick_device(device)
    ck = torch.load(path, map_location=dev, weights_only=False)
    model = StemNet(len(ck["vocab"]), len(ck["types"].names), len(ck["gammas"]), width=ck["width"]).to(dev)
    model.load_state_dict(ck["state"])
    model.pool = ck["pool"]
    model.eval()
    return model, ck, dev
