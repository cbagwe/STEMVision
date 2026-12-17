"""All three commands from start to end on a few simulated images, and training with two processes."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from stemvision.cli import main
from stemvision.data import load_split
from stemvision.prototypes import Prototypes
from stemvision.simulate import simulate_haadf
from stemvision.structure import Structure, format_answer
from stemvision.submit import read_submission, validate_submission
from stemvision.train import _spawn, check_gpus, load_model

CONFIG = Path(__file__).parent.parent / "config.yaml"


def write_split(path, n, seed):
    """MX2 materials in the file format of the dataset."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(n):
        m, x, a, h = rng.choice(["Mo", "W", "Ti", "Zr"]), rng.choice(["S", "Se", "Te"]), rng.uniform(3.1, 3.9), rng.uniform(0.07, 0.1)
        second = (2 / 3, 1 / 3) if i % 2 else (1 / 3, 2 / 3)
        s = Structure([a, a, 18, 90, 90, 120], [m, x, x], [[0, 0, .5], [2 / 3, 1 / 3, .5 + h], [*second, .5 - h]])
        im = np.clip(simulate_haadf(s, 0.05, rotation=30) + rng.normal(0, 0.02, (256, 256)), 0, 1)
        png = io.BytesIO()
        Image.fromarray((im * 255).astype(np.uint8)).save(png, format="PNG")
        rows.append({"id": f"{path.name[:5]}{i}", "image": {"bytes": png.getvalue(), "path": None},
                     "question": f"The chemical formula is {m}{x}2. Generate.", "answer": format_answer(s)})
    pd.DataFrame(rows).to_parquet(path)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    write_split(d / "train-00000-of-00001.parquet", 9, 0)
    write_split(d / "test-00000-of-00001.parquet", 3, 1)
    return d


def test_train_and_fit(data, tmp_path, capsys):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(data_dir=str(data), out_dir=str(tmp_path / "out"))
    cfg["train"].update(epochs=2, batch=4, width=8, pool=4)
    cfg["fit"].update(candidates=6, refine=3)
    cfg["heights"].update(epochs=2, batch=4, models=1)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    run = lambda *a: main(["--config", str(tmp_path / "config.yaml"), "--gpus", "0", *a])
    run("train")
    run("fit", "--workers", "2")
    run("heights", "--workers", "2")
    out = tmp_path / "out"
    for f in ("model.pt", "best_epoch.json", "train_log.csv", "loss_curve.png", "confusion_matrix.png", "confusion_matrix.csv"):
        assert (out / f).exists()
    test = json.loads((out / "metrics.json").read_text())["test"]["final_method"]
    assert test["images"] == 3 and test["correct_elements"] == 1 and test["mae_a"] < 0.05
    sub = next((out / "submission").glob("*.csv.zip"))
    ids = load_split(str(data), "test").ids
    assert len(read_submission(str(sub))) == 3 and validate_submission(str(sub), ids) == []
    assert validate_submission(str(sub), ids[:-1])  # reports the unexpected id

    capsys.readouterr()
    run("fit", "--workers", "2")
    run("heights", "--workers", "2")
    text = capsys.readouterr().out
    assert text.count("already done") == 2 and "training" not in text  # finished parts are reused
    run("train", "--epochs", "1")
    capsys.readouterr()
    run("fit", "--workers", "2")  # a new CNN needs new fits
    assert "already done" not in capsys.readouterr().out


def test_training_with_two_processes(data, tmp_path):
    tr, te = load_split(str(data), "train"), load_split(str(data), "test")
    types = Prototypes(min_count=2)
    kw = dict(types=types, labels=types.fit(tr.structures), type_weight=0.1, gamma_weight=0.2, epochs=2, batch=4, lr=2e-3, weight_decay=1e-4,
              width=8, pool=4, max_roll=4, noise=0.03, elem_weight=0.5, device="cpu", seed=0, log=print)
    _spawn(2, (tr, te, str(tmp_path)), kw)
    assert len((tmp_path / "train_log.csv").read_text().splitlines()) == 3  # header and one row per epoch
    load_model(str(tmp_path / "model.pt"), "cpu")


def test_too_many_gpus():
    with pytest.raises(SystemExit):
        check_gpus(torch.cuda.device_count() + 1)
