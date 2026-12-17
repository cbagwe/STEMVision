"""Load the train and test images from the parquet files of the Hugging Face dataset."""
from __future__ import annotations

import io
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .structure import parse_answer, parse_formula


@dataclass
class StemDataset:
    images: np.ndarray  # (N, H, W) uint8
    ids: list
    answers: list       # text of the true structure, "" if unknown
    formulas: list      # chemical formula from the prompt, e.g. {"Mo": 1, "S": 2}

    def __len__(self):
        return len(self.ids)

    @cached_property
    def structures(self) -> list:
        return [parse_answer(a) for a in self.answers]

    @property
    def labelled(self) -> bool:
        return all(a.strip() for a in self.answers)


def load_split(folder: str, split: str) -> StemDataset:
    """Load 'train' or 'test' from ``<split>-*.parquet`` in ``folder`` or its subfolders."""
    files = sorted(f for f in Path(folder).rglob(f"{split}-*.parquet") if not f.name.startswith("."))
    if not files:
        raise SystemExit(f"no {split}-*.parquet in {folder}: download the dataset first (see README.md)")
    rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_dict("records")
    images = np.stack([np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"), dtype=np.uint8) for r in rows])
    return StemDataset(images, [str(r["id"]) for r in rows], [str(r.get("answer") or "") for r in rows],
                       [parse_formula(str(r.get("question", ""))) for r in rows])
