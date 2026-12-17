"""Write and check the leaderboard submission: a csv.zip with the columns id and prediction, plus metadata.json.

``prediction`` is the structure in the text format of the dataset (lattice lengths, angles, atoms, Miller index).
"""
from __future__ import annotations

import csv
import io
import json
import os
import zipfile

from .structure import format_answer, parse_answer

def write_submission(ids: list, preds: list, out_dir: str, name: str, metadata: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "prediction"])
    w.writerows([i, format_answer(s)] for i, s in zip(ids, preds))
    path = os.path.join(out_dir, f"{name}.csv.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.csv", buf.getvalue())
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    return path


def read_submission(zpath: str) -> dict:
    """Read a csv.zip back into {id: text}."""
    with zipfile.ZipFile(zpath) as z:
        members = [n for n in z.namelist() if n.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected exactly one csv in zip, found {members}")
        rows = list(csv.DictReader(io.StringIO(z.read(members[0]).decode())))
    return {r["id"]: r["prediction"] for r in rows}


def validate_submission(zpath: str, expected_ids: list) -> list:
    """Return a list of problems (empty list = OK)."""
    problems = []
    try:
        got = read_submission(zpath)
    except Exception as e:  # noqa: BLE001
        return [f"cannot read {zpath}: {e}"]
    missing = set(expected_ids) - set(got)
    extra = set(got) - set(expected_ids)
    if missing:
        problems.append(f"{len(missing)} test ids missing, e.g. {sorted(missing)[:3]}")
    if extra:
        problems.append(f"{len(extra)} unexpected ids, e.g. {sorted(extra)[:3]}")
    if len(got) != len(expected_ids):
        problems.append(f"row count {len(got)} != {len(expected_ids)}")
    bad = 0
    for text in got.values():
        try:
            ok = all(abs(v) < 1e4 for v in parse_answer(text).lattice)
        except ValueError:
            ok = False
        bad += not ok
    if bad:
        problems.append(f"{bad} predictions do not parse back to a structure")
    return problems
