"""Command line:  python -m stemvision [--config config.yaml] [--gpus N] <command>

Run the three steps in this order:
  train     train the CNN on all training images; saves the best epoch, loss curves and confusion matrix
  fit       fit template structures to the images (CPU, the longest step)
  heights   train the height models, choose the best candidates, write the scores and the submission

Optional, after these steps (needs abTEM, see README.md):
  abtem     compare the predictions with the images using abTEM, a physical STEM simulation
"""
from __future__ import annotations

import argparse
import json
import os

import yaml

from .data import load_split


def cmd_train(args, cfg):
    from .report import plot_training, save_confusion_matrix
    from .train import load_model, run_model, train

    tr, te = (load_split(cfg["data_dir"], s) for s in ("train", "test"))
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    print(f"training on all {len(tr)} training images", flush=True)
    checkpoint = train(tr, te if te.labelled else None, cfg["out_dir"], **cfg["train"])
    print("wrote", checkpoint)
    print("wrote", plot_training(cfg["out_dir"]))
    if te.labelled:
        model, ck, device = load_model(checkpoint, cfg["train"]["device"])
        predicted = run_model(model, te.images, device)[3].argmax(1)
        path = os.path.join(cfg["out_dir"], "confusion_matrix.png")
        save_confusion_matrix(ck["types"].label(te.structures), predicted, ck["types"].names, path, f"best epoch {ck['epoch']}, {len(te)} test images")
        print("wrote", path)


def cmd_fit(args, cfg):
    from .fit import run
    from .templates import TemplateLibrary
    from .train import checkpoint_path

    checkpoint = checkpoint_path(cfg["out_dir"])
    if not os.path.exists(checkpoint):
        raise SystemExit(f"{checkpoint} not found: run `python -m stemvision train` first")
    tr, te = (load_split(cfg["data_dir"], s) for s in ("train", "test"))
    library = TemplateLibrary(checkpoint, tr.images, tr.structures, cfg["train"]["device"])
    run(library, tr, te, cfg["out_dir"], checkpoint, cfg["fit"]["candidates"], cfg["fit"]["refine"], args.workers)


def cmd_heights(args, cfg):
    from .final import run
    from .submit import validate_submission, write_submission
    from .train import pick_device

    tr, te = (load_split(cfg["data_dir"], s) for s in ("train", "test"))
    gpus = cfg["train"]["gpus"]
    devices = [f"cuda:{i}" for i in range(gpus)] if gpus else [str(pick_device(cfg["train"]["device"]))]
    preds, result = run(tr, te, cfg["out_dir"], devices, workers=args.workers, **cfg["heights"])
    if "test" in result:
        print("test images:", json.dumps(result["test"], indent=2))
    sub = cfg["submission"]
    path = write_submission(te.ids, preds, os.path.join(cfg["out_dir"], "submission"), sub["file_name"], sub["metadata"])
    print("wrote", path, "| problems:", validate_submission(path, te.ids) or "none")


def cmd_abtem(args, cfg):
    from .abtem_check import run
    from .structure import parse_answer
    from .submit import read_submission

    try:
        import abtem  # noqa: F401
    except ImportError:
        raise SystemExit("abTEM is not installed, see 'Optional: check with abTEM' in README.md")
    path = os.path.join(cfg["out_dir"], "submission", cfg["submission"]["file_name"] + ".csv.zip")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run `python -m stemvision heights` first")
    te = load_split(cfg["data_dir"], "test")
    if not te.labelled:
        raise SystemExit("the abTEM check needs the true structures of the test images")
    answers = read_submission(path)
    print(run(te, [parse_answer(answers[i]) for i in te.ids], os.path.join(cfg["out_dir"], "abtem_check"), cfg["train"]["gpus"] or 0, args.all))


def main(argv=None):
    p = argparse.ArgumentParser(prog="stemvision", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--gpus", type=int, default=None, help="number of GPUs, 0 = CPU (default: one GPU if available)")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("train", help="train the CNN")
    q.add_argument("--epochs", type=int, default=None, help="default: train.epochs in the config")
    q.set_defaults(run=cmd_train)
    for name, fn, text in (("fit", cmd_fit, "fit templates to the images"), ("heights", cmd_heights, "correct the heights, score, write the submission")):
        q = sub.add_parser(name, help=text)
        q.add_argument("--workers", type=int, default=None, help="CPU processes (default: all cores)")
        q.set_defaults(run=fn)
    q = sub.add_parser("abtem", help="optional: check the predictions with abTEM")
    q.add_argument("--all", action="store_true", help="all test images instead of 10 selected ones")
    q.set_defaults(run=cmd_abtem)
    args = p.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.gpus is not None:
        from .train import check_gpus
        cfg["train"]["gpus"] = check_gpus(args.gpus)
        cfg["train"]["device"] = "cuda" if args.gpus else "cpu"
    args.run(args, cfg)


if __name__ == "__main__":
    main()
