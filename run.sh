#!/usr/bin/env bash
# All three steps: train the CNN, fit the structures, correct the heights and write the submission.
#   bash run.sh                          asks for the number of GPUs
#   bash run.sh --gpus 4 --workers 26    does not ask; 0 GPUs = CPU, workers = CPU processes (default: all cores)
# An interrupted run can be continued:   bash run.sh --continue --gpus 4
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # works without installing the package
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
if ! python -c "import torch, numpy, scipy, pandas, pyarrow, PIL, yaml, matplotlib, stemvision"; then
  echo "Python packages are missing in $(command -v python || echo 'python (not found)'). Activate the environment first (see Setup in README.md)." >&2
  exit 1
fi

gpus=""; workers=(); continue=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) gpus="${2:?--gpus needs a number}"; shift 2 ;;
    --workers) workers=(--workers "${2:?--workers needs a number}"); shift 2 ;;
    --continue) continue=yes; shift ;;
    *) echo "usage: bash run.sh [--gpus N] [--workers N] [--continue]" >&2; exit 2 ;;
  esac
done
if [ -z "${gpus}" ]; then
  available="$(python -c 'import torch; print(torch.cuda.device_count())')"
  gpus="${available}"
  if [ -t 0 ]; then
    read -r -p "Number of GPUs (0-${available}, 0 = CPU) [${available}]: " answer
    gpus="${answer:-${available}}"
  fi
fi

step() { echo "=== $(date +%H:%M) $1"; python -u -m stemvision --gpus "${gpus}" "$@"; }
if [ -z "${continue}" ] || [ ! -f outputs/best_epoch.json ]; then step train; fi
step fit ${workers[@]+"${workers[@]}"}
step heights ${workers[@]+"${workers[@]}"}
echo "=== $(date +%H:%M) finished: scores in outputs/metrics.json, submission in outputs/submission/"
