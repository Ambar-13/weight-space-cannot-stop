#!/bin/bash
#SBATCH --job-name=wsp-other
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:55:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch jobs/other.sbatch <checkpoint> <out dir> <set> [i/k]
set -euo pipefail
source jobs/env.sh; export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/extra:${PYTHONPATH:-}
"$PY" other_eval.py "$@"
