#!/bin/bash
#SBATCH --job-name=wsp-loopclose
#SBATCH --partition=gpu-long
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch --gpus=TYPE:1 jobs/loop_close.sbatch <stored texts> <dev|math500> <checkpoint> <out dir> [answer|box]
# The loop-closing harness on stored thinking-on answers (evaluate_loop_close.py).
set -euo pipefail
source jobs/env.sh; export HF_HUB_OFFLINE=1
"$PY" evaluate_loop_close.py "$1" "$2" "$3" "$4" "${5:-answer}" "${6:-}"
