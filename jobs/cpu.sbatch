#!/bin/bash
#SBATCH --job-name=wsp-cpu
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch jobs/cpu.sbatch <script.py> [arguments]
# Runs one script that needs no GPU: the checks on the weights in analysis/, the graders of stored answers
# (forced_box.py, last_candidate.py, continuation_budget.py), and auto_edit/loop.py RUN --export MODEL.
set -euo pipefail
source jobs/env.sh; export HF_HUB_OFFLINE=1
"$PY" -B "$@"
