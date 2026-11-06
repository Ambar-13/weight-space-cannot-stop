#!/bin/bash
#SBATCH --job-name=wsp-gpu
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:55:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch --gpus=TYPE:1 jobs/gpu.sbatch <script.py> [arguments]
# Runs one script that needs the model on one GPU: claude_edit/forward.py REQUEST for a practice pass,
# claude_edit/wrong_answer_runs.py, and the scripts of auto_edit/. auto_edit/loop.py RUN runs the editor's whole
# loop inside this one job, and auto_edit/engine.py generate REQUEST screens a model for looping.
set -euo pipefail
source jobs/env.sh; export HF_HUB_OFFLINE=1 TMPDIR=$LOCAL
"$PY" "$@"
