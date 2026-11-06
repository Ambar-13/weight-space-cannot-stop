#!/bin/bash
#SBATCH --job-name=wsp-prep
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch jobs/prep.sbatch <math|more|gpqa>
# Writes the benchmark files under data/bench (prep_benchmarks.py). math also rebuilds Astra's edit and checks it
# against the released model. more first installs the official IFEval checkers into extra/.
set -uo pipefail
source jobs/env.sh
case "$1" in
  math)
    "$PY" prep_benchmarks.py math && "$PY" check_edit.py ;;
  more)
    "$LOCAL/venv/bin/uv" pip install -q --target extra --python "$PY" --no-deps lm-eval langdetect immutabledict nltk 2>&1 | tail -2
    "$PY" prep_benchmarks.py more 2>&1 | grep -v -E "Generating|Warning|^$" | tail -20 ;;
  gpqa)
    "$PY" prep_benchmarks.py gpqa 2>&1 | grep -v -E "Generating|Warning" ;;
  *)
    echo "unknown group: $1" >&2
    exit 1 ;;
esac
