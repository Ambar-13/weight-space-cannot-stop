#!/bin/bash
#SBATCH --job-name=wsp-control
#SBATCH --partition=gpu-long
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch --gpus=TYPE:1 jobs/controls.sbatch <mode> <checkpoint> <results name> <shard> <shards> [set samples seed]
# One control setting of evaluate_controls.py on one share of the problems. The last three arguments are for the
# mode more, which draws further samples of one set at a new seed.
set -euo pipefail
source jobs/env.sh; export HF_HUB_OFFLINE=1
"$PY" evaluate_controls.py "$1" "$2" "results/$3/shard$4" "$4/$5" "${@:6}"
