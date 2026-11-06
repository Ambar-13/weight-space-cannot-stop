#!/bin/bash
#SBATCH --job-name=wsp-eval
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:55:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch --gpus=TYPE:1 jobs/eval.sbatch <checkpoint> <results name> <shard> <shards> [sets] [protocol]
# The authors' evaluate.py, unchanged, on one share of the problems of each set. The sets default to the seven
# math sets and the protocol to think35.
set -euo pipefail
source jobs/env.sh; export HF_HUB_OFFLINE=1
"$PY" exp8_math/code/evaluate.py run "$1" "results/$2/shard$3" \
    --sets "${5:-math500,gsm8k,amc23,minerva,olympiad,aime24,aime25}" --protocol "${6:-think35}" --shard "$3/$4"
