#!/bin/bash
#SBATCH --job-name=wsp-setup
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:55:00
#SBATCH --output=logs/%x-%j.out
# Installs on the machine's local disk, where many small files are fast, then keeps the environment as one archive.
set -euo pipefail
LOCAL=/tmp/wsp-setup-$SLURM_JOB_ID
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL"; df -h /tmp | tail -1
python3 -m venv "$LOCAL/venv"
"$LOCAL/venv/bin/pip" install -q uv
export UV_CACHE_DIR=$LOCAL/uv UV_LINK_MODE=copy
echo install start $(date +%T)
"$LOCAL/venv/bin/uv" pip install -q --python "$LOCAL/venv/bin/python" "vllm==0.33.0" "transformers==5.20.2" "math-verify==0.9.0" datasets huggingface_hub
echo install done $(date +%T)
"$LOCAL/venv/bin/python" -c "import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
export HF_HOME=$PWD/hf
"$LOCAL/venv/bin/hf" download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/base
"$LOCAL/venv/bin/hf" download RikiyaT/Qwen3.5-0.8B-weight-space-programming --revision d1671a178705bcab7644806d23c535517f35723b --local-dir models/edited
ls models/base models/edited | head -30
tar -cf venv.tar.part -C "$LOCAL" venv && mv venv.tar.part venv.tar
ls -la venv.tar; echo all done $(date +%T)
