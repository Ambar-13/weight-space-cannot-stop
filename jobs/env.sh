# Unpacks the environment onto this machine's local disk for the length of one job, and sets PY.
LOCAL=/tmp/wsp-$SLURM_JOB_ID
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL"
tar -xf venv.tar -C "$LOCAL"
PY=$LOCAL/venv/bin/python
export HF_HOME=$PWD/hf VLLM_CACHE_ROOT=$LOCAL/vllm TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor TRITON_CACHE_DIR=$LOCAL/triton
export PATH=$LOCAL/venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0  # the same top-k, top-p sampling through PyTorch; FlashInfer would have to compile on every machine
