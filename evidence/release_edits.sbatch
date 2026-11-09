#!/bin/bash
#SBATCH --job-name=wsp-release-edits
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# Writes every edit that was benchmarked or run on practice as an exact diff against the public base weights, in the
# release's own format and with the release's own scripts (make_edit_diff.py and apply_edit.py in
# evidence/release_code, unchanged), then rebuilds every edited tensor from the diff alone and checks its sha256.
# Run from the project folder: sbatch evidence/release_edits.sbatch
# Output: evidence/edits/<edit>/edit.npz, manifest.json, served.sha256; evidence/edits/INDEX.tsv.
# On Astra's edit the pipeline gives back the release's own edit.npz and manifest exactly.
set -euo pipefail
source jobs/env.sh
CODE=evidence/release_code  # make_edit_diff.py, apply_edit.py and st_numpy.py from the release, unchanged
BASE=models/base/model.safetensors-00001-of-00001.safetensors
OUT=evidence/edits
mkdir -p "$OUT"
printf "edit\tsource\ttensors\tchanged_entries\tbase_file_sha256\tserved_file_sha256\n" > "$OUT/INDEX.tsv"
BASE_SHA=$(sha256sum "$BASE" | cut -c1-64)

one() {  # <edit name> <served checkpoint folder> <folder of submitted .npy tensors>
    local name=$1 ckpt=$2 sub=$3
    local file=$ckpt/model.safetensors-00001-of-00001.safetensors
    if [ ! -f "$ckpt/done" ] || [ ! -f "$file" ] || [ -z "$(ls "$sub"/*.npy 2>/dev/null)" ]; then
        echo "skip $name: no finished checkpoint or no submitted tensors"; return
    fi
    if ! "$PY" "$CODE/make_edit_diff.py" "$BASE" "$file" "$sub" "$OUT/$name"; then
        echo "FAIL $name: the checkpoint does not match its submitted tensors"; rm -rf "$OUT/$name"; return
    fi
    "$PY" "$CODE/apply_edit.py" "$BASE" "$OUT/$name" "$LOCAL/check_$name" | tail -1
    sha256sum "$file" | cut -c1-64 > "$OUT/$name/served.sha256"
    "$PY" - "$OUT/$name/manifest.json" "$name" "$2" "$BASE_SHA" "$(cat "$OUT/$name/served.sha256")" >> "$OUT/INDEX.tsv" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
print("\t".join([sys.argv[2], sys.argv[3], str(m["changed_tensors"]), str(m["changed_entries_total"]), sys.argv[4], sys.argv[5]]))
EOF
}

for ckpt in claude_edit/checkpoints/*/; do
    name=$(basename "$ckpt")
    one "$name" "${ckpt%/}" "claude_edit/edits/$name"
done
for ckpt in auto_edit/runs/*/checkpoints/*/; do
    run=$(basename "$(dirname "$(dirname "$ckpt")")"); model=$(basename "$ckpt")
    one "auto_${run}_${model}" "${ckpt%/}" "auto_edit/runs/$run/models/$model"
done
cat "$OUT/INDEX.tsv"
# The software every run used: the packed environment's package list.
"$PY" -m pip freeze > evidence/packages.txt
"$PY" -c "import sys, torch, vllm, transformers; print(sys.version.split()[0], 'torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__)" >> evidence/packages.txt
tail -1 evidence/packages.txt
