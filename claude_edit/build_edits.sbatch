#!/bin/bash
#SBATCH --job-name=wsp-build
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=claude_edit/logs/%x-%j.out
# Usage: sbatch claude_edit/build_edits.sbatch <exit|stack|alone|clock|wait|const|tail|arms>
#        sbatch claude_edit/build_edits.sbatch run <script.py> [arguments]
# Builds one family of edits on the CPU. run starts any other script of this folder the same way
# (the detectors, clock.py fit, kernel_stats.py).
set -euo pipefail
PY=${PY:-venv/bin/python}
cd claude_edit
case "$1" in
  exit)
    $PY design.py exit c3_t50 16 0.5 -4
    $PY design.py exit c3_t75 16 0.75 -4
    # the same two neurons on Astra's model: copy them, then write Astra's layers 15 and 19 beside them
    mkdir -p edits/astra_c3_t75
    cp edits/c3_t75/*.npy edits/astra_c3_t75/
    $PY ../upstream/apply_edit.py ../models/base/model.safetensors-00001-of-00001.safetensors ../upstream/edit_p50c edits/astra_c3_t75
    ls edits/astra_c3_t75 | cut -c1-80 ;;
  stack)
    $PY design.py stack s2_t50 16 0.5 -4
    $PY design.py stack s2_t30 16 0.3 -4 ;;
  alone)
    $PY detector_base.py | tail -20 | cut -c1-140
    DETECTOR=detector_base.npz ALONE=1 $PY design.py stack c6_alone 16 0.5 -4
    $PY design.py stack s2_exit_only 16 0.5 0 ;;
  clock)
    for t in 8000 12000; do
      n=s_clock$((t/1000))k
      CLOCK_TOKENS=$t $PY design.py exit $n 16 0.75 -4
      cp edits/astra_c3_t75/*layers.15*.npy edits/astra_c3_t75/*layers.19*.npy edits/$n/
      ls edits/$n | wc -l
    done ;;
  wait|const|tail|arms)
    $PY design.py "$1" ;;
  run)
    shift
    $PY "$@" ;;
  *)
    echo "unknown family: $1" >&2
    exit 1 ;;
esac
