#!/usr/bin/env bash
# Post-sweep analysis for the microwave task: aggregate, stage-score every trial, write docs/RESULTS_MICROWAVE.md,
# build the HTML transcript index and render one video per trial.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl DEXICL_TASK=microwave
EXP=${1:-runs/mw_main}
.venv/bin/python -c "from dexicl.run_sweep import aggregate; aggregate('$EXP')"
.venv/bin/python -m dexicl.mw_stages $EXP/k*/s*/ 2>&1 | grep -v -E 'Exception ignored|Traceback|File "|EGLError|glCheckError|^\s*$' || true
.venv/bin/python -m dexicl.report "$EXP" | head -20
.venv/bin/python -m dexicl.viewer "$EXP" || true
mkdir -p runs/videos_microwave
for d in $EXP/k*/s*/; do
  n=$(basename "$(dirname "$d")")_$(basename "$d")
  [ -f "runs/videos_microwave/${n}.mp4" ] || .venv/bin/python -m dexicl.video trial "$d" "runs/videos_microwave/${n}.mp4" 2>&1 | grep -v -E 'Exception ignored|Traceback|File "|EGLError|glCheckError|^\s*$' || true
done
ls -la runs/videos_microwave/
