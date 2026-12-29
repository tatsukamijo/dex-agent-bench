#!/bin/bash
#SBATCH --job-name=agent-trials
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/agent-trials-%j.out
# Coding-agent trials, protocol 2 (dexicl.run_agent_trial, docs/AGENT.md): zero-shot, one fresh session per layout seed.
# CPU only (software rendering); one trial at a time. No experience server: retrieval is off unless you add --prior-port yourself.
#   sbatch scripts/mujoco/agent_trials.sbatch <task> <tag> ["<seeds>"="1"] [model=claude-opus-5-5] [backend=claude|codex] [sim_time=180] [extra run_agent_trial args...]
set -o pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm
cd $SIM || exit 1
TASK=${1:-pick}; TAG=${2:-agent}; SEEDS=${3:-1}; MODEL=${4:-claude-opus-5-5}; BACKEND=${5:-claude}; SIM_TIME=${6:-180}; shift 6 2>/dev/null || shift $#
OUT=$SIM/runs/agent_trials/$TASK/$TAG; mkdir -p "$OUT" $SIM/runs/slurm
export PATH=$HOME/.local/bin:$HOME/.pixi/envs/nodejs/bin:/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer
export DEXICL_TASK=$TASK DEXICL_PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM
export MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/scratch/tk3817/vitra/.pixi/envs/sim/share/glvnd/egl_vendor.d/50_mesa.json
echo "host=$(hostname) job=$SLURM_JOB_ID task=$TASK tag=$TAG seeds=[$SEEDS] model=$MODEL backend=$BACKEND sim_time=$SIM_TIME extra=[$*]"
for s in $SEEDS; do
  t0=$(date +%s)
  "$DEXICL_PY" -m dexicl.run_agent_trial --out "$OUT/s$s" --seed "$s" --model "$MODEL" --backend "$BACKEND" --sim-time "$SIM_TIME" "$@" 2>&1 | grep -v -i warning | tail -40
  echo "seed $s done in $(( $(date +%s) - t0 ))s"
done
echo "--- viewers:"
"$DEXICL_PY" -m dexicl.trial_viewer "$OUT"/s*/ 2>&1 | grep -v -i "warning\|EGLError\|Traceback\|File \"\|Exception ignored"
echo TRIALS_DONE
