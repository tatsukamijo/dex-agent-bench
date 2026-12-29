#!/bin/bash
#SBATCH --job-name=yam-replay
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/yam-replay-%j.out
# Replays the joint targets logged by one agent run through a fresh simulator with NO agent, to see how the task's scorer
# judges that motion (yam_server.replay). Optional diagnostic file: run inside the server (see scripts/tasks/diag_carry_stack.py).
#   sbatch scripts/tasks/yam_replay.sbatch <task folder> <run dir with steps.jsonl> <out tag> [hand=sharpa|-] [tactile=force|obs|-] [diag.py] [seed=1]
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm; RC=/projects/work/yang-lab/users/tk3817/robocurve
T=${1:?task}; SRC=$(realpath "${2:?run dir}"); TAG=${3:?tag}; HAND=${4:--}; TACT=${5:--}; DIAG=${6:-}; SEED=${7:-1}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXICL_YAM_START_WAIT=900
mkdir -p "$DEXICL_YAM_WS_ROOT"
G=$SIM/runs/agent_trials/rc-$T/$TAG/s$SEED; rm -rf "$G"; mkdir -p "$G"
export DEXICL_YAM_REPLAY=$SRC/steps.jsonl DEXICL_DIAG_OUT=$G/diag.jsonl
[ -n "$DIAG" ] && export DEXICL_YAM_REPLAY_DIAG=$(realpath "$DIAG")
a=(--task-dir "$RC/benchmark-tasks/tasks/$T" --seed "$SEED" --demo --out "$G")
[ "$HAND" != - ] && a+=(--hand "$HAND"); [ "$TACT" != - ] && a+=(--tactile "$TACT")
echo "host=$(hostname) replay of $SRC"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
timeout 1500 $PY -m dex_agent_bench.yam_agent_trial "${a[@]}" 2>&1 | grep -v -i warning | tail -6
pkill -KILL -u "$USER" -P $$ -f 'dexicl/[y]am_server.py' 2>/dev/null
echo "REPLAY result: $(cat $G/result.json 2>/dev/null | cut -c1-200)"; echo "original:      $(cat $SRC/result.json | cut -c1-200)"
grep -h "\[diag\]\|Traceback" -A3 $G/robot_server.log | head -20; wc -l $G/diag.jsonl 2>/dev/null
echo REPLAY_DONE
