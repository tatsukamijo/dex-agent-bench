#!/bin/bash
#SBATCH --job-name=dv-demo
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/dv-demo-%j.out
# Plays converted human teleop demos (tasks_dexverse/<task>/demos/demo_NN.steps.jsonl) on our robot with NO agent, each
# from its own start layout, one simulator after another. Video, steps and the task's score land in
# runs/demo_replays/<task>/demo_NN/.
#   sbatch scripts/tasks/dv_demo_replay.sbatch <task, e.g. dv-stack-cube> <demo numbers, e.g. "0 1 2">
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm
T=${1:?task}; DEMOS=${2:-0}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXICL_YAM_START_WAIT=900
mkdir -p "$DEXICL_YAM_WS_ROOT"
echo "host=$(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for k in $DEMOS; do
  n=$(printf %02d "$k"); G=$SIM/runs/demo_replays/$T/demo_$n; rm -rf "$G"; mkdir -p "$G"
  export DEXICL_DV_LAYOUT=$k DEXICL_YAM_REPLAY=$SIM/tasks_dexverse/$T/demos/demo_$n.steps.jsonl
  timeout 1500 $PY -m dex_agent_bench.yam_agent_trial --task-dir "$SIM/tasks_dexverse/$T" --seed 1 --demo --hand sharpa --tactile obs --out "$G" 2>&1 | grep -v -i warning | tail -4
  pkill -KILL -u "$USER" -P $$ -f 'dexicl/[y]am_server.py' 2>/dev/null
  echo "DEMO $k result: $(cut -c1-220 $G/result.json 2>/dev/null)"; grep -h "Traceback" -A4 $G/robot_server.log 2>/dev/null | head -8
done
echo DV_DEMO_DONE
