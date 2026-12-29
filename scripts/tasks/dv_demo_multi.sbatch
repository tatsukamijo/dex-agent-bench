#!/bin/bash
#SBATCH --job-name=dv-multi
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/dv-multi-%j.out
# dv_demo_replay.sbatch for several tasks in one job (one simulator after another): replays converted human demos with NO agent.
#   sbatch scripts/tasks/dv_demo_multi.sbatch <list file>      each line: <task> <demo numbers...>, read when the job starts
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench
LIST=${1:?list file}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export PYTHONPATH=$SIM DEXBENCH_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXBENCH_YAM_START_WAIT=900
mkdir -p "$DEXBENCH_YAM_WS_ROOT"
echo "host=$(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; cat "$LIST"
while read -r T DEMOS <&3; do
  [ -z "$T" ] && continue
  for k in $DEMOS; do
    n=$(printf %02d "$k"); G=$SIM/runs/demo_replays/$T/demo_$n; rm -rf "$G"; mkdir -p "$G"
    export DEXBENCH_DV_LAYOUT=$k DEXBENCH_YAM_REPLAY=$SIM/tasks_dexverse/$T/demos/demo_$n.steps.jsonl
    timeout 1200 $PY -m dex_agent_bench.yam_agent_trial --task-dir "$SIM/tasks_dexverse/$T" --seed 1 --demo --hand sharpa --tactile obs --out "$G" 2>&1 | grep -v -i warning | tail -4
    pkill -KILL -u "$USER" -P $$ -f 'dex_agent_bench/[y]am_server.py' 2>/dev/null
    echo "DEMO $T $k result: $(cut -c1-220 $G/result.json 2>/dev/null)"; grep -h "Traceback" -A12 $G/robot_server.log 2>/dev/null | head -30
  done
done 3< "$LIST"
echo DV_MULTI_DONE
