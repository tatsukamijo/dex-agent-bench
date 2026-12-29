#!/bin/bash
#SBATCH --job-name=gv-frames
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant_prem
#SBATCH --comment=preemption=yes
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/gv-frames-%j.out
# Start frames for video generation: the task's scene per layout, robot hidden, head camera at 1280x720.
#   sbatch experiments/genvid/frames.sbatch <task> "<layouts>"   ->  runs/genvid/<task>/frames/L<NN>/{frame.png, scene.json}
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; T=${1:?task}; LAYOUTS=${2:?layouts}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export PYTHONPATH=$SIM DEXBENCH_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXBENCH_YAM_START_WAIT=900
export DEXBENCH_YAM_RENDER_HW=720x1280 DEXBENCH_YAM_REPLAY_DIAG=$SIM/experiments/genvid/frame_hook.py
mkdir -p "$DEXBENCH_YAM_WS_ROOT"; HOLD=$DEXBENCH_YAM_WS_ROOT/hold.steps.jsonl
python3 -c "import json; print(json.dumps({'cmd': [float('nan')] * 56, 'ticks': 20}))" > $HOLD
for k in $LAYOUTS; do
  n=$(printf %02d "$k"); O=$SIM/runs/genvid/$T/frames/L$n; G=$DEXBENCH_YAM_WS_ROOT/run_$n; rm -rf "$G" "$O"; mkdir -p "$G" "$O"
  export DEXBENCH_DV_LAYOUT=$k DEXBENCH_YAM_REPLAY=$HOLD GENVID_OUT=$O
  timeout 600 $PY -m dex_agent_bench.yam_agent_trial --task-dir "$SIM/tasks_dexverse/$T" --seed 1 --demo --hand sharpa --tactile obs --out "$G" 2>&1 | grep -v -i warning | tail -2
  pkill -KILL -u "$USER" -P $$ -f 'dex_agent_bench/[y]am_server.py' 2>/dev/null
  echo "FRAME L$n: $(ls $O | tr '\n' ' ')"; grep -h "GENVID\|Traceback" -A6 $G/robot_server.log 2>/dev/null | head -20
done
echo GV_FRAMES_DONE
