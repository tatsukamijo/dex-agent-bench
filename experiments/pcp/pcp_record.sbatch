#!/bin/bash
#SBATCH --job-name=pcp-rec
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/pcp-rec-%j.out
# Records Pixel Code Policy demonstrations: replays converted human teleop demos (tasks_dexverse/<task>/demos) on our robot
# with NO agent, each from its own start layout, and saves images, measured states and commanded targets per control tick
# (pcp_record.npz, dex_agent_bench/yam_pcp.py) next to the usual run files, in runs/pcp/<task>/demos/demo_NN/.
# Two streams run side by side on the one GPU (needs MPS: submit with --comment=gpu_mps=yes).
#   sbatch --comment=gpu_mps=yes experiments/pcp/pcp_record.sbatch <task> "<demo numbers, stream A>" "<demo numbers, stream B>"
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm
T=${1:?task}; A=${2:?demos}; B=${3:-}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXICL_YAM_START_WAIT=900 DEXICL_YAM_PCP_RECORD=1
mkdir -p "$DEXICL_YAM_WS_ROOT"
echo "host=$(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -n "$B" ] && [ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && { echo "FAIL two simulators on one card need MPS: submit with --comment=gpu_mps=yes"; exit 1; }
stream() {
  for k in $1; do
    n=$(printf %02d "$k"); G=$SIM/runs/pcp/$T/demos/demo_$n; rm -rf "$G"; mkdir -p "$G"
    DEXICL_DV_LAYOUT=$k DEXICL_YAM_REPLAY=$SIM/tasks_dexverse/$T/demos/demo_$n.steps.jsonl timeout 1500 $PY -m dex_agent_bench.yam_agent_trial --task-dir "$SIM/tasks_dexverse/$T" --seed 1 --demo --hand sharpa --tactile obs --out "$G" 2>&1 | grep -v -i warning | tail -3
    echo "DEMO $k result: $(cut -c1-160 $G/result.json 2>/dev/null | tr '\n' ' ') record: $(ls -la $G/pcp_record.npz 2>/dev/null | awk '{print $5}')"; grep -h "Traceback" -A12 $G/robot_server.log 2>/dev/null | head -30
  done
}
stream "$A" & sleep 60
[ -n "$B" ] && stream "$B" &
wait
pkill -KILL -u "$USER" -P $$ -f 'dexicl/[y]am_server.py' 2>/dev/null
echo PCP_RECORD_DONE
