#!/bin/bash
#SBATCH --job-name=pcp-eval
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/pcp-eval-%j.out
# Pixel Code Policy, evaluation: runs a written policy (a folder with policy.py and manifest.json) with NO agent on the
# listed start layouts of an imported DexVerse task, one simulator after another (yam_server.policy, dex_agent_bench/yam_pcp.py).
#   sbatch experiments/pcp/pcp_eval.sbatch <task> <policy folder> <tag> "<layouts>" [label] [json: {"demonstrations": ..., "writer": ...}, shown on the dashboard]
# Each run lands in runs/agent_trials/rc-<task>/<tag>_L<NN>/s1 (the usual run files plus policy_run.json, policy_log.jsonl).
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench
T=${1:?task}; BUNDLE=$(realpath "${2:?policy folder}"); TAG=${3:?tag}; LAYOUTS=${4:?layouts}; LABEL=${5:-pixel code policy}; SOURCE=${6:-}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export PYTHONPATH=$SIM DEXBENCH_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXBENCH_YAM_START_WAIT=900
[ -n "$SOURCE" ] && export DEXBENCH_YAM_POLICY_SOURCE="$SOURCE"
export DEXBENCH_YAM_POLICY=$BUNDLE DEXBENCH_YAM_POLICY_CONFIG=$SIM/experiments/pcp/task_config_$T.json DEXBENCH_YAM_POLICY_LABEL="$LABEL"
export DEXBENCH_YAM_POLICY_RUNTIME=/projects/work/yang-lab/users/tk3817/sim/pcp/PixelCodePolicy/claude_exploration_setup/common
mkdir -p "$DEXBENCH_YAM_WS_ROOT"
echo "host=$(hostname) task=$T policy=$BUNDLE tag=$TAG layouts=[$LAYOUTS]"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for k in $LAYOUTS; do
  n=$(printf %02d "$k"); G=$SIM/runs/agent_trials/rc-$T/${TAG}_L$n/s1; rm -rf "$G"; mkdir -p "$G"
  DEXBENCH_DV_LAYOUT=$k timeout 1500 $PY -m dex_agent_bench.yam_agent_trial --task-dir "$SIM/tasks_dexverse/$T" --seed 1 --demo --hand sharpa --out "$G" 2>&1 | grep -v -i warning | tail -3
  pkill -KILL -u "$USER" -P $$ -f 'dex_agent_bench/[y]am_server.py' 2>/dev/null
  echo "{\"dv_layout\": $k}" > "$G/dv_layout.json"
  echo "POLICY L$n result: $(cut -c1-160 $G/result.json 2>/dev/null | tr '\n' ' ') | $(tr '\n' ' ' < $G/policy_run.json 2>/dev/null | cut -c1-260)"; grep -h "Traceback" -A12 $G/robot_server.log 2>/dev/null | head -30
done
echo PCP_EVAL_DONE
