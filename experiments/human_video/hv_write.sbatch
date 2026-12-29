#!/bin/bash
#SBATCH --job-name=hv-write
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/hv-write-%j.out
# Human-video condition, writing step: one offline coding-agent session (no GPU, no simulator) writes hand-control code
# from retrieved human clips (experiments/human_video/hv_writer.py). Result: runs/agent_trials/rc-<task>/<tag>_writer/s1 (code in ws/human_video_skills).
#   sbatch experiments/human_video/hv_write.sbatch <task> <tag> [model=gpt-6-astra] [effort=medium] [session wall s=3600]
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm; T=${1:?task}; TAG=${2:?tag}; MODEL=${3:-gpt-6-astra}; EFFORT=${4:-medium}; WALL=${5:-3600}
cd $SIM || exit 1
export PATH=$HOME/.local/bin:$HOME/.pixi/envs/nodejs/bin:/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local}
mkdir -p "$DEXICL_YAM_WS_ROOT"; O=$SIM/runs/agent_trials/rc-$T/${TAG}_writer/s1
trap 'find "$DEXICL_YAM_WS_ROOT" "$SIM/runs/agent_trials/rc-$T/${TAG}_writer" -name auth.json -path "*home*" -delete 2>/dev/null' EXIT
code=$(curl -s -m 15 -o /dev/null -w '%{http_code}' https://api.openai.com/v1/models || true); echo "host=$(hostname) api HTTP $code"
[ "$code" != 401 ] && [ "$code" != 200 ] && { echo "FAIL the model API is not reachable from this node"; exit 1; }
/scratch/tk3817/vitra/.pixi/envs/sim/bin/python -m experiments.human_video.hv_writer --task-dir tasks_dexverse/$T --clips runs/human_prior/$T --out "$O" --model "$MODEL" --effort "$EFFORT" --timeout "$WALL"
echo "HV_WRITE_DONE $(date +%T)"
