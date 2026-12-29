#!/bin/bash
#SBATCH --job-name=pcp-write
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/pcp-write-%j.out
# Pixel Code Policy, writing step: one offline coding-agent session (no GPU, no simulator) that writes a policy from
# demonstrations (experiments/pcp/pcp_writer.py).
#   sbatch experiments/pcp/pcp_write.sbatch <task> <tag> "<training demo numbers>" [model=gpt-6-astra] [effort=xhigh] [session wall s=18000]
# Builds runs/pcp/<task>/<tag>/train.zarr from the successful recordings among runs/pcp/<task>/demos/demo_NN, then runs
# the session into runs/agent_trials/rc-<task>/<tag>_writer/s1 (the policy: its ws/candidate_1).
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm; PCPD=/projects/work/yang-lab/users/tk3817/sim/pcp
T=${1:?task}; TAG=${2:?tag}; TRAIN=${3:?training demos}; MODEL=${4:-gpt-6-astra}; EFFORT=${5:-xhigh}; WALL=${6:-18000}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:$HOME/.pixi/envs/nodejs/bin:/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local}
mkdir -p "$DEXICL_YAM_WS_ROOT"
O=$SIM/runs/pcp/$T/$TAG; mkdir -p "$O"
trap 'find "$DEXICL_YAM_WS_ROOT" "$O" "$SIM/runs/agent_trials/rc-$T/${TAG}_writer" -name auth.json -path "*home*" -delete 2>/dev/null' EXIT
code=$(curl -s -m 15 -o /dev/null -w '%{http_code}' https://api.openai.com/v1/models || true)
echo "host=$(hostname) task=$T tag=$TAG train=[$TRAIN] model=$MODEL effort=$EFFORT wall=$WALL | api.openai.com HTTP $code"
[ "$code" != 401 ] && [ "$code" != 200 ] && { echo "FAIL the model API is not reachable from this node"; exit 1; }
RUNS=""; for k in $TRAIN; do RUNS="$RUNS $SIM/runs/pcp/$T/demos/demo_$(printf %02d "$k")"; done
rm -rf "$O/train.zarr"
apptainer exec --contain --bind $SIM:$SIM --bind $PCPD/deps311:/deps:ro --env PYTHONPATH=/deps /scratch/tk3817/sim/containers/python311.sif python3 $SIM/experiments/pcp/build_dataset.py "$O/train.zarr" $RUNS | tee "$O/dataset.json" || { echo "FAIL dataset"; exit 1; }
apptainer exec --contain --bind $SIM:$SIM --bind $PCPD:$PCPD:ro --env PYTHONPATH=/deps:$PCPD/PixelCodePolicy/claude_exploration_setup/common --bind $PCPD/deps311:/deps:ro /scratch/tk3817/sim/containers/python311.sif python3 -c "
from pixel_policy.demonstrations import iter_episodes
for e in iter_episodes('$O/train.zarr'): print(e.id, len(e.rgb), e.actions.shape, e.states.shape, list(e.rgb_views))" || { echo "FAIL the authors' reader does not accept the dataset"; exit 1; }
$PY -m experiments.pcp.pcp_writer --demos "$O/train.zarr" --config "$SIM/experiments/pcp/task_config_$T.json" --out "$SIM/runs/agent_trials/rc-$T/${TAG}_writer/s1" --task "rc-$T" --model "$MODEL" --effort "$EFFORT" --timeout "$WALL"
echo "PCP_WRITE_DONE $(date +%T) job time used ${SECONDS}s"
