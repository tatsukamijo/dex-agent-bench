#!/bin/bash
#SBATCH --job-name=dv-agent
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/dv-agent-%j.out
# Safe to submit again: a layout whose run finished is skipped, an unfinished one is moved to runs/interrupted and run afresh.
# Zero-shot coding-agent trials on an imported DexVerse task (tasks_dexverse/<task>), one run per start layout, all at the
# same time on ONE GPU, one simulator each (as scripts/bench/yam_trials.sbatch in par mode: needs MPS, so submit with
# --comment=gpu_mps=yes). The agent gets the task's instruction and the robot client only: no demos, no task file.
#   sbatch --comment=gpu_mps=yes scripts/bench/dv_agent_trials.sbatch <task> "<layouts>" <tag> [sim seconds=task limit] [wall s per run=5400] [model=gpt-6-astra] [backend=codex] [tactile=force]
# Each run lands in runs/agent_trials/rc-<task>/<tag>_L<NN>/s1.
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm
T=${1:?task}; LAYOUTS=${2:?layouts}; TAG=${3:?tag}; SIMT=${4:-}; WALL=${5:-5400}; MODEL=${6:-gpt-6-astra}; BACKEND=${7:-codex}; TACT=${8:-force}
[ "$SIMT" = - ] && SIMT=""
LIMIT_S=7200; STAGGER_S=45
cd $SIM || exit 1; mkdir -p runs/slurm
LOGS=$SIM/runs/slurm/dv-agent-${SLURM_JOB_ID:-local}${DEXICL_FIXED_WALL:+-$T}; mkdir -p "$LOGS"
export PATH=$HOME/.local/bin:$HOME/.pixi/envs/nodejs/bin:/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXICL_YAM_START_WAIT=900
mkdir -p "$DEXICL_YAM_WS_ROOT"
sims() {  # the simulator processes of this job (its process tree)
  local all mine=""
  all=$(pgrep -u "$USER" -f 'dexicl/[y]am_server.py') || return 0
  for p in $all; do
    q=$p
    while [ -n "$q" ] && [ "$q" != 1 ] && [ "$q" != 0 ]; do
      [ "$q" = "$$" ] && { mine="$mine $p"; break; }
      q=$(ps -o ppid= -p "$q" 2>/dev/null | tr -d ' ')
    done
  done
  echo $mine
}
cleanup() {  # no simulator left behind, no login file left in a workspace
  for _ in $(seq 30); do
    p=$(sims); [ -z "$p" ] && break
    kill -KILL $p 2>/dev/null; sleep 2
  done
  find "$DEXICL_YAM_WS_ROOT" $SIM/runs/agent_trials/rc-$T/"$TAG"_L* \( -name auth.json -o -name .credentials.json \) -path '*home*' -delete 2>/dev/null
  return 0
}
trap cleanup EXIT
trap 'echo PREEMPTED_OR_CANCELLED; cleanup; exit 143' TERM
source $SIM/scripts/bench/run_guard.sh
echo "host=$(hostname) job=${SLURM_JOB_ID:-} task=$T layouts=$LAYOUTS tag=$TAG sim_time=${SIMT:-task limit} wall=$WALL model=$MODEL tactile=$TACT"
nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv,noheader || { echo "FAIL no GPU"; exit 1; }
command -v apptainer >/dev/null || { echo "FAIL no apptainer"; exit 1; }
code=$(curl -s -m 15 -o /dev/null -w '%{http_code}' https://api.openai.com/v1/models || true)
echo "outbound check: api.openai.com answered HTTP $code"
if [ "$BACKEND" = codex ] && [ "$code" != 401 ] && [ "$code" != 200 ]; then echo "FAIL the model API is not reachable from this node"; exit 1; fi
TODO=""
for k in $LAYOUTS; do
  if fresh "$SIM/runs/agent_trials/rc-$T/${TAG}_L$(printf %02d "$k")/s1"; then TODO="$TODO $k"; else echo "   layout $k already finished: skipped"; fi
done
LAYOUTS=$TODO; N=$(echo $LAYOUTS | wc -w)
[ "$N" -eq 0 ] && { echo "TRIALS_DONE nothing left to run"; exit 0; }
[ "$N" -gt 1 ] && [ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && { echo "FAIL several simulators on one card need MPS: submit with --comment=gpu_mps=yes"; exit 1; }
PAR_WALL=$(( LIMIT_S - N * STAGGER_S - 900 - 420 ))
[ "$PAR_WALL" -gt "$WALL" ] && PAR_WALL=$WALL
[ -n "${DEXICL_FIXED_WALL:-}" ] && PAR_WALL=$WALL      # worker mode: the session limit never shrinks; a run cut off by the job is run again
echo "== starting $N runs, $STAGGER_S s apart, $PAR_WALL s of wall-clock each  $(date +%T)"
for k in $LAYOUTS; do
  n=$(printf %02d "$k"); O=$SIM/runs/agent_trials/rc-$T/${TAG}_L$n/s1
  a=(--task-dir "$SIM/tasks_dexverse/$T" --out "$O" --seed 1 --hand sharpa --model "$MODEL" --backend "$BACKEND" --timeout "$PAR_WALL")
  [ -n "$TACT" ] && [ "$TACT" != - ] && a+=(--tactile "$TACT")
  [ -n "$SIMT" ] && a+=(--sim-time "$SIMT")
  ( DEXICL_DV_LAYOUT=$k $PY -m dex_agent_bench.yam_agent_trial "${a[@]}" 2>&1 | grep -v -i warning | tail -25; [ -d "$O" ] && echo "{\"dv_layout\": $k}" > "$O/dv_layout.json" ) > "$LOGS/L$n.log" 2>&1 &
  echo "   started layout $k  $(date +%T)"; sleep $STAGGER_S
done
while [ -n "$(jobs -rp)" ]; do
  sleep 120
  echo "   $(date +%T) running $(jobs -rp | wc -l) | gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ') | simulators $(sims | wc -w)"
done
wait; cleanup
for k in $LAYOUTS; do
  n=$(printf %02d "$k"); O=$SIM/runs/agent_trials/rc-$T/${TAG}_L$n/s1
  echo "== layout $k"; tail -20 "$LOGS/L$n.log"; echo "RESULT L$n: $(cut -c1-300 $O/result.json 2>/dev/null | tr '\n' ' ')"
done
echo "TRIALS_DONE  $(date +%T)  job time used ${SECONDS}s"
