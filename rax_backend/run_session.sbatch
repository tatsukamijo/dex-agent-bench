#!/bin/bash
#SBATCH --job-name=rax-yam
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@420
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/rax-yam-%j.out
# One RAX session (third_party/rax, its own harness and agent instructions) on dex-agent-bench's robot: the agent explores
# <episodes> layouts through the harness's robot tools, submits a program, and the harness runs that program alone on
# the task's held-out layouts. One simulator at a time on one GPU.
#   sbatch rax_backend/run_session.sbatch new <task> [episodes=8] [effort=xhigh] [profile=rgbd]
#   sbatch rax_backend/run_session.sbatch resume <session dir>       # continue a stopped session (done automatically when
#                                                                    # the 2 h limit or a preemption stops the job)
#   sbatch rax_backend/run_session.sbatch check <task>               # deployment and sandbox check: no model, no episode
# The session directory is printed at the top of the log; rax_backend/to_dashboard.py turns it into dashboard runs.
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; RAX=$SIM/third_party/rax; RAX_HOME=${RAX_HOME:-/scratch/tk3817/sim/rax}
MODE=${1:?new|resume|check}; shift
export PATH=$RAX_HOME/tools/codex/bin:$RAX_HOME/tools/env/bin:$PATH
PROVIDER=$RAX_HOME/provider; PROFILE=chatgpt
cd "$RAX" || exit 1
PY=$RAX/runtime/envs/host/bin/python
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} mode=$MODE args=[$*] codex=$(codex --version 2>&1 | tail -1) bwrap=$(bwrap --version 2>&1 | tail -1)"
case $MODE in
  new|check)
    TASK=${1:?task}; EPISODES=${2:-8}; EFFORT=${3:-xhigh}; PROFILE_OBS=${4:-rgbd}
    CONFIG=$("$PY" scripts/configure_auto_research.py --benchmark yam --task "$TASK" --sim-gpu 0 --episodes "$EPISODES" \
        --observation-profile "$PROFILE_OBS" --external-perception off --agent-cli codex --agent-effort "$EFFORT" \
        --task-rules public 2>/dev/null) || { echo "configure failed"; exit 2; }
    EXTRA=(--non-interactive); [ "$MODE" = check ] && EXTRA=(--prepare-only) ;;
  resume)
    CONFIG=${1:?session dir}/operator-input.json; EXTRA=(--non-interactive --resume) ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
echo "session=$(dirname "$CONFIG")"
bash scripts/start_auto_research_agent.sh --config "$CONFIG" --provider-home "$PROVIDER" --profile "$PROFILE" "${EXTRA[@]}" &
PID=$!
STOPPED=0
trap 'STOPPED=1; echo "stop signal (time limit or preemption): stopping the session"; kill -TERM $PID' TERM
wait $PID; RC=$?
[ $RC -gt 128 ] && { wait $PID; RC=$?; }
S=$(dirname "$CONFIG")
echo "launcher exit=$RC"; cat "$S/agent-lifecycle.json" 2>/dev/null; echo
# A session the job stopped continues in a new job on the same partition; one that ended by itself does not.
LINK=${RAX_LINK:-1}
if [ $STOPPED = 1 ] && [ "$MODE" != check ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    if [ "$LINK" -lt "${RAX_MAX_LINKS:-16}" ]; then
        COMMENT=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Comment=\(.*\)$/\1/p' | head -1)
        sbatch --partition="$SLURM_JOB_PARTITION" --account="$SLURM_JOB_ACCOUNT" ${COMMENT:+--comment="$COMMENT"} \
            ${RAX_NODE:+-w "$RAX_NODE"} --export=ALL,RAX_LINK=$((LINK + 1)) "$SIM/rax_backend/run_session.sbatch" resume "$S"
    else
        echo "not resubmitted: $LINK jobs used (resume with: sbatch rax_backend/run_session.sbatch resume $S)"
    fi
fi
echo SESSION_DONE
