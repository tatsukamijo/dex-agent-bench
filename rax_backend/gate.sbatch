#!/bin/bash
#SBATCH --job-name=rax-gate
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/rax-gate-%j.out
# Compute-node checks before any RAX session: the two sandboxes, the deployment, and one episode with no agent.
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; RAX=$SIM/third_party/rax; RAX_HOME=/scratch/tk3817/sim/rax
export PATH=$RAX_HOME/tools/codex/bin:$RAX_HOME/tools/env/bin:$PATH
cd "$RAX" || exit 1; PY=$RAX/runtime/envs/host/bin/python
if [ "${GATE_NO_GPU:-0}" = 1 ]; then  # sandbox checks only, on a CPU node: a stand-in GPU listing so the session can be configured
    mkdir -p $RAX_HOME/gate-stub; printf '#!/bin/bash\ncase "$*" in *-L*) echo "GPU 0: stub (UUID: GPU-00000000-0000-0000-0000-000000000000)";; *index,uuid*) echo "0, GPU-00000000-0000-0000-0000-000000000000";; *) echo "0, stub, 0, 1 MiB";; esac\n' > $RAX_HOME/gate-stub/nvidia-smi
    chmod +x $RAX_HOME/gate-stub/nvidia-smi; export PATH=$RAX_HOME/gate-stub:$PATH
fi
echo "== host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "== 1 bubblewrap"; bwrap --ro-bind / / --unshare-all --die-with-parent true && echo BWRAP_OK || echo BWRAP_FAIL
echo "== 2 doctor"; bash scripts/doctor.sh 2>&1 | tail -25
echo "== 3 deployment (no model, no episode)"
CONFIG=$("$PY" scripts/configure_auto_research.py --benchmark yam --task ${1:-dv_pour_can} --sim-gpu 0 --episodes 8 --observation-profile rgbd \
    --external-perception off --agent-cli codex --agent-effort xhigh --task-rules public 2>$RAX_HOME/gate-configure.err) || { cat $RAX_HOME/gate-configure.err; exit 2; }
S=$(dirname "$CONFIG"); echo "session=$S"
bash scripts/start_auto_research_agent.sh --config "$CONFIG" --provider-home $RAX_HOME/provider --profile chatgpt --prepare-only 2>&1 | tail -15
ls "$S" "$S/agent-workspace" "$S/agent-workspace/.agents/skills" 2>&1 | head -60
echo "== 4 Codex sandbox with the session's own profile"
export CODEX_HOME=$S/codex-home
t() { local want=$1; shift; if (cd "$S/agent-workspace" && codex sandbox -- "$@") >/dev/null 2>$RAX_HOME/gate-sb.err; then got=allowed; else got=denied; fi; echo "  $([ $got = $want ] && echo ok || echo WRONG) $got (want $want): $*"; [ $got = $want ] || head -3 $RAX_HOME/gate-sb.err; }
t allowed ls "$S/agent-workspace"
t allowed $RAX_HOME/runtime/envs/host/bin/python -c "import numpy, scipy, cv2; print(1)"
t allowed touch "$S/agent-workspace/output/.gate"
t denied cat $SIM/tasks_dexverse/dv-pour-can/task.py
t denied ls $SIM/runs/agent_trials
t denied ls $SIM/third_party/rax/services
t denied cat $HOME/.codex/auth.json
t denied ls $HOME
t denied ls /projects/work/yang-lab/users/tk3817
t denied ls /scratch/tk3817/vitra
t denied ls $RAX_HOME/runtime/auto-research
t denied touch $RAX_HOME/tools/.gate
t denied curl -s -m 8 -o /dev/null https://example.com
unset CODEX_HOME
[ "${GATE_NO_GPU:-0}" = 1 ] && { echo GATE_DONE; exit 0; }
echo "== 5 one episode, no agent"
PYTHONPATH=. timeout 1500 "$PY" $SIM/rax_backend/smoke_episode.py "$CONFIG" 0 2>&1 | grep -v -i "warning" | tail -40
find "$S" -maxdepth 4 -name "*.mp4" -o -maxdepth 4 -name "result.json" -o -maxdepth 4 -name "operator_state.json" | head; find "$S" -name "*.log" -size +0 | head -5
echo GATE_DONE
