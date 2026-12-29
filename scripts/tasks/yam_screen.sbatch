#!/bin/bash
#SBATCH --job-name=yam-screen
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=rtx6000_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/yam-screen-%j.out
# Screens candidate Robocurve tasks with NO agent, one simulator at a time (no MPS needed). For every task:
#   1. grippers: the task's own scripted demo through the robot server; it should reproduce the authors' 1.0 in this install;
#   2. Sharpa Wave hands: the server's self-test in the task's scene; the scene must load, step and give a score at reset
#      with no error from the task's scoring code looking for gripper parts.
#   sbatch scripts/tasks/yam_screen.sbatch <list> [seed=1]
# List lines: <task folder> [file that holds the demo=task.py] [wrap]. The hand run always loads task.py.
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm; RC=/projects/work/yang-lab/users/tk3817/robocurve
LIST=$(realpath "${1:?task list}"); SEED=${2:-1}
cd $SIM || exit 1; mkdir -p runs/slurm
export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXICL_YAM_START_WAIT=900
mkdir -p "$DEXICL_YAM_WS_ROOT"
sims() {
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
cleanup() { for _ in $(seq 30); do p=$(sims); [ -z "$p" ] && break; kill -KILL $p 2>/dev/null; sleep 2; done; return 0; }
trap cleanup EXIT
echo "host=$(hostname) job=${SLURM_JOB_ID:-} list=$LIST"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "SCREEN_FAIL no GPU"; exit 1; }
report() {  # <label> <task> <out>
  $PY - "$1" "$2" "$3" <<'PY'
import json, os, re, sys
lab, task, g = sys.argv[1:4]
log = open(g + "/robot_server.log", errors="replace").read() if os.path.exists(g + "/robot_server.log") else ""
err = sorted(set(re.findall(r"^(\w*(?:Error|Exception)[^\n]{0,160})", log, re.M)))[:4]
tb = log.count("Traceback (most recent call last)")
if not os.path.exists(g + "/result.json"):
    print(f"SCREEN {lab} {task}: NO RESULT; ready {'ROBOT ready' in log}; tracebacks {tb}; errors {err}"); sys.exit()
r = json.load(open(g + "/result.json")); t = json.load(open(g + "/trial.json")) if os.path.exists(g + "/trial.json") else {}
st = json.load(open(g + "/selftest.json")) if os.path.exists(g + "/selftest.json") else None
extra = f"; self-test: link error {st.get('worst_body_error_m')} m, missing bodies {st.get('missing_bodies')}, score at reset {st.get('score_at_reset')}, scores {[st[k]['score'] for k in ('ready', 'pose', 'fist', 'back') if k in st]}" if st else ""
print(f"SCREEN {lab} {task}: score {r.get('score')} success {r.get('success')} reason {r.get('reason')} sim {r.get('sim_time')} s wall {t.get('wall_s')} s"
      + (f" demo error: {t['demo_error']}" if t.get("demo_error") else "") + extra + f"; tracebacks {tb}; errors {err}")
PY
}
while read -r T DF W || [ -n "${T:-}" ]; do
  [ -z "${T:-}" ] && continue
  DF=${DF:-task.py}; W=${W:-}
  if [ $(( 7200 - SECONDS )) -lt 660 ]; then echo "SCREEN skipped $T: no time left"; T=""; continue; fi
  a=(--task-dir "$RC/benchmark-tasks/tasks/$T" --seed "$SEED" --demo); [ "$W" = wrap ] && a+=(--wrap)
  G=$SIM/runs/agent_trials/rc-$T/screen_grip_demo/s$SEED; rm -rf "$G"
  echo "== $T grippers, demo from $DF  $(date +%T) (job time used ${SECONDS}s)"
  timeout 900 $PY -m dex_agent_bench.yam_agent_trial "${a[@]}" --task-file "$DF" --out "$G" 2>&1 | grep -v -i warning | tail -4; cleanup
  report grip "$T" "$G"
  H=$SIM/runs/agent_trials/rc-$T/screen_sharpa_demo/s$SEED; rm -rf "$H"
  echo "== $T hands, self-test  $(date +%T) (job time used ${SECONDS}s)"
  timeout 900 $PY -m dex_agent_bench.yam_agent_trial "${a[@]}" --task-file task.py --hand sharpa --out "$H" 2>&1 | grep -v -i warning | tail -4; cleanup
  report hand "$T" "$H"
  T=""
done < "$LIST"
echo "SCREEN_DONE job time used ${SECONDS}s"
