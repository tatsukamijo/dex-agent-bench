#!/bin/bash
#SBATCH --job-name=bench-pool
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant_prem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/tk3817/sim/dex_icl_vlm/runs/slurm/bench-pool-%j.out
# One GPU for up to two hours, kept full: up to MAX simulators at once, the next run starting as soon as one ends.
# Needs MPS.   sbatch --comment="preemption=yes;gpu_mps=yes" scripts/bench/bench_pool.sbatch <queue name> [MAX=7] [seconds a run needs=2400]
# Queue: runs/queue/<name>/{todo,claimed,done,failed}/<item>, one RUN per item (scripts/bench/bench_enqueue_runs.sh):
#   dv <task> <layout> <tag> <sim seconds> <model> <backend>
#   rc <task> <task file> <wrap|-> <tag> <model> <backend>
#   rp <task> <run folder to replay> <tag> [diagnostic file]      no agent: that run's logged motion through the scorer
# Every session keeps its full wall-clock limit. A run starts only while <seconds a run needs> are left; one the job's
# end cuts off goes back as full-<item>; one cut off twice is only taken by a job in its first 15 minutes. Robocurve runs wait for this
# job's start-up check (force test in the bench-vise scene), which runs next to the first DexVerse runs.
set -uo pipefail
SIM=/scratch/tk3817/sim/dex_icl_vlm; RC=/projects/work/yang-lab/users/tk3817/robocurve
Q=$SIM/runs/queue/${1:?queue name}; MAX=${2:-7}; NEED=${3:-2400}; LIMIT=7200; WALL=5400; STAGGER=45; FREE_MIB=7500
cd $SIM || exit 1; mkdir -p "$Q"/{todo,claimed,done,failed} runs/slurm
ME=${SLURM_JOB_ID:-local$$}; LOGS=$SIM/runs/slurm/bench-pool-$ME; mkdir -p "$LOGS"
export PATH=$HOME/.local/bin:$HOME/.pixi/envs/nodejs/bin:/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$SIM DEXICL_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/$ME DEXICL_YAM_START_WAIT=900
mkdir -p "$DEXICL_YAM_WS_ROOT"
source $SIM/scripts/bench/run_guard.sh
echo "host=$(hostname) job=$ME queue=$Q max=$MAX need=${NEED}s  $(date +%T)"
nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv,noheader || { echo "FAIL no GPU"; exit 1; }
[ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && [ "$MAX" -gt 1 ] && { echo "FAIL several simulators on one card need MPS: submit with gpu_mps=yes"; exit 1; }
live=" $(squeue -u "$USER" -h -o %i 2>/dev/null | tr '\n' ' ') "
for f in "$Q"/claimed/*; do                                   # runs of jobs that are gone
  [ -e "$f" ] || continue
  j=${f##*.}; n=$(basename "${f%.*}")
  [[ "$live" == *" $j "* ]] || { mv "$f" "$Q/todo/full-${n#full-}" 2>/dev/null && echo "   back in the queue: $n (job $j is gone)"; }
done
out_of() {  # <item file> -> run folder
  local k a b c d rest; read -r k a b c d rest < "$1"
  if [ "$k" = dv ]; then echo "$SIM/runs/agent_trials/rc-$a/${c}_L$(printf %02d "$b")/s1"
  elif [ "$k" = rp ]; then echo "$SIM/runs/agent_trials/rc-$a/$c/s1"; else echo "$SIM/runs/agent_trials/rc-$a/$d/s1"; fi
}
ok() { { [ -f "$1/trial.json" ] || [ -f "$1/replay_of.txt" ]; } && [ -s "$1/result.json" ] && grep -q "ROBOT ready" "$1/robot_server.log" 2>/dev/null; }
start() {  # <item name>: claimed already
  local I=$Q/claimed/$1.$ME O k a b c d e f; O=$(out_of "$I"); read -r k a b c d e f < "$I"
  if [ "$k" = rp ]; then
    rm -rf "$O"; mkdir -p "$O"; echo "$b" > "$O/replay_of.txt"
    ( export DEXICL_YAM_REPLAY=$(realpath "$b")/steps.jsonl DEXICL_DIAG_OUT=$O/diag.jsonl; [ -n "$d" ] && export DEXICL_YAM_REPLAY_DIAG=$(realpath "$d")
      timeout 1500 $PY -m dex_agent_bench.yam_agent_trial --task-dir "$RC/benchmark-tasks/tasks/$a" --seed 1 --demo --out "$O" --hand sharpa --tactile force 2>&1 | grep -v -i warning | tail -8 ) > "$LOGS/$1.log" 2>&1 &
    PID[$1]=$!; echo "   started $1  $(date +%T)  running $(( ${#PID[@]} ))"; return 0
  fi
  if ! fresh "$O"; then mv "$I" "$Q/done/${1#full-}"; echo "   $1 already finished"; return 1; fi
  if [ "$k" = dv ]; then
    ( DEXICL_DV_LAYOUT=$b $PY -m dex_agent_bench.yam_agent_trial --task-dir "$SIM/tasks_dexverse/$a" --out "$O" --seed 1 --hand sharpa --model "$e" --backend "$f" --timeout $WALL --tactile force --sim-time "$d" 2>&1 | grep -v -i warning | tail -25
      [ -d "$O" ] && echo "{\"dv_layout\": $b}" > "$O/dv_layout.json" ) > "$LOGS/$1.log" 2>&1 &
  else
    local w=(); [ "$c" = wrap ] && w=(--wrap)
    ( $PY -m dex_agent_bench.yam_agent_trial --task-dir "$RC/benchmark-tasks/tasks/$a" --task-file "$b" --out "$O" --seed 1 "${w[@]}" --hand sharpa --tactile force --model "$e" --backend "$f" --timeout $WALL $DEPTH_ARG 2>&1 | grep -v -i warning | tail -25 ) > "$LOGS/$1.log" 2>&1 &
  fi
  PID[$1]=$!; echo "   started $1  $(date +%T)  running $(( ${#PID[@]} ))"
}
finish() {  # <item name> <cut off: 0|1>
  local I=$Q/claimed/$1.$ME n=${1#full-} O; O=$(out_of "$I")
  if ok "$O"; then mv "$I" "$Q/done/$n"; DONE=$((DONE + 1)); echo "   finished $1: $(tr '\n' ' ' < "$O/result.json" 2>/dev/null | cut -c1-110)  $(date +%T)"
  elif [ "$2" = 1 ]; then echo $(( $(cat "$Q/failed/.$n.cuts" 2>/dev/null || echo 0) + 1 )) > "$Q/failed/.$n.cuts"; mv "$I" "$Q/todo/full-$n"; echo "   $1 cut off by the end of the job: back in the queue"
  else
    local t=$(( $(cat "$Q/failed/.$n.tries" 2>/dev/null || echo 0) + 1 )); echo $t > "$Q/failed/.$n.tries"
    if [ "$t" -ge 3 ]; then mv "$I" "$Q/failed/$n"; echo "   $1 left unfinished three times: set aside in failed/"; else mv "$I" "$Q/todo/full-$n"; echo "   $1 unfinished (try $t): back in the queue; log tail: $(tail -3 "$LOGS/$1.log" | tr '\n' ' ' | cut -c1-200)"; fi
  fi
}
desc() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do desc "$c"; echo "$c"; done; }   # every descendant, deepest first
tidy() {  # nothing of this job left running, no login file left behind
  local all; all=$(desc $$); [ -n "$all" ] && kill -KILL $all 2>/dev/null
  find "$DEXICL_YAM_WS_ROOT" \( -name auth.json -o -name .credentials.json \) -delete 2>/dev/null
  for n in "${!PID[@]}"; do [ -e "$Q/claimed/$n.$ME" ] && find "$(out_of "$Q/claimed/$n.$ME")" \( -name auth.json -o -name .credentials.json \) -delete 2>/dev/null; done
  return 0
}
answers() {  # <item file>: true unless its model is one we serve ourselves (runs/serve) and that server is not answering
  local m; m=$(tr ' ' '\n' < "$1" | grep -m1 '^qwen4-'); [ -z "$m" ] && return 0
  [ -f "runs/serve/$m.json" ] && python3 -I -c 'import json,sys,urllib.request as u; e=json.load(open(sys.argv[1])); u.urlopen(u.Request(e["base_url"]+"/v1/models",headers={"Authorization":"Bearer "+e["key"]}),timeout=10)' "runs/serve/$m.json" 2>/dev/null
}
declare -A PID=(); DONE=0; GATE=wait; DEPTH_ARG=""; GATE_PID=""; LAST=-999
stop() { echo "PREEMPTED_OR_CANCELLED  $(date +%T)"; tidy; for n in "${!PID[@]}"; do finish "$n" 1; done; exit 143; }
trap stop TERM
trap tidy EXIT
source $SIM/scripts/bench/usage_guard.sh; usage_guard 5 0
if ls "$Q"/todo 2>/dev/null | grep -q -E '^(full-)?rc'; then
  ( DEXICL_GATE_ROOT=$SIM/runs/gates/$ME bash scripts/bench/yam_trials.sbatch scripts/bench/task_lists/new3.txt gate gpt-6-astra codex 1 $WALL bench-vise par sharpa gateonly force ) > "$LOGS/gate.log" 2>&1 &
  GATE_PID=$!; echo "   start-up check for Robocurve runs started  $(date +%T)"
else GATE=none; fi
while :; do
  for n in "${!PID[@]}"; do kill -0 "${PID[$n]}" 2>/dev/null || { wait "${PID[$n]}" 2>/dev/null; unset "PID[$n]"; finish "$n" 0; }; done
  if [ "$GATE" = wait ] && ! kill -0 "$GATE_PID" 2>/dev/null; then
    if grep -q "^GATE_OK" "$LOGS/gate.log"; then GATE=ok; grep -q "GATE_OK depth=no" "$LOGS/gate.log" && DEPTH_ARG="--no-depth"; echo "   $(grep '^GATE_OK' "$LOGS/gate.log" | cut -c1-80)"
    else GATE=fail; echo "   start-up check FAILED: Robocurve runs are left in the queue. $(grep -E 'GATE_FAIL' "$LOGS/gate.log" | head -2 | tr '\n' ' ' | cut -c1-200)"; fi
  fi
  left=$(( LIMIT - SECONDS - 150 ))
  pick=""
  if [ "$left" -lt 60 ] && [ "${#PID[@]}" -gt 0 ]; then echo "== out of time with ${#PID[@]} running  $(date +%T)"; tidy; for n in "${!PID[@]}"; do finish "$n" 1; done; PID=(); break; fi
  nrun=$(( ${#PID[@]} + $([ "$GATE" = wait ] && echo 1 || echo 0) ))
  if [ "$nrun" -lt "$MAX" ] && [ $(( SECONDS - LAST )) -ge "$STAGGER" ]; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ "${free:-0}" -ge "$FREE_MIB" ]; then
      for f in $(ls "$Q/todo" 2>/dev/null | sort); do
        [ "$left" -lt "$NEED" ] && continue
        [ "$SECONDS" -gt 900 ] && [ "$(cat "$Q/failed/.${f#full-}.cuts" 2>/dev/null || echo 0)" -ge 2 ] && continue
        case ${f#full-} in rc*) [ "$GATE" = ok ] || continue;; esac
        answers "$Q/todo/$f" || { echo "   $(date +%T) the model server does not answer: nothing new is started"; LAST=$SECONDS; NOSRV=${NOSRV:-$SECONDS}; break; }
        NOSRV=""; mv "$Q/todo/$f" "$Q/claimed/$f.$ME" 2>/dev/null && { pick=$f; break; }
      done
    fi
    [ -n "$pick" ] && { LAST=$SECONDS; start "$pick"; }
  fi
  [ "${#PID[@]}" -eq 0 ] && [ "$GATE" != wait ] && [ -z "${pick:-}" ] && [ $(( SECONDS - LAST )) -ge "$STAGGER" ] && break
  [ "${#PID[@]}" -eq 0 ] && [ -n "${NOSRV:-}" ] && [ $(( SECONDS - NOSRV )) -gt 1200 ] && { echo "   no model server for 20 minutes: the card is given back"; break; }
  [ $(( SECONDS % 120 )) -lt 10 ] && echo "   $(date +%T) running ${#PID[@]} | gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ')| done $DONE | todo $(ls "$Q/todo" | wc -l)"
  sleep 10
done
echo "POOL_DONE runs finished: $DONE, still in the queue: $(ls "$Q/todo" | wc -l)  $(date +%T)  job time used ${SECONDS}s"
