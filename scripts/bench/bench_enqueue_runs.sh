#!/bin/bash
# Fills a pool queue (scripts/bench/bench_pool.sbatch) with one model's full pass, one item per run. Runs that exist are skipped.
#   scripts/bench/bench_enqueue_runs.sh <queue name> <model> <tag> [backend=codex] [only: dv|rc|<task name>|-] [Robocurve repeats=5]
# Robocurve repeat k > 1 goes to the folder of tag <tag>_r<k>.
set -euo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; Q=$SIM/runs/queue/${1:?queue name}; MODEL=${2:?model}; TAG=${3:?tag}; BACKEND=${4:-codex}; ONLY=${5:-}; REP=${6:-5}; [ "$ONLY" = - ] && ONLY=""
mkdir -p "$Q"/{todo,claimed,done,failed}; n=0
held() { [ -n "$(ls "$Q/claimed/$1".* "$Q/claimed/full-$1".* "$Q/todo/full-$1" 2>/dev/null)" ]; }   # in progress or waiting again
for t in dv-stack-cube dv-insert-pen dv-open-faucet dv-hammer-strike dv-pour-can dv-push-t dv-grasp-bleach; do
  [ -n "$ONLY" ] && [ "$ONLY" != dv ] && [ "$ONLY" != "$t" ] && continue
  for k in 3 7 11 15 19; do
    L=$(printf %02d $k); [ -f "$SIM/runs/agent_trials/rc-$t/${TAG}_L$L/s1/result.json" ] && continue
    held "$t-L$L-$TAG" && continue
    echo "dv $t $k $TAG 60 $MODEL $BACKEND" > "$Q/todo/$t-L$L-$TAG"; n=$((n + 1))
  done
done
for l in wetlab1 new1 new2 new3; do
  while read -r T TF W || [ -n "${T:-}" ]; do
    [ -z "${T:-}" ] && continue
    if [ -z "$ONLY" ] || [ "$ONLY" = rc ] || [ "$ONLY" = "$T" ]; then
      for r in $(seq "$REP"); do
        G=$TAG; [ "$r" -gt 1 ] && G=${TAG}_r$r
        [ -f "$SIM/runs/agent_trials/rc-$T/$G/s1/result.json" ] && continue
        held "rc-$T-$G" && continue
        echo "rc $T ${TF:-task.py} ${W:--} $G $MODEL $BACKEND" > "$Q/todo/rc-$T-$G"; n=$((n + 1))
      done
    fi
    T=""
  done < "$SIM/scripts/bench/task_lists/$l.txt"
done
echo "$n runs added; $(ls "$Q/todo" | wc -l) in $Q/todo"
