#!/bin/bash
#SBATCH --job-name=bench-worker
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant_prem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/bench-worker-%j.out
# One GPU for up to two hours, working through a queue of trial items (scripts/bench/bench_enqueue.sh) one after another,
# so the card is not given back after the first item. Needs MPS.
#   sbatch --comment="preemption=yes;gpu_mps=yes" scripts/bench/bench_worker.sbatch <queue name> [seconds an item needs=2400]
# Queue: runs/queue/<name>/{todo,claimed,done,failed}/<item>. An item is one line:
#   dv <task> "<layouts>" <tag> <sim seconds> <model> <backend>      -> scripts/bench/dv_agent_trials.sbatch
#   rc <task list file> <tag> <model> <backend> <gate task>          -> scripts/bench/yam_trials.sbatch
# Every session keeps its full wall-clock limit. An item starts only while <seconds an item needs> are left; a run the
# job's end cuts off is unfinished, so its item goes back as full-<item>, which only a worker that has just started takes.
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; Q=$SIM/runs/queue/${1:?queue name}; NEED=${2:-2400}; LIMIT=7200; WALL=5400
cd $SIM || exit 1; mkdir -p "$Q"/{todo,claimed,done,failed}
ME=${SLURM_JOB_ID:-local$$}
echo "host=$(hostname) job=$ME queue=$Q need=${NEED}s  $(date +%T)"
live=" $(squeue -u "$USER" -h -o %i 2>/dev/null | tr '\n' ' ') "
for f in "$Q"/claimed/*; do                                   # items of workers that are gone
  [ -e "$f" ] || continue
  j=${f##*.}; n=$(basename "${f%.*}")
  [[ "$live" == *" $j "* ]] || { mv "$f" "$Q/todo/full-${n#full-}" 2>/dev/null && echo "   back in the queue: $n (worker $j is gone)"; }
done
finished() {  # <item file>: every run of the item has its record
  local kind a b c rest; read -r kind a b c rest < "$1"
  if [ "$kind" = dv ]; then
    eval "set -- $(cut -d' ' -f2- "$1")"
    for k in $2; do [ -f "$SIM/runs/agent_trials/rc-$1/${3}_L$(printf %02d "$k")/s1/trial.json" ] || return 1; done
  else
    while read -r T _ || [ -n "${T:-}" ]; do [ -z "${T:-}" ] && continue; [ -f "$SIM/runs/agent_trials/rc-$T/$b/s1/trial.json" ] || return 1; T=""; done < "$a"
  fi
}
n_done=0
while :; do
  left=$(( LIMIT - SECONDS - 120 )); pick=""
  for f in $(ls "$Q/todo" 2>/dev/null | sort); do
    case $f in full-*) [ "$SECONDS" -gt 600 ] && continue;; *) [ "$left" -lt "$NEED" ] && continue;; esac
    mv "$Q/todo/$f" "$Q/claimed/$f.$ME" 2>/dev/null && { pick=$f; break; }
  done
  [ -z "$pick" ] && break
  I=$Q/claimed/$pick.$ME; echo "== item $pick: $(cat "$I")  $(date +%T)  ${left}s left"
  eval "set -- $(cat "$I")"
  if [ "$1" = dv ]; then
    DEXBENCH_FIXED_WALL=1 bash scripts/bench/dv_agent_trials.sbatch "$2" "$3" "$4" "$5" $WALL "$6" "$7"
  else
    DEXBENCH_FIXED_WALL=1 DEXBENCH_LIMIT_S=$left DEXBENCH_GATE_ROOT=$SIM/runs/gates/$ME bash scripts/bench/yam_trials.sbatch "$2" "$3" "$4" "$5" 1 $WALL "$6" par sharpa - force
  fi
  if finished "$I"; then mv "$I" "$Q/done/${pick#full-}"; n_done=$((n_done + 1)); echo "== item $pick finished  $(date +%T)"
  else
    tries=$(( $(cat "$Q/failed/.${pick#full-}.tries" 2>/dev/null || echo 0) + 1 )); echo $tries > "$Q/failed/.${pick#full-}.tries"
    if [ "$tries" -ge 3 ]; then mv "$I" "$Q/failed/${pick#full-}"; echo "== item $pick left unfinished three times: set aside in failed/"
    else mv "$I" "$Q/todo/full-${pick#full-}"; echo "== item $pick has unfinished runs: back in the queue (try $tries)"; fi
  fi
done
echo "WORKER_DONE items finished: $n_done, still in the queue: $(ls "$Q/todo" | wc -l)  $(date +%T)  job time used ${SECONDS}s"
