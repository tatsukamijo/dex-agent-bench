#!/bin/bash
# Keep N pool jobs queued or running for a queue while it has waiting runs; resubmits after preemption.
# usage: scripts/bench/pool_keeper.sh <queue> [jobs=4] [max per card=7] [need s=3000] [served model]   with a served model: runs its server while a pool job can use it, within SERVE_BUDGET seconds of H200 time since SERVE_SINCE
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT" || exit 1
QN=$1; N=${2:-4}; MAX=${3:-7}; NEED=${4:-3000}; Q=runs/queue/$QN; SERVED=${5:-}; LOG=runs/slurm/pool_keeper_$QN.log; idle=0
unscored() {   # runs that ended without a score (the simulator died): set aside and queued again, three tries at most
  local f n k a b c d rest O t
  for f in "$Q"/done/*; do
    [ -e "$f" ] || continue; n=$(basename "$f"); read -r k a b c d rest < "$f"
    case $k in dv) O=rc-$a/${c}_L$(printf %02d "$b");; rc) O=rc-$a/$d;; *) continue;; esac
    [ -f "runs/agent_trials/$O/s1/trial.json" ] && [ ! -s "runs/agent_trials/$O/s1/result.json" ] || continue
    t=$(( $(cat "$Q/failed/.$n.unscored" 2>/dev/null || echo 0) + 1 )); echo $t > "$Q/failed/.$n.unscored"
    [ $t -gt 3 ] && { mv "$f" "$Q/failed/$n"; echo "$(date '+%m-%d %T') $n without a score after 3 reruns: set aside in failed/" >> "$LOG"; continue; }
    mkdir -p "runs/interrupted/$O" && mv "runs/agent_trials/$O/s1" "runs/interrupted/$O/s1.unscored-$(date +%m%d-%H%M%S)" && mv "$f" "$Q/todo/$n"
    echo "$(date '+%m-%d %T') $n ended without a score: queued again (rerun $t)" >> "$LOG"
  done
}
while true; do
  [ -s runs/usage/HOLD ] && { echo "$(date '+%m-%d %T') runs/usage/HOLD exists (a job ended itself for low GPU use): keeper ends" >> "$LOG"; exit 3; }
  unscored
  todo=$(ls "$Q/todo" 2>/dev/null | wc -l); claimed=$(ls "$Q/claimed" 2>/dev/null | wc -l)
  have=$(squeue -u "$USER" -h -n bench-pool -o %i 2>/dev/null | wc -l)
  want=$(( (todo + MAX - 1) / MAX )); [ $want -gt $N ] && want=$N
  if [ -n "$SERVED" ]; then
    used=$(sacct -u "$USER" -X -n -P --name=serve-model -S "${SERVE_SINCE:?}" -o ElapsedRaw 2>/dev/null | awk '{s+=$1} END{print s+0}')
    mins=$(( (${SERVE_BUDGET:?} - used) / 60 )); [ $mins -gt 360 ] && mins=360
    if up=$(squeue -u "$USER" -h -n serve-model -o %i 2>/dev/null) && [ -z "$up" ]; then
      usable=$(squeue -u "$USER" -h -n bench-pool -t R -o %L 2>/dev/null | awk -F: -v n="$NEED" '{t=0; for(i=1;i<=NF;i++) t=t*60+$i; if (t>n+600) c++} END{print c+0}')
      if [ $mins -lt 30 ]; then want=0; [ -z "${told:-}" ] && { told=1; echo "$(date '+%m-%d %T') H200 budget used ($used s): nothing more is submitted" >> "$LOG"; }
      elif [ $todo -gt 0 ] && [ "$usable" -gt 0 ]; then
        j=$(sbatch --parsable -p h200_syang_1 -t $mins --comment=preemption=yes scripts/serving/serve_model.sbatch "$QN" 2>&1); echo "$(date '+%m-%d %T') submitted model server $j ($mins min)" >> "$LOG"
      fi
    fi
  fi
  if [ $have -lt $want ]; then
    for i in $(seq $((want - have))); do
      j=$(sbatch --parsable -p l40s_courant_prem,l40s_courant --comment="preemption=yes;gpu_mps=yes" scripts/bench/bench_pool.sbatch "$QN" "$MAX" "$NEED" 2>&1)
      echo "$(date '+%m-%d %T') submitted $j (todo $todo, claimed $claimed, jobs $have)" >> "$LOG"
    done
  fi
  [ $((todo + claimed)) = 0 ] && idle=$((idle + 1)) || idle=0
  [ $idle -ge 10 ] && { echo "$(date '+%m-%d %T') queue empty: keeper ends" >> "$LOG"; exit 0; }
  sleep 60
done
