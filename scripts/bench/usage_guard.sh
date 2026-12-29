# Sourced by the GPU job scripts. Needs $SIM.   usage_guard <idle %> <mean %|0>
# Samples the card every 30 s into runs/usage/<job>.log and ends this job by itself when
#   the mean of the last 15 minutes is under <idle %>, or
#   the mean of the last 2 hours is under <mean %>, checked from minute 60 on (HPC: warning at 75 %, cancelled at 60 %).
# It then writes runs/usage/HOLD: pool_keeper.sh submits nothing while that file exists.
usage_guard() {
  local idle=$1 mean=$2 shell=$$ U=$SIM/runs/usage job=${SLURM_JOB_ID:-local$$} step=${GUARD_STEP:-30}
  mkdir -p "$U"
  ( n=0; v=()
    while sleep "$step"; do
      g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1); [[ $g =~ ^[0-9]+$ ]] || continue
      v+=("$g"); n=$((n + 1)); [ ${#v[@]} -gt 240 ] && v=("${v[@]:1}")
      read -r a b < <(printf '%s\n' "${v[@]}" | awk '{x[NR]=$1; s+=$1} END{k=NR>30?NR-29:1; for(i=k;i<=NR;i++) t+=x[i]; printf "%d %d\n", t/(NR-k+1), s/NR}')
      echo "$(date '+%m-%d %T') gpu $g last15min $a last2h $b" >> "$U/$job.log"
      why=""
      [ $n -ge 30 ] && [ "$a" -lt "$idle" ] && why="last 15 min at $a %, limit $idle %"
      [ $n -ge 120 ] && [ "$b" -lt "$mean" ] && why="2 h mean at $b %, limit $mean %"
      if [ -n "$why" ]; then
        echo "$(date '+%m-%d %T') job $job (${SLURM_JOB_NAME:-?}) ended itself: $why" | tee -a "$U/HOLD"
        kill -TERM $shell; sleep $((step * 4)); [ -n "${SLURM_JOB_ID:-}" ] && scancel "$SLURM_JOB_ID"; exit 0
      fi
    done ) &
}
