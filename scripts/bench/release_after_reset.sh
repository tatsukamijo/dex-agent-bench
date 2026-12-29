#!/bin/bash
# After the weekly reset, put the parked runs back in the queue and restart the usage guard and the job keeper.
# usage: scripts/bench/release_after_reset.sh <reset epoch> [queue=claude] [jobs=4]
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT" || exit 1
AT=$1; QN=${2:-claude}; N=${3:-4}; Q=runs/queue/$QN; LOG=runs/slurm/release_after_reset.log
while [ "$(date +%s)" -lt $((AT + 180)) ]; do sleep 60; done
n=$(ls "$Q/hold" 2>/dev/null | wc -l); mv "$Q"/hold/* "$Q/todo/" 2>/dev/null
echo "$(date '+%m-%d %T') released $n parked runs" >> "$LOG"
pkill -u "$USER" -f "scripts/bench/claude_usage_guard.sh" 2>/dev/null; pkill -u "$USER" -f "scripts/bench/pool_keeper.sh $QN" 2>/dev/null; sleep 2
nohup setsid bash scripts/bench/claude_usage_guard.sh 0.88 0.90 "$QN" 0.90 0.97 > /dev/null 2>&1 < /dev/null &
nohup setsid bash -lc "bash scripts/bench/pool_keeper.sh $QN $N 7 3000" > /dev/null 2>&1 < /dev/null &
echo "$(date '+%m-%d %T') guard and keeper restarted" >> "$LOG"
