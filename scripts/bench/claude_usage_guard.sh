#!/bin/bash
# Watch the weekly usage of the two accounts the Claude queue draws on: Fable runs use one, the other models the other.
# Fable account: at [Fable park] of its overall or Fable limit the waiting Fable runs are parked; nothing is cancelled.
# Other account: at [park] the other waiting runs are parked, at [cancel] the pool jobs are cancelled.
# usage: scripts/bench/claude_usage_guard.sh [park=0.88] [cancel=0.90] [queue=claude] [Fable park=0.90] [once]
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT" || exit 1
PARK=${1:-0.88}; STOP=${2:-0.90}; Q=runs/queue/${3:-claude}; FPARK=${4:-0.90}; LOG=runs/slurm/claude_usage_guard.log
mkdir -p "$Q/hold"; parked=0; fparked=0; stopped=0
say() { echo "$(date '+%m-%d %T') $*" >> "$LOG"; }
ge() { [ -n "$1" ] && awk "BEGIN{exit !($1 >= $2)}"; }
jobs_of_queue() { grep -l "queue=$ROOT/$Q " runs/slurm/bench-pool-*.out 2>/dev/null | sed 's/.*bench-pool-\([0-9]*\)\.out/\1/'; }
park() { for f in $(ls "$Q/todo" | grep $1 fable52); do mv "$Q/todo/$f" "$Q/hold/"; done; }   # `park -i` Fable runs, `park -v` the others
usage() {   # <-i: Fable sessions | -v: the others> -> "<overall> <Fable limit>" from the newest rate-limit event
  find runs/agent_trials/*/*_base*/s1/stream.jsonl -maxdepth 0 -mmin -20 2>/dev/null | grep $1 fable52 | xargs -r grep -h '"rate_limit_event"' 2>/dev/null \
    | /scratch/tk3817/vitra/.pixi/envs/sim/bin/python -c '
import sys, json
best = ("", None)
for l in sys.stdin:
    try:
        e = json.loads(l); r = e["rate_limit_info"]; full = 0 if str(r.get("status", "")).startswith("allowed") else 1.0
        sc = r.get("usageScopes") or {}
        o = r["unifiedWindows"]["seven_day"]["utilization"]
        s = max([(sc.get("claimed") or {}).get("utilization", 0)] + [v["utilization"] for v in (sc.get("others") or {}).values()])
        if full: o, s = (o, full) if sc.get("claimed") and o < 0.99 else (full, s)
        best = max(best, (e.get("written_at") or "", (o, s)), key=lambda x: x[0])
    except Exception:
        pass
print("%s %s" % best[1] if best[1] else "")'
}
while true; do
  read -r o s <<< "$(usage -v)"; read -r fo fs <<< "$(usage -i)"
  say "others: overall=${o:-none} | fable account: overall=${fo:-none} fable=${fs:-none} | parked=$parked fable_parked=$fparked"
  [ "${5:-}" = once ] && { tail -1 "$LOG"; exit 0; }
  if [ $fparked = 0 ] && { ge "$fo" "$FPARK" || ge "$fs" "$FPARK"; }; then park -i; fparked=1; say "FABLE PARKED at overall=$fo fable=$fs"; fi
  if [ $parked = 0 ] && ge "$o" "$PARK"; then park -v; parked=1; say "PARKED at $o"; fi
  if [ $stopped = 0 ] && ge "$o" "$STOP"; then
    park -v; for j in $(jobs_of_queue); do scancel "$j" 2>/dev/null; done
    stopped=1; say "STOPPED at $o"; sleep 90; park -v
  fi
  sleep 120
done
