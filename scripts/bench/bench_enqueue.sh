#!/bin/bash
# Fills a worker queue with one model's full pass of the benchmark: one item per DexVerse task (its five held-out
# layouts) and one per Robocurve task list. Items whose runs all exist already are not added.
#   scripts/bench/bench_enqueue.sh <queue name> <model> <tag> [backend=codex]
set -euo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; Q=$SIM/runs/queue/${1:?queue name}; MODEL=${2:?model}; TAG=${3:?tag}; BACKEND=${4:-codex}
mkdir -p "$Q"/{todo,claimed,done,failed}
n=0
for t in dv-stack-cube dv-insert-pen dv-open-faucet dv-hammer-strike dv-pour-can dv-push-t dv-grasp-bleach; do
  miss=""; for k in 3 7 11 15 19; do [ -f "$SIM/runs/agent_trials/rc-$t/${TAG}_L$(printf %02d $k)/s1/trial.json" ] || miss="$miss $k"; done
  [ -z "$miss" ] && continue
  echo "dv $t \"${miss# }\" $TAG 60 $MODEL $BACKEND" > "$Q/todo/$t"; n=$((n + 1))
done
for l in wetlab1 new1 new2 new3; do
  miss=0; while read -r T _ || [ -n "${T:-}" ]; do [ -z "${T:-}" ] && continue; [ -f "$SIM/runs/agent_trials/rc-$T/$TAG/s1/trial.json" ] || miss=1; T=""; done < "$SIM/runs/yam_lists/$l.txt"
  [ "$miss" = 0 ] && continue
  echo "rc $SIM/runs/yam_lists/$l.txt $TAG $MODEL $BACKEND bench-vise" > "$Q/todo/rc-$l"; n=$((n + 1))
done
echo "$n items in $Q/todo:"; ls "$Q/todo"
