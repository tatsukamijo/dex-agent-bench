#!/bin/bash
# Rebuild the run dashboard on Torch, mirror it to this Mac and serve it at http://127.0.0.1:8765/
# usage: scripts/dashboard/dashboard_local.sh [--no-build]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd); OUT=$HERE/runs/dashboard; PORT=${DASH_PORT:-8765}
REMOTE=/scratch/tk3817/sim/dex-agent-bench
if [ "${1:-}" != --no-build ]; then
  /usr/bin/ssh torch-any "cd $REMOTE && PYTHONPATH=. /scratch/tk3817/vitra/.pixi/envs/sim/bin/python -m dex_agent_bench.dashboard --runs runs/agent_trials /scratch/tk3817/vitra/outputs/agent_trials | tail -1"
fi
mkdir -p "$OUT"
rsync -a --delete -e /usr/bin/ssh torch-any:$REMOTE/runs/dashboard/ "$OUT/"
lsof -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 || (nohup python3 "$HERE/scripts/dashboard/dashboard_serve.py" "$OUT" $PORT >/dev/null 2>&1 &)
echo "http://127.0.0.1:$PORT/"
