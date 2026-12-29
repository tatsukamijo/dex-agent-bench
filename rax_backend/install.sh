#!/bin/bash
# Put dex-agent-bench's robot behind the RAX harness (third_party/rax, the upstream dexjoco/native branch, unmodified
# apart from the registry entry below). Idempotent; changes nothing outside third_party/rax.
#   bash rax_backend/install.sh [extra path the agent must not read ...]
# 1. links the backend (services/yam) and its skills (agent_skills/.../yam) into the harness tree;
# 2. adds the backend to the registry (services/benchmarks.py) and un-hardcodes two tool names in shared files (patches/rax.patch);
# 3. links, in the harness root, every path an agent must not read. The harness hides the target of each link in its
#    root from the agent's sandbox (harness/agent_host.py hidden_paths); its sandbox is otherwise a deny-list, so
#    the task files, scorers, demonstrations and other runs of this repository have to be named here.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(dirname "$HERE"); RAX=$ROOT/third_party/rax
[ -d "$RAX/services" ] || { echo "no harness checkout at $RAX (git submodule update --init third_party/rax)" >&2; exit 2; }
ln -sfn "$HERE/services/yam" "$RAX/services/yam"
for d in control/yam perception/depth-yam perception/rgb-only-yam; do ln -sfn "$HERE/agent_skills/$d" "$RAX/agent_skills/$d"; done
if ! grep -q "'yam': Benchmark" "$RAX/services/benchmarks.py"; then git -C "$RAX" apply "$HERE/patches/rax.patch"; fi
# Everything of ours except the harness's own tree ($RAX_HOME, default /scratch/$USER/sim/rax): the home directory, the
# lab's project space, and every sibling of the directories leading to $RAX_HOME under /scratch/$USER.
RAX_HOME=${RAX_HOME:-/scratch/$USER/sim/rax}
HIDE=("$ROOT" "$HOME" /projects/work/yang-lab "$@")
d=$RAX_HOME
while [ "$d" != "/scratch/$USER" ] && [ "$d" != / ]; do
  for s in "$(dirname "$d")"/* "$(dirname "$d")"/.[!.]*; do [ -e "$s" ] && [ "$s" != "$d" ] && HIDE+=("$s"); done
  d=$(dirname "$d")
done
rm -f "$RAX"/hidden-from-agent-*
i=0; for p in "${HIDE[@]}"; do if [ -e "$p" ]; then ln -sfn "$(readlink -f "$p")" "$RAX/hidden-from-agent-$i"; i=$((i+1)); fi; done
ex=$(git -C "$RAX" rev-parse --git-path info/exclude); mkdir -p "$(dirname "$ex")"
for pat in "/hidden-from-agent-*" /services/yam "/agent_skills/control/yam" "/agent_skills/perception/depth-yam" "/agent_skills/perception/rgb-only-yam"; do
  grep -qxF "$pat" "$ex" 2>/dev/null || echo "$pat" >> "$ex"; done
echo "installed: backend 'yam' in $RAX; $i paths hidden from the agent"
