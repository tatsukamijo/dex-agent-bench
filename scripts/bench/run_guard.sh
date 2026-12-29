# Sourced by the trial job scripts. Needs $SIM.
# fresh <run dir>: 0 if the run should start (an unfinished one is moved to runs/interrupted), 1 if it already finished with a score.
fresh() {
  local O=$1
  if [ -f "$O/trial.json" ] && [ -s "$O/result.json" ] && grep -q "ROBOT ready" "$O/robot_server.log" 2>/dev/null; then return 1; fi
  if [ -e "$O" ]; then
    find "$O" \( -name auth.json -o -name .credentials.json \) -delete 2>/dev/null
    local A=$SIM/runs/interrupted/${O#$SIM/runs/agent_trials/}.$(date +%m%d-%H%M%S)
    mkdir -p "$(dirname "$A")" && mv "$O" "$A" && echo "   unfinished run moved aside: $A"
  fi
  return 0
}
# Login files left by jobs that were killed (older than any running job can be).
find /scratch/tk3817/claude_tmp/yam_ws -maxdepth 8 \( -name auth.json -o -name .credentials.json \) -mmin +180 -delete 2>/dev/null
true
