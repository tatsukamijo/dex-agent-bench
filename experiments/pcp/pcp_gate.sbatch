#!/bin/bash
#SBATCH --job-name=pcp-gate
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/pcp-gate-%j.out
# Check of the policy runner in the real simulator, before any written policy is judged with it: the recorded action rows
# of a demonstration, played back through the policy interface on the demonstration's own layout, must reproduce it.
#   sbatch experiments/pcp/pcp_gate.sbatch <task> "<demo numbers>"
SIM=/scratch/tk3817/sim/dex-agent-bench; T=${1:?task}; cd $SIM || exit 1
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
$PY experiments/pcp/check_records.py experiments/pcp/task_config_$T.json runs/pcp/$T/demos/demo_*
for k in ${2:?demos}; do
  n=$(printf %02d "$k"); D=runs/pcp/$T/demos/demo_$n
  [ -f $D/pcp_record.npz ] || { echo "GATE demo $n: no recording"; continue; }
  $PY experiments/pcp/make_playback_bundle.py $D runs/pcp/$T/playback/demo_$n
  DEXBENCH_YAM_PCP_RECORD=1 bash experiments/pcp/pcp_eval.sbatch $T runs/pcp/$T/playback/demo_$n pcp_playback_check "$k" "playback of demo $n (runner check)"
  echo "GATE demo $n: recorded replay $(grep -o '"success": [a-z]*' $D/result.json | head -1) | playback through the policy runner $(grep -o '"success": [a-z]*' runs/agent_trials/rc-$T/pcp_playback_check_L$n/s1/result.json | head -1)"
done
echo PCP_GATE_DONE
