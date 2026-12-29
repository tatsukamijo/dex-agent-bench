#!/bin/bash
#SBATCH --job-name=bench-pool
#SBATCH --account=torch_pr_147_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/bench-pool-%j.out
# Checks from this node that a served model works in Claude Code, then works off a pool queue.   sbatch ... scripts/bench/served_smoke.sbatch <model> <queue> [max=7] [need s=3000]
cd /scratch/tk3817/sim/dex-agent-bench || exit 1
for i in $(seq 90); do [ -f "runs/serve/$1.json" ] && break; sleep 10; done                 # the server may still be loading
/scratch/tk3817/vitra/.pixi/envs/sim/bin/python scripts/serving/check_served_model.py "$1" || { echo "SERVED_MODEL_CHECK_FAILED"; exit 1; }
echo SERVED_MODEL_OK; exec bash scripts/bench/bench_pool.sbatch "$2" "${3:-7}" "${4:-3000}"
