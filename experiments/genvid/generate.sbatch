#!/bin/bash
#SBATCH --job-name=gv-gen
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant_prem
#SBATCH --comment=preemption=yes
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/gv-gen-%j.out
#   sbatch experiments/genvid/generate.sbatch <task> <tag> "<layouts>" "<seeds>" "<prompt>" [extra args]
SIM=/scratch/tk3817/sim/dex-agent-bench; T=${1:?}; TAG=${2:?}; L=${3:?}; S=${4:?}; P=${5:?}; shift 5
cd $SIM; export HF_HOME=/scratch/tk3817/.huggingface HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/tk3817/vitra/.pixi/envs/gen/bin/python experiments/genvid/generate.py runs/genvid/$T/frames runs/genvid/$T/$TAG --prompt "$P" --layouts $L --seeds $S "$@"
