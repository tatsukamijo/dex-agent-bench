#!/bin/bash
#SBATCH --job-name=gv-recon
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant_prem
#SBATCH --comment=preemption=yes
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/tk3817/claude_tmp/genvid/logs/gv-recon-%j.out
#   sbatch experiments/genvid/reconstruct.sbatch <clip> [<clip> ...]        e.g. L01_s0   (or: --missing = every clip without a recon.npz)
#   STAGE=gpu|geom|all (default all); extra options pass through to reconstruct.py
SIM=/scratch/tk3817/sim/dex-agent-bench
export HF_HOME=/scratch/tk3817/.huggingface HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export YOLO_CONFIG_DIR=/scratch/tk3817/claude_tmp/genvid/yolo MPLCONFIGDIR=/scratch/tk3817/claude_tmp/genvid/mpl MPLBACKEND=Agg
mkdir -p $YOLO_CONFIG_DIR $MPLCONFIGDIR
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/tk3817/vitra/.pixi/envs/default/bin/python $SIM/experiments/genvid/reconstruct.py ${STAGE:-all} "$@"
