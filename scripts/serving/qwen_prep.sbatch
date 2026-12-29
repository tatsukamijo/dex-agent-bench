#!/bin/bash
#SBATCH --job-name=qwen-prep
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_147_syang
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/qwen-prep-%j.out
# Copies the Qwen4-35B-A3B weights to our scratch, checks them against the Hub's checksums, and builds the vLLM container.
set -uo pipefail
SRC=/scratch/jj3007/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
DST=/scratch/tk3817/models/Qwen4-35B-A3B; SUMS=/scratch/tk3817/models/qwen4_sha.txt; SIF=/scratch/tk3817/models/vllm-qwen4.sif
IMG=docker://vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
export PATH=/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer APPTAINER_TMPDIR=/scratch/tk3817/.apptainer/tmp
mkdir -p $DST $APPTAINER_TMPDIR; date +%T
( [ -s $SIF ] || apptainer pull $SIF.part $IMG > ${SIF%.sif}.pull.log 2>&1 && { [ -s $SIF ] || mv $SIF.part $SIF; }; echo "container: $(ls -l $SIF 2>&1)  $(date +%T)" ) &
ls $SRC | xargs -P 8 -I{} sh -c '[ -e "$2/$1" ] || { cp -L "$0/$1" "$2/.$1.part" && mv "$2/.$1.part" "$2/$1"; }' $SRC {} $DST
echo "copied $(ls $DST | wc -l) files, $(du -sh $DST | cut -f1)  $(date +%T)"
awk '$3!="None"{print $3"  '$DST'/"$1}' $SUMS | xargs -P 8 -d '\n' -I{} sh -c 'echo "$1" | sha256sum -c --quiet && echo ok' _ {} | sort | uniq -c
echo "checksums done  $(date +%T)"; wait
