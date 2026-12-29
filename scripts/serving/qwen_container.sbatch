#!/bin/bash
#SBATCH --job-name=qwen-sif
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_147_syang
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/qwen-sif-%j.out
# Builds the vLLM container for Qwen4; unpacking needs a node-local disk (the shared one rejects xattr calls).
set -uo pipefail
M=/scratch/tk3817/models; SIF=$M/vllm-qwen4.sif; D=$M/Qwen4-35B-A3B
SRC=/scratch/jj3007/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
[ -d $D/tokenizer-compat ] || cp -rL $SRC/tokenizer-compat $D/
echo 849378c8db0d4537b7c6731738147378729d8920 > $D/REVISION
( cd $D && printf '%s  %s\n' 9e8e75e76c5ab79ead919ca3cf76d81490caa8f1efef5fe6e6ecf4f0794b5b2c model-00031-of-00033.safetensors 8b1e94aea5e9092801b0fa849c2d49bf81392c9afc783a76ba04667f459cd2ca model-00032-of-00033.safetensors f0a4425c3f49eeae2ef8c75f4f9b9be314281f179d9f09af378951cb9c7f8089 model-00033-of-00033.safetensors | sha256sum -c )
diff -rq --exclude='*.safetensors' $SRC $D
export PATH=/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer
df -h /tmp /dev/shm | cat; T=/tmp; [ "$(df --output=avail -BG /tmp | tail -1 | tr -dc 0-9)" -lt 60 ] && T=/dev/shm
export APPTAINER_TMPDIR=$(mktemp -d $T/qwen-sif-XXXX); trap 'chmod -R u+rwx $APPTAINER_TMPDIR; rm -rf $APPTAINER_TMPDIR' EXIT
apptainer pull --force $SIF.part docker://vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae > $M/vllm-qwen4.pull.log 2>&1 && mv $SIF.part $SIF
ls -l $SIF; tail -3 $M/vllm-qwen4.pull.log | cut -c1-300; date +%T
apptainer exec $SIF python3 -c "import vllm; print('vllm', vllm.__version__)" 2>&1 | tail -1
