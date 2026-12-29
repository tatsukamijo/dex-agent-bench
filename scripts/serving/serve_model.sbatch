#!/bin/bash
#SBATCH --job-name=serve-model
#SBATCH --account=torch_pr_147_syang
#SBATCH --partition=h200_syang
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=140G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/serve-%j.out
# Serves Qwen4-35B-A3B with vLLM on one H200. While it answers, runs/serve/<name>.json holds its address and key (mode 600).
#   sbatch --comment=preemption=yes scripts/serving/serve_model.sbatch [queue]     with a queue: ends once no run of that queue has been in progress for 12 minutes
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; M=/scratch/tk3817/models; NAME=qwen4-35b-a3b; W=$M/Qwen4-35B-A3B
export PATH=/share/apps/apptainer/bin:$PATH; umask 077
R=$SIM/runs/serve; mkdir -p $R $M/cache; F=$R/$NAME.json; LOG=$SIM/runs/slurm/serve-$SLURM_JOB_ID.vllm.log
PORT=$(( 20000 + SLURM_JOB_ID % 20000 )); KEY=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
rm -f $F; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; echo "host=$(hostname) port=$PORT $(date +%T)"
export APPTAINERENV_VLLM_API_KEY=$KEY APPTAINERENV_VLLM_USE_RUST_FRONTEND=${RUST:-0} APPTAINERENV_VLLM_ENGINE_READY_TIMEOUT_S=3600 APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_XDG_CACHE_HOME=/cache APPTAINERENV_VLLM_CACHE_ROOT=/cache/vllm APPTAINERENV_HF_HOME=/cache/hf APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
H=$(mktemp -d /tmp/serve-XXXX)
apptainer exec --nv --cleanenv --contain --home $H:/root --bind $W:/model:ro --bind $M/cache:/cache --bind /tmp:/tmp --bind /dev/shm:/dev/shm $M/vllm-qwen4.sif \
  vllm serve /model --served-model-name $NAME --host 0.0.0.0 --port $PORT --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto \
  --disable-flashinfer-autotune --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' ${EXTRA:-} > $LOG 2>&1 &
P=$!; trap 'rm -f $F; kill $P 2>/dev/null; wait $P; rm -rf $H' EXIT; trap 'exit 143' TERM
until curl -sf -m 5 -H "Authorization: Bearer $KEY" http://127.0.0.1:$PORT/v1/models > /dev/null; do
  kill -0 $P 2>/dev/null || { echo "SERVER_DIED $(date +%T)"; tail -30 $LOG | cut -c1-300; exit 1; }; sleep 5
done
printf '{"base_url": "http://%s:%s", "key": "%s", "model": "%s", "weights": "%s", "job": "%s"}\n' "$(hostname -i | awk '{print $1}')" $PORT $KEY $NAME "$(cat $W/REVISION)" $SLURM_JOB_ID > $F.tmp && mv $F.tmp $F
source $SIM/scripts/bench/usage_guard.sh; usage_guard 5 78
echo "SERVER_READY $(date +%T)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
Q=${1:+$SIM/runs/queue/$1}; idle=0
while [ -n "$Q" ] && kill -0 $P 2>/dev/null; do
  [ -z "$(ls $Q/claimed 2>/dev/null)" ] && idle=$((idle + 1)) || idle=0
  [ $idle -ge 24 ] && { echo "NO_RUNS $(date +%T)"; exit 0; }; sleep 30 & wait $!
done
wait $P; echo "SERVER_ENDED $(date +%T)"; tail -5 $LOG | cut -c1-300
