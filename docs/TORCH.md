# Running the benchmark on Torch

Notes for NYU's Torch cluster. The repo is at `/scratch/tk3817/sim/dex-agent-bench`. The job scripts contain our paths and
Slurm accounts. Some saved runs name the folder's earlier path, `/scratch/tk3817/sim/dex_icl_vlm`, which is now a link to it.

## A model's full pass

```bash
scripts/bench/bench_enqueue_runs.sh <queue> <model> <tag> <codex|claude>
sbatch --comment="preemption=yes;gpu_mps=yes" scripts/bench/bench_pool.sbatch <queue>
```

- Each pool job runs up to 7 simulators on one L40S for up to 2 hours, which needs MPS (`gpu_mps=yes`). Runs cut off by the
  time limit or by preemption go back in the queue.
- `scripts/bench/pool_keeper.sh <queue>`, run on a login node, keeps submitting pool jobs while runs are waiting.

## Serving Qwen

`scripts/serving/serve_model.sbatch` serves Qwen4-35B-A3B on one H200. `scripts/serving/check_served_model.py` tests it in Claude Code.
To let the keeper run the server too, name the model and set a limit on its GPU time:

```bash
SERVE_SINCE=<start, e.g. 2026-12-26T15:00> SERVE_BUDGET=<seconds> scripts/bench/pool_keeper.sh <queue> 4 7 3000 qwen4-35b-a3b
```

## GPU use

HPC warns about jobs with low average GPU use and then cancels them. The limits in the warning we got were 75% and 60%.
`scripts/bench/usage_guard.sh`, used by the pool and server jobs, logs use to `runs/usage/`, ends a job that sits idle, and writes
`runs/usage/HOLD`, which stops the keeper. Find the cause before deleting that file.

Pool jobs averaged 8 to 53% GPU use in December 2026, because the simulator waits while the model thinks. That is below
HPC's limit, and the guard does not fix it.

## Dashboard

`scripts/dashboard/dashboard_local.sh`, run from a Mac, rebuilds the dashboard on Torch, copies it over and serves it at
http://127.0.0.1:8765.
