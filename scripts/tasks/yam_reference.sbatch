#!/bin/bash
#SBATCH --job-name=yam-reference
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/yam-reference-%j.out
# Reference videos for the dashboard (never shown to an agent): a scripted gripper demo that scores 1.0, per task.
#   A <task>: the task file's demo() through this repo's robot server -> runs/agent_trials/rc-<task>/screen_grip_demo/s1
#   B <task>: the task authors' own closed-loop runner (demo.py) in the Robocurve install -> runs/reference/rc-<task>/
#   sbatch scripts/tasks/yam_reference.sbatch "A analytical-balance" "B din-rail-mount" ...
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; TASKS=$SIM/third_party/benchmark-tasks/tasks
cd $SIM || exit 1; mkdir -p runs/slurm runs/reference
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
for item in "$@"; do
  set -- $item; KIND=$1; T=$2
  [ $(( 7200 - SECONDS )) -lt 900 ] && { echo "REF skipped $T: no time left"; continue; }
  echo "== $KIND $T $(date +%T)"
  if [ "$KIND" = A ]; then (
    export PATH=$HOME/.local/bin:/share/apps/apptainer/bin:$PATH
    export PYTHONPATH=$SIM DEXBENCH_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXBENCH_YAM_START_WAIT=900
    mkdir -p "$DEXBENCH_YAM_WS_ROOT"; G=$SIM/runs/agent_trials/rc-$T/screen_grip_demo/s1; rm -rf "$G"
    timeout 1500 /scratch/tk3817/vitra/.pixi/envs/sim/bin/python -m dex_agent_bench.yam_agent_trial --task-dir "$TASKS/$T" --seed 1 --demo --out "$G" 2>&1 | grep -v -i warning | tail -3
    pkill -KILL -u "$USER" -f 'dex_agent_bench/[y]am_server.py' 2>/dev/null
    echo "REF A $T: $(cut -c1-160 $G/result.json 2>/dev/null)" )
  else (
    source $SIM/scripts/isaac_env.sh
    O=$SIM/runs/reference/rc-$T; W=$O/demo_out; rm -rf "$O"; mkdir -p "$O"; cd $TASKS/$T
    timeout 1500 python -c 'import runpy, sys, yam_arena.constants as C; C.CAM_RENDER_HEIGHT, C.CAM_RENDER_WIDTH = 720, 1280; sys.path.insert(0, "."); sys.argv = sys.argv[1:]; runpy.run_path("demo.py", run_name="__main__")' demo.py task.py "$W" > "$O/run.log" 2>&1; rc=$?
    echo "REF B $T: rc=$rc $(ls $W 2>/dev/null | tr '\n' ' ') $(tr -d '\n' < $W/result.json 2>/dev/null | cut -c1-200)"
    python - "$W" "$O" <<'PY'
import json, shutil, sys, os
w, o = sys.argv[1:3]
try:
    r = json.load(open(w + "/result.json"))
    if r.get("task_score") == 1.0 and os.path.exists(w + "/demo_top_cam.mp4"):
        shutil.copy(w + "/demo_top_cam.mp4", o + "/video.mp4")
        json.dump({"score": 1.0, "sim_s": r["steps"] / 20 if "steps" in r else None, "source": "the task authors' own scripted runner (demo.py), top camera"}, open(o + "/meta.json", "w"))
        print("   accepted")
    else:
        print("   NOT accepted: score", r.get("task_score"))
except Exception as e:
    print("   NOT accepted:", type(e).__name__, e)
PY
  ) fi
done
echo REF_DONE
