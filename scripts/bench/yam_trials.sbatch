#!/bin/bash
#SBATCH --job-name=yam-agent
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/tk3817/sim/dex-agent-bench/runs/slurm/yam-agent-%j.out
# Safe to submit again: a task whose run finished is skipped, an unfinished one is moved to runs/interrupted and run afresh.
# Zero-shot coding-agent trials on Robocurve benchmark tasks (dex_agent_bench.yam_agent_trial, Isaac Lab-Arena) on ONE GPU.
# No requeue, nothing is resubmitted. Two modes (8th argument):
#   par (default): the listed tasks run at the same time, one simulator process each. This needs MPS, HPC's condition
#        for more than one process on a card: submit with  sbatch --comment=gpu_mps=yes ...  (the job stops if MPS is off).
#   seq: one simulator at a time, the tasks one after another, sharing the job's time equally. No MPS needed.
#   sbatch [--comment=gpu_mps=yes] scripts/bench/yam_trials.sbatch <task list file> <tag> [model=gpt-6-astra] [backend=codex] [seed=1] [wall-clock s per task=3000] [gate task] [par|seq] [hand] [gateonly] [tactile]
# hand = sharpa: each arm carries a Sharpa Wave hand instead of its gripper (dex_agent_bench/yam_sharpa.py). The arm + hand model
#    is built and converted first if data/yam_sharpa/assets.json is missing, and the gate is the server's self-test
#    (kinematics, joint tracking, holding torques) instead of the scripted demo, which is written for the gripper.
# gateonly: stop after the gate.
# Task list lines: <task folder name> [task file=task.py] [wrap].
# 1. Gate: the gate task's scripted demo (default: the first listed task; it needs a demo() in its task file) is played
#    through the server with ONE simulator and depth images. Nothing else starts unless that produces a result; the agent
#    runs go without depth only if the server log shows that depth rendering itself failed.
# 2. All tasks are started, 45 s apart. 3. A task whose simulator never came up next to the others is run again on its
#    own afterwards, one at a time, if the job has time left. A task whose agent session started is never run twice.
set -uo pipefail
SIM=/scratch/tk3817/sim/dex-agent-bench; RC=/projects/work/yang-lab/users/tk3817/robocurve
LIST=$(realpath "${1:?task list}"); TAG=${2:?tag}; MODEL=${3:-gpt-6-astra}; BACKEND=${4:-codex}; SEED=${5:-1}; WALL=${6:-3000}; GATE=${7:-}; MODE=${8:-par}; HAND=${9:-}; ONLY=${10:-}; TACT=${11:-}; EPIS=${12:-1}
[ "$GATE" = - ] && GATE=""
[ "$HAND" = - ] && HAND=""
[ "$ONLY" = - ] && ONLY=""
[ "$TACT" = - ] && TACT=""      # obs: fingertip forces in the observation; force: also fingertip force control (hands only)
[ -f "$LIST" ] || { echo "GATE_FAIL no task list $LIST"; exit 1; }
LIMIT_S=${DEXBENCH_LIMIT_S:-7200}; STAGGER_S=45      # DEXBENCH_LIMIT_S: the job's time limit in seconds, when it is submitted with another --time
cd $SIM || exit 1; mkdir -p runs/slurm
LOGS=$SIM/runs/slurm/yam-agent-${SLURM_JOB_ID:-local}; mkdir -p "$LOGS"
export PATH=$HOME/.local/bin:$HOME/.pixi/envs/nodejs/bin:/share/apps/apptainer/bin:$PATH APPTAINER_CACHEDIR=/scratch/tk3817/.apptainer
PY=/scratch/tk3817/vitra/.pixi/envs/sim/bin/python
export PYTHONPATH=$SIM DEXBENCH_YAM_WS_ROOT=/scratch/tk3817/claude_tmp/yam_ws/${SLURM_JOB_ID:-local} DEXBENCH_YAM_START_WAIT=900
mkdir -p "$DEXBENCH_YAM_WS_ROOT"
sims() {  # the simulator processes of this job (its process tree)
  local all mine=""
  all=$(pgrep -u "$USER" -f 'dex_agent_bench/[y]am_server.py') || return 0
  for p in $all; do
    q=$p
    while [ -n "$q" ] && [ "$q" != 1 ] && [ "$q" != 0 ]; do
      [ "$q" = "$$" ] && { mine="$mine $p"; break; }
      q=$(ps -o ppid= -p "$q" 2>/dev/null | tr -d ' ')
    done
  done
  echo $mine
}
cleanup() {  # no simulator left behind, no login file left in a workspace; only called when no trial is running
  # only this job's: another job of mine may be running its own simulators on this node
  for _ in $(seq 30); do
    p=$(sims); [ -z "$p" ] && break
    kill -KILL $p 2>/dev/null; sleep 2
  done
  find "$DEXBENCH_YAM_WS_ROOT" $SIM/runs/agent_trials/rc-*/"$TAG" $SIM/runs/agent_trials/rc-*/"${TAG}_demo" \( -name auth.json -o -name .credentials.json \) -path '*home*' -delete 2>/dev/null
  return 0
}
trap cleanup EXIT
trap 'echo PREEMPTED_OR_CANCELLED; cleanup; exit 143' TERM
source $SIM/scripts/bench/run_guard.sh
gpu() { nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader | tr '\n' ' '; echo "| simulators: $(sims | wc -w)"; }
echo "host=$(hostname) job=${SLURM_JOB_ID:-} list=$LIST tag=$TAG model=$MODEL backend=$BACKEND seed=$SEED wall=$WALL bash=$BASH_VERSION"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_mode --format=csv,noheader || { echo "GATE_FAIL no GPU"; exit 1; }
echo "MPS: $(env | grep -i '^CUDA_MPS' | tr '\n' ' ') daemon: $(pgrep -fl nvidia-cuda-mps | tr '\n' ';')"
if [ "$MODE" = par ] && [ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ]; then echo "GATE_FAIL parallel mode without MPS: submit with --comment=gpu_mps=yes, or use seq"; exit 1; fi
command -v apptainer >/dev/null || { echo "GATE_FAIL no apptainer"; exit 1; }
code=$(curl -s -m 15 -o /dev/null -w '%{http_code}' https://api.openai.com/v1/models || true)
echo "outbound check: api.openai.com answered HTTP $code"
if [ "$BACKEND" = codex ] && [ "$code" != 401 ] && [ "$code" != 200 ]; then echo "GATE_FAIL the model API is not reachable from this node"; exit 1; fi
trial() {  # <task> <task file> <wrap> <out> <extra args...>
  local T=$1 TF=$2 W=$3 O=$4; shift 4
  local a=(--task-dir "$RC/benchmark-tasks/tasks/$T" --task-file "$TF" --out "$O" --seed "$SEED")
  [ "$W" = wrap ] && a+=(--wrap)
  [ -n "$HAND" ] && a+=(--hand "$HAND")
  [ -n "$TACT" ] && a+=(--tactile "$TACT")
  [ "$EPIS" -gt 1 ] && a+=(--episodes "$EPIS")       # several episodes in one agent session; the gate then also checks the reset between two
  $PY -m dex_agent_bench.yam_agent_trial "${a[@]}" "$@" 2>&1 | grep -v -i "warning" | tail -25
}
out_of() { echo "$SIM/runs/agent_trials/rc-$1/$TAG/s$SEED"; }
came_up() { grep -q "ROBOT ready" "$(out_of "$1")/robot_server.log" 2>/dev/null; }

# ---- 0. the arm + hand model
if [ "$HAND" = sharpa ]; then
  D=$SIM/data/yam_sharpa
  if [ ! -f "$D/assets.json" ] || [ "$SIM/tools/yam_sharpa_urdf.py" -nt "$D/assets.json" ]; then
    echo "== building the YAM + Sharpa Wave model  $(date +%T)"
    $PY tools/yam_sharpa_urdf.py --yam $RC/yam-isaac-lab-arena/yam_arena/assets/yam --sharpa /projects/work/yang-lab/users/tk3817/sim/sharpa-urdf-usd-xml/wave_01 --out "$D" || { echo "GATE_FAIL model description"; exit 1; }
    rm -f "$D/assets.json"
    ( env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV bash -c "source $RC/jobs/env.sh && source $RC/IsaacLab-Arena/yam.env && exec python $SIM/tools/yam_sharpa_convert.py $D" ) > "$LOGS/convert.log" 2>&1
    grep "^\[convert\]\|CONVERT_OK" "$LOGS/convert.log"
    [ -f "$D/assets.json" ] || { echo "GATE_FAIL model conversion"; tail -40 "$LOGS/convert.log"; exit 1; }
  fi
  echo "model: $D/assets.json  (job time used ${SECONDS}s)"
fi

# ---- 1. gate: one simulator
if [ -n "$GATE" ]; then T0=$GATE; TF0=task.py; W0=""; else read -r T0 TF0 W0 < <(grep -v '^\s*$' "$LIST" | head -1); TF0=${TF0:-task.py}; W0=${W0:-}; fi
DEPTH_ARG=""
G=$SIM/runs/agent_trials/rc-$T0/${TAG}_demo/s$SEED
[ -n "${DEXBENCH_GATE_ROOT:-}" ] && G=$DEXBENCH_GATE_ROOT/rc-$T0/s$SEED      # worker mode: a gate folder of this job alone
echo "== gate: $([ -n "$TACT" ] && echo "force test ($TACT) with $HAND hands in the scene" || { [ -n "$HAND" ] && echo "self-test with $HAND hands in the scene" || echo "scripted demo"; }) of $T0 with depth  $(date +%T)"
rm -rf "$G"; trial "$T0" "$TF0" "$W0" "$G" --demo; cleanup
if [ ! -f "$G/result.json" ]; then
  echo "-- the demo with depth images produced no result; server log tail:"; tail -40 "$G/robot_server.log" 2>/dev/null
  if grep -q -i "distance_to_image_plane\|data_types\|depth" "$G/robot_server.log" 2>/dev/null; then
    echo "== gate: the log names depth rendering; scripted demo of $T0 without depth  $(date +%T)"
    DEPTH_ARG="--no-depth"
    rm -rf "$G"; trial "$T0" "$TF0" "$W0" "$G" --demo --no-depth; cleanup
  fi
fi
[ -f "$G/result.json" ] || { echo "GATE_FAIL the scripted demo did not run through the server"; tail -40 "$G/robot_server.log" 2>/dev/null; exit 1; }
START_S=$($PY - "$G" <<'PY'
import json, sys
g = sys.argv[1]; t = json.load(open(g + "/trial.json")); r = json.load(open(g + "/result.json")); i = json.load(open(g + "/server_info.json"))
c = i.get("camera_check")
print(f"GATE demo: reason {r['reason']}, score {r['score']}, success {r['success']}, sim time {r['sim_time']} s, start-up {t.get('simulator_startup_s')} s, wall {t.get('wall_s')} s"
      + (f", demo error: {t['demo_error']}" if t.get("demo_error") else ""), file=sys.stderr)
if r.get("n_episodes", 1) > 1:
    print(f"GATE episodes: {r.get('episodes_run')} begun of {r['n_episodes']} (the scene was reset after the first), reasons {r.get('episode_reason')}", file=sys.stderr)
    if (r.get("episodes_run") or 0) < 2:
        open(g + "/gate_fail", "w").write("the scene did not reset for a second episode")
print(f"GATE cameras: depth {i['depth']}, check {c}", file=sys.stderr)
if i["depth"] and (not c or c["share_on_table_top"] < 0.2):
    print("GATE_WARN the camera calibration given to the agent does not put the table where the depth image says it is", file=sys.stderr)
print(f"GATE simulator cameras: {json.dumps(i.get('simulator_cameras'))[:400]}", file=sys.stderr)
import os
if os.path.exists(g + "/selftest.json"):
    st = json.load(open(g + "/selftest.json"))
    print(f"GATE self-test: worst link error {st.get('worst_body_error_m')} m, missing bodies {st.get('missing_bodies')}, score at reset {st.get('score_at_reset')}", file=sys.stderr)
    for k in ("ready", "pose", "fist", "back"):
        if k in st:
            m = st[k]; print(f"GATE self-test {k}: arm tracking {m['arm_tracking_rad']} rad, hand tracking {m['hand_tracking_rad']} rad, score {m['score']}, torques {json.dumps(m['efforts_Nm'])[:300]}", file=sys.stderr)
    if st.get("worst_body_error_m") is None or st["worst_body_error_m"] > 0.01 or st.get("missing_bodies"):
        print("GATE_WARN the simulated hand does not match its description", file=sys.stderr)
if i.get("tactile"):
    if not os.path.exists(g + "/forcetest.json"):
        print("GATE force test: no forcetest.json", file=sys.stderr); open(g + "/gate_fail", "w").write("no force test result")
    else:
        ft = json.load(open(g + "/forcetest.json"))
        pr = ft.get("press") or {}
        print(f"GATE force test ({ft.get('mode')}): free-air peak {ft.get('free_air_peak_N')} N; press pose {ft.get('press_pose')}; at the pose {ft.get('at_press_pose')}", file=sys.stderr)
        print(f"GATE force test press: " + json.dumps({k: v for k, v in pr.items() if k != 'trace'}), file=sys.stderr)
        print(f"GATE force test press trace [target rad, N, measured rad]: {json.dumps(pr.get('trace'))}", file=sys.stderr)
        for ki, res in (ft.get("steps") or {}).items():
            print(f"GATE force loop k_i {ki}: " + json.dumps(res), file=sys.stderr)
        if "five_fingers" in ft:
            print(f"GATE force loop five fingers: {json.dumps(ft['five_fingers'])}", file=sys.stderr)
        if "pinch" in ft:
            print(f"GATE force loop pinch: {json.dumps(ft['pinch'])}", file=sys.stderr)
        print(f"GATE force test: {'pass' if ft.get('pass') else 'FAIL ' + json.dumps(ft.get('failures'))}", file=sys.stderr)
        if not ft.get("pass"):
            open(g + "/gate_fail", "w").write(json.dumps(ft.get("failures")))
print(int(float(t.get("simulator_startup_s") or 300)) + 1)
PY
)
[ -f "$G/gate_fail" ] && { echo "GATE_FAIL: $(cat "$G/gate_fail")"; exit 1; }
START_S=${START_S:-300}
echo "GATE_OK depth=$([ -z "$DEPTH_ARG" ] && echo yes || echo no) startup=${START_S}s job time used ${SECONDS}s | gpu $(gpu)"
if [ "$ONLY" = gateonly ]; then echo "GATE_ONLY: stopping after the gate"; exit 0; fi

# ---- 2. every task at once, one simulator each
TASKS=(); FILES=(); WRAPS=()
while read -r T TF W || [ -n "${T:-}" ]; do
  [ -z "${T:-}" ] && continue
  TASKS+=("$T"); FILES+=("${TF:-task.py}"); WRAPS+=("${W:-}"); T=""
done < "$LIST"
N=${#TASKS[@]}
if [ "$MODE" = seq ]; then
  for i in "${!TASKS[@]}"; do
    T=${TASKS[$i]}
    SEQ_WALL=$(( (LIMIT_S - SECONDS - 240) / (N - i) - 2 * START_S - 60 ))     # the time left, shared by the tasks still to run
    [ "$SEQ_WALL" -gt "$WALL" ] && SEQ_WALL=$WALL
    if [ "$SEQ_WALL" -lt 420 ]; then echo "== SKIPPED $T: $SEQ_WALL s would be left for its session"; continue; fi
    echo "== $T on its own, $SEQ_WALL s of wall-clock  $(date +%T)  (job time used ${SECONDS}s)"
    fresh "$(out_of "$T")" || { echo "   already finished: skipped"; continue; }
    trial "$T" "${FILES[$i]}" "${WRAPS[$i]}" "$(out_of "$T")" --model "$MODEL" --backend "$BACKEND" --timeout "$SEQ_WALL" $DEPTH_ARG; cleanup
    echo "   gpu $(gpu)"
  done
  echo "TRIALS_DONE  $(date +%T)  job time used ${SECONDS}s"; exit 0
fi
PAR_WALL=$(( LIMIT_S - SECONDS - N * STAGGER_S - 3 * START_S - 420 ))     # what is left after staggered, slower start-ups and shutdown
[ "$PAR_WALL" -gt "$WALL" ] && PAR_WALL=$WALL
[ -n "${DEXBENCH_FIXED_WALL:-}" ] && PAR_WALL=$WALL      # worker mode: the session limit never shrinks; a run cut off by the job is run again
if [ "$PAR_WALL" -lt 600 ]; then echo "GATE_FAIL only $PAR_WALL s per task would be left"; exit 1; fi
echo "== starting $N tasks in parallel, $STAGGER_S s apart, $PAR_WALL s of wall-clock each  $(date +%T)"
for i in "${!TASKS[@]}"; do
  T=${TASKS[$i]}; fresh "$(out_of "$T")" || { echo "   $T already finished: skipped"; continue; }
  trial "$T" "${FILES[$i]}" "${WRAPS[$i]}" "$(out_of "$T")" --model "$MODEL" --backend "$BACKEND" --timeout "$PAR_WALL" $DEPTH_ARG > "$LOGS/$T.log" 2>&1 &
  echo "   started $T  $(date +%T)"; sleep $STAGGER_S
done
while [ -n "$(jobs -rp)" ]; do
  sleep 120
  echo "   $(date +%T) running $(jobs -rp | wc -l) | gpu $(gpu) | up: $(for T in "${TASKS[@]}"; do came_up "$T" && printf '%s ' "$T"; done)"
done
wait; cleanup

# ---- 3. tasks whose simulator never came up next to the others: one at a time, if there is time
for i in "${!TASKS[@]}"; do
  T=${TASKS[$i]}
  echo "== $T (parallel run)"; tail -22 "$LOGS/$T.log"
  came_up "$T" && continue
  echo "-- $T: the simulator did not come up in the parallel run; server log tail:"; tail -15 "$(out_of "$T")/robot_server.log" 2>/dev/null
  LEFT=$(( LIMIT_S - SECONDS - 2 * START_S - 300 ))
  if [ "$LEFT" -lt 600 ]; then echo "== SKIPPED $T: $LEFT s left for a session"; continue; fi
  [ "$LEFT" -gt "$WALL" ] && LEFT=$WALL
  echo "== $T on its own, $LEFT s  $(date +%T)"
  rm -rf "$(out_of "$T")"
  trial "$T" "${FILES[$i]}" "${WRAPS[$i]}" "$(out_of "$T")" --model "$MODEL" --backend "$BACKEND" --timeout "$LEFT" $DEPTH_ARG; cleanup
done
echo "TRIALS_DONE  $(date +%T)  job time used ${SECONDS}s | gpu $(gpu)"
