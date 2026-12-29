# Coding-agent mode (protocol 2)

An agent with a shell works a task on the DexJoCo rig (two Panda arms with Sharpa Wave hands) through code and
commands of its own. `dexicl/run_agent_trial.py` runs a trial; `dexicl/agent_prompt.py` holds the system prompts;
`clients/mujoco/` is everything the agent can call. The tool-calling mode (`run_trial.py`, `move_to`) is unchanged.

## Zero-shot trial (default)

The agent is told the task as one sentence, the `instruction` of `tasks/<task>/task.json` (see `tasks/README.md`): what
has to be achieved, with no scene description, object dimensions or advice on how to do it. The rest of the prompt
states what it has access to, the limits, how the episode ends and the robot's layout.

One scene (layout seed `--seed`), no practice, no reset, no demonstrations. The agent runs in an Apptainer container
(`--contain`) with Bash, Read, Write, Edit, Glob and Grep (Claude Code) or the Codex shell; web tools and subagents are
off in both. It reaches the robot through a socket to `dexicl.robot_server`, writes and runs whatever it likes, and
iterates until it calls `done` or `give_up`, or the episode's simulated time (`--sim-time`, default 180 s; only robot
motion counts) is used up. The task's scorer then judges the scene as it stands; the agent's claim is not used.
Limits on the session: `--timeout` wall-clock seconds (default 7200) and `--max-turns` (600).

`trial.json`: `success`, `test_success`, `episode_results`, token usage, `code_files`. One session per seed gives
independent zero-shot samples (`scripts/mujoco/agent_trials.sbatch pick <tag> "1 3 5"`). `--episodes N` > 1 puts N scenes in
one session as protocol 1 did; the later ones then benefit from the earlier ones and are not zero-shot.

Compared with protocol 1 (the runs of 2026-10-20/21 under `/scratch/tk3817/vitra/outputs/agent_trials`: three scenes
per session, 256 px images, no calibration, retrieval required by the prompt), the agent now gets the things in the
table below and a prompt written for this mode. Numbers are not directly comparable.

## Policy mode (optional, `--mode policy`)

Not the default and never run with a model. A practice phase (`--practice-time`, default 1200 simulated seconds) with
`reset()` and `score()`, after which `clients/mujoco/run_policy.py --eval` runs the agent's `/workspace/policy.py` without
it on `--eval-seeds` (fresh server, no reset or feedback, a container without the agent binary or credentials, one
process per episode). Logs in `<out>/eval/`; `trial.json` gets `policy_eval`. The agent-side calls are documented in
`clients/mujoco/PRACTICE.md`.

`--workspace-from <trial dir>` (either mode) starts from an earlier trial's workspace files.

## What the agent is given

Each of these changes what a result means; all are written to `config.json` under `agent_given`.

| switch (environment) | default | what it gives |
|---|---|---|
| `DEXICL_FEEDBACK` | `full` | what the message at the end of an episode reports (and `score()` in policy mode): the scorer's quantities (for pick: clearance, held, upright, success), `success`: the verdict only, `none`: nothing. In a one-scene zero-shot trial the message arrives after the scene is scored, so it cannot help. Object poses are never reported |
| `DEXICL_AGENT_CAMERA_INFO` | `1` | pinhole intrinsics in `spec()` and every camera's pose in each observation |
| `DEXICL_AGENT_DEPTH` | `1` | `observe(depth=True)`: metric depth per camera |
| `DEXICL_AGENT_CONTACTS` | `named` | `state['contacts']`: which robot link touches which body, with force. `none` leaves the fingertip forces only |
| `DEXICL_AGENT_IMG` | `448` | camera side in pixels (protocol 1: 256) |

Protocol 1 gave none of the first four: its agent fitted the fixed camera by hand in the first episode.

## Robot API changes since protocol 1

* `command(..., stop_on=...)` and `move_cartesian(...)`: guarded motions (stop on fingertip force or summed contact
  force) and straight-line moves of the grasp site. A straight-line move is executed and logged as joint-linear pieces
  of 0.2 s, so the log replays exactly.
* `ik` returns `reachable`, `limit_margin_rad` and `joint_travel_rad`, pulls weakly toward the home posture in the null
  space, and falls back to the home posture and variations of it when the local solve fails.
* One motion is at most 10 s and never runs past the phase's time budget.
* The end of an attempt cannot hang the session: scoring and the reset are each guarded, and a reset that raises
  rebuilds the scene. (The first protocol-1 trial was stuck in episode 1 by an IK failure inside the episode end.)
* The message at an episode boundary reaches the agent (`obs.message`, `obs.feedback`); in protocol 1 it was
  overwritten by the next observation's text.
* The experience database is off unless `--prior-port` is given; its client lives in `clients/mujoco_experience/` and is
  only mounted then. The prompt does not mention it otherwise.
* The agent's and Codex's login files are copied into the container's home at launch and deleted when the session
  ends, before the policy is evaluated. The agent can still read them while it runs.

## Fingertip force control and stepping (2026-12-02)

* `set_fingertip_force(side, {finger: newtons})`: a force loop per fingertip after CARD (arXiv:2610.36539, Sec. 3.4): an
  integral admittance on the fingertip pad's normal-force error closes the finger along its flexion joints on top of the
  commanded joint targets, plus a Jacobian-transpose feedforward torque while in contact. 100 Hz, inside every later
  motion. `dexicl/force_control.py` documents the law and where the gains differ from the paper (this hand's joint gains
  are 3-13 N·m/rad). `tools/agent_force_check.py`: 3 N and 6 N targets are held to about 0.2 N on the can, and a
  force-controlled grip holds it through a 20 cm lift.
* Stepping fix (`"stepper": 2` in every log entry): the old loop stepped the physics once per arm, so one control tick
  was 0.1 s of physics, not 0.05 s. Every "1 s" of motion took 2 s, the simulated-time budget bought twice its nominal
  time, joint speed limits were half their stated values, and the videos played at double speed. Runs before this
  (all of protocol 1 and the first four zero-shot runs of 2026-12-02) have entries without `stepper` and replay with
  the old loop. Results across the change are not directly comparable: 180 s is now 180 s.

## Checks (no agent, one process; fine on a login node)

```bash
export DEXICL_TASK=pick MUJOCO_GL=egl VITRA_ROOT=/scratch/tk3817/vitra PYTHONPATH=$PWD
python tools/agent_harness_check.py /scratch/$USER/claude_tmp/agent_check   # calibration vs ground truth, guarded moves, phases, error survival, exact replay
python tools/agent_eval_check.py /scratch/$USER/claude_tmp/agent_eval       # the reference solution through the policy-mode evaluation path
python tools/agent_force_check.py /scratch/$USER/claude_tmp/agent_force     # fingertip force control: tracking, a force-held lift, exact replay
python -m dexicl.run_agent_trial --out /scratch/$USER/claude_tmp/agent_dry --dry-run   # prompt, config and agent command
```
`dexicl/ref_policies/pick.py` is a reference solution of the pick task that uses only the agent's API (depth
localisation, thumb-post top grasp, contact check, retry). It is not shown to the agent.

Launcher: `sbatch scripts/mujoco/agent_trials.sbatch pick <tag> "1 3 5"` (one zero-shot session per seed).
