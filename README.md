# dex-agent-bench

A benchmark of coding agents on dexterous manipulation. An agent gets one sentence describing a task, a shell and a robot
client. It then has one attempt to do the task with two arms and two five-fingered hands in simulation, by writing and
running its own code. The setup stays fixed; the agent model is what we compare.

- **Robot:** two 6-joint I2RT YAM arms, each with a 22-joint Sharpa Wave hand, in Isaac Lab-Arena
- **Tasks:** 24, from stacking a cube to snapping a module onto a DIN rail
- **Agents:** any model that runs in Codex CLI or Claude Code, including open-weight models we serve ourselves

## Results

Base v2, 5 runs per task, as of 2026-12-28. A run counts as solved when its final score is 1.0.

| Model | Solved | DexVerse tasks | Robocurve tasks |
|---|---|---|---|
| Astra 6.3 | **89 / 120** | 34 / 35 | 55 / 85 |
| Opus 5.6 | 85 / 120 | 32 / 35 | 53 / 85 |
| Sonnet 5.6 | 58 / 120 | 28 / 35 | 30 / 85 |
| Fable 5.2 | 48 / 120 | 24 / 35 | 24 / 85 |
| Astra 6.0 | 24 / 120 | 19 / 35 | 5 / 85 |

Qwen4-35B-A3B is not listed because its pass is unfinished.

Known issue: in some runs of every model, all three cameras return blank grey images for part of the episode. The cause
is not known yet, and these runs are included in the table.

`reports/astra63_behavior/` describes how Astra 6.3 behaves on the tasks.

## The standard setup (Base v2)

| | |
|---|---|
| Protocol | zero-shot: one scene, one episode, no reset, no practice |
| Given to the agent | the task's instruction, the robot client and its README; no demonstrations or scoring rules |
| Cameras | one overhead, one behind each palm; 640x360 RGB with depth and calibration |
| Touch | contact force on every fingertip; optional fingertip force control |
| Internet | open, but the prompt forbids looking up the task's demonstrations, solutions or source code |
| Simulated time | 60 s on DexVerse tasks; the task's own limit on Robocurve tasks |
| Session | 90 minutes of wall-clock time; the simulator pauses while the model thinks |
| Reasoning effort | medium; high for Qwen, which has no medium |

`dex_agent_bench/configs.py` defines the named configurations. Every run is stamped with the one it used, and the leaderboard shows
one version at a time. Effort is a per-model setting, not part of the configuration.

## Tasks

- **DexVerse (7 tasks, 5 held-out start layouts each):** in `tasks_dexverse/`, imported from the
  [DexVerse](https://github.com/ycyao216/DexVerse) release together with its human demonstrations. Each task's README lists
  its source, licence and what we changed.
- **Robocurve (17 tasks, one start layout, 5 repeats each):** in
  `third_party/benchmark-tasks`, our [fork](https://github.com/tatsukamijo/benchmark-tasks/tree/instruction-fixes) pinned to
  the commit the results use. Where we changed an instruction or a scoring rule, `task.json` says so in `instruction_modified` or
  `metric_modified`.

## Setup

```bash
git clone git@github.com:tatsukamijo/dex-agent-bench.git && cd dex-agent-bench
git submodule update --init third_party/benchmark-tasks third_party/yam-isaac-lab-arena   # tasks and simulator package, about 0.7 GB
git submodule update --init third_party/rax                                                # only for the RAX baseline
```

You also need these, which are not in the repo:

- an [Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena) install (we use `release/0.3.1`); `scripts/isaac_env.sh`
  enters it and expects it in `$ROBOCURVE_ROOT/IsaacLab-Arena`
- the converted YAM + Sharpa robot model and the DexVerse assets
- the agent CLIs (`DEXBENCH_CODEX_BIN_DIR`, `DEXBENCH_CLAUDE_BIN`) and their logins

The job scripts are written for our Slurm cluster and need their paths and accounts changed to run elsewhere. Run results
(`runs/`) are not in the repo either.

## Run it

**One run**, on a machine with a GPU:

```bash
python -m dex_agent_bench.yam_agent_trial --task-dir third_party/benchmark-tasks/tasks/din-rail-mount \
  --out runs/agent_trials/rc-din-rail-mount/my_tag/s1 \
  --hand sharpa --tactile force --timeout 5400 --model gpt-6.3-astra --backend codex
```

For a DexVerse task, point `--task-dir` at `tasks_dexverse/<task>`, add `--sim-time 60` and set `DEXBENCH_DV_LAYOUT` to
3, 7, 11, 15 or 19. Use `--backend claude` for models that run in Claude Code.

**A model's full pass** (120 runs) goes through a queue. `scripts/bench/bench_enqueue_runs.sh` fills it, and
`scripts/bench/bench_pool.sbatch` works through it with several simulators per GPU. `docs/TORCH.md` has the commands we use.

**Dashboard:** `python -m dex_agent_bench.dashboard` builds a static site in `runs/dashboard/` with the leaderboard, every run's
video and transcript, and the configurations.

## Layout

```
dex_agent_bench/     the benchmark
  yam_agent_trial.py   one run: starts the simulator and the agent, then saves the result
  yam_server.py        robot server inside Isaac Lab; yam_sharpa.py and yam_force.py add the hands and force control
  agent_runtime.py     agent container, logins and model endpoints; agent_prompt.py holds the prompts
  configs.py           named configurations and task lists
  dashboard.py         builds the dashboard; behavior.py measures what an agent did in a run
clients/             what an agent gets: a robot client and its README, one folder per robot
tasks_dexverse/      DexVerse tasks and human demonstrations
scripts/
  bench/               run queue, GPU jobs, usage guards
  serving/             serve an open-weight model
  dashboard/           view the dashboard, export run videos
  tasks/               import, replay and debug tasks
experiments/         side studies: pixel code policy, human video, generated video
rax_backend/         RAX baseline, with third_party/rax
third_party/         submodules: Robocurve tasks (our fork), YAM simulator package, RAX
tools/               checks for the robot server, hands and touch sensing; builds the robot model
tests/               quick checks of the repo itself
docs/, reports/      notes and written analyses
```

Run the quick checks with `python -m unittest discover tests`. They need no simulator.

## Other work in this repo

- **RAX baseline** (`rax_backend/`, `third_party/rax`): the [RAX](https://robot-agent-exploration.com/) harness on the
  same robot. `rax_backend/install.sh` sets it up, including our patch.
- **Pixel Code Policy** (`experiments/pcp/`): an agent writes a policy offline from demonstrations.
- **Human and generated video** (`experiments/human_video/`, `experiments/genvid/`): hand motion taken from videos of people.

The MuJoCo project this repo started as is at commit `2a10740`.
