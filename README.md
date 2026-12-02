# dex_icl_vlm — in-context learning of dexterous bimanual manipulation with a VLM

Can a current vision-language model (Claude Fable 5.1) drive a 44-DoF pair of Sharpa Wave hands on two
arms from a handful of expert demonstrations given purely in context? This repo contains a MuJoCo test
bed (two xArm7 + Sharpa Wave hands, pick-and-place of a can), a scripted expert that records demos, and an
evaluation harness that runs the VLM as a closed-loop tool-calling policy through headless Claude Code.

See `docs/PROTOCOL.md` for the full protocol and `docs/RESULTS.md` for results of task 1 (can pick-and-place).
Task 2, a bimanual microwave task on the DexJoCo-X scene with *human teleop* demonstrations, is described in
`docs/MICROWAVE.md`, results in `docs/RESULTS_MICROWAVE.md` (dataset search that led to it: `docs/DATASET_SEARCH.md`).
Select it with `DEXICL_TASK=microwave`.

## Layout

```
dexicl/scene.py       MjSpec assembly: table, arms, hands (bracket mount), can, target pads, cameras
dexicl/env.py         SharpaBimanualEnv: IK Cartesian control (mink), finger control, approver, observations, scoring
dexicl/actions.py     the 56-dim action space (names, bounds)
dexicl/scripted.py    scripted expert (side power grasp)
dexicl/demos.py       record expert demos; format them as prompt blocks
dexicl/prompts.py     system prompt / embodiment notes / tool descriptions (mirrors inspect-robots' agent policy)
dexicl/mcp_server.py  MCP stdio server exposing move_to / done / give_up over one env instance
dexicl/run_trial.py   one trial: builds the prompt, launches `claude -p`, parses the stream, scores
dexicl/run_sweep.py   k x seeds sweep with worker pool, rate-limit throttling and aggregation
dexicl/baselines.py   scripted expert + nearest-demo replay baselines
dexicl/viewer.py      HTML transcript per trial + experiment index
dexicl/tasks.py       task switch (DEXICL_TASK=can|microwave): env class, cameras, demo dir, call budget
dexicl/mw_env.py      MicrowaveEnv: DexJoCo-X Panda + Sharpa scene, same IK/approver/observation protocol
dexicl/mw_demos.py    convert DexJoCo-X human teleop episodes into chunked move_to demos (data/demos_microwave)
data/demos/           recorded demos (symlink to /kadokawa-share/kamijo/dex_icl_vlm/data)
runs/                 trial logs (symlink to /kadokawa-share/kamijo/dex_icl_vlm/runs)
```

## Coding-agent mode

`python -m dexicl.run_agent_trial` gives an agent a shell and a joint-level robot API (calibrated cameras, depth,
guarded and straight-line motions) on one scene, zero-shot: it writes and runs what it likes until the task is done.
See `docs/AGENT.md`.

## Setup

```bash
uv venv --python 3.11 .venv && . .venv/bin/activate && uv pip install -e .
# MuJoCo Menagerie (sparse): third_party/mujoco_menagerie with sharpa_wave, ufactory_xarm7, ...
export MUJOCO_GL=egl
```

## Reproduce

```bash
python -m dexicl.demos --seeds 101 102 103 104 105 106 107 108      # expert demos, both hands
python -m dexicl.baselines --seeds 1 2 3 4 5 6 7 8 9 10 --ks 1 3 5    # scripted + replay baselines
python -m dexicl.run_trial --out runs/x/k3/s01_right --seed 1 --side right --k 3   # one VLM trial
python -m dexicl.run_sweep --exp runs/fable_main --ks 3 0 5 1 --workers 2          # the sweep
python -m dexicl.viewer runs/fable_main                                           # HTML transcripts
```

The VLM is called through `claude -p` with the user's claude.ai login (the harness strips
`ANTHROPIC_API_KEY` from the child environment), so trials consume the subscription's usage windows;
`run_sweep` pauses on the five-hour window and stops on the seven-day window.
