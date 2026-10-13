# Evaluation protocol

This test bed measures the in-context learning ability of a vision-language model (VLM) on
high-dimensional dexterous manipulation. The interaction protocol mirrors the `agent` policy of the
inspect-robots framework as seen in the referenced transcript
(`openai.robocurve.org/gpt-6-astra/runs/transcripts/rig-4_2da7cfde`, embodiment `yam_arms`, policy
model `claude-fable-5`, 20-call budget, `move_to`/`done`/`give_up` tools). Deviations are listed at the end.
This file describes task 1 (can pick-and-place on the xArm7 rig). Task 2 (microwave, DexJoCo-X Panda scene, human
teleop demos) keeps the same protocol and is described in `docs/MICROWAVE.md`.

## Rig

* Two UFactory xArm7 arms on a rail at the rear edge of a 0.9 x 1.2 m table, bases 0.70 m apart,
  each carrying a 22-DoF Sharpa Wave hand (MuJoCo Menagerie models) on a 90-degree bracket
  (fingers perpendicular to the flange).
* Object: an upright red can (radius 2.6 cm, height 10 cm, 100 g). Target: a blue 12 x 12 cm pad per side.
* Cameras (224 x 224 each, tiled into one labelled image per observation):
  `top_cam` (fixed overhead), `left_cam` / `right_cam` (wrist-mounted, looking over the palm).
* Control: 10 Hz decision steps (0.1 s), 2 ms physics. Arm Cartesian targets are tracked by a
  differential-IK layer (mink); finger joints by position actuators.

## Task

"Pick up the red can and place it upright on the blue square target pad. Use your {side} arm and
hand only; keep the other arm where it is." The can spawns uniformly in a 19 x 19 cm region on the
assigned hand's side with random yaw; the target pad is fixed. Test seeds 1-10 (odd = right hand,
even = left hand); demo seeds 101-106 (both hands). Demo and test initial configurations are disjoint.

## Action space (56 dims, all required per call)

`move_to(targets, note)` with `targets` a dict of all 56 dimension names:
`{left,right}_{x,y,z,yaw,pitch,roll}` (absolute grasp-point pose in each arm's base frame; angles
relative to the trial start orientation) and `{left,right}_<22 Sharpa joints>` (absolute joint
positions, rad). Omitted dims are rejected (no motion, the call still counts). The approver clamps
targets to bounds, limits each call to 0.25 m / 1.0 rad of travel, and interpolates over 2-8 steps
(+2 settle steps). `done(summary, hindsight)` / `give_up(reason, hindsight)` end the trial.

## Observation

Text: instruction, arm joint positions, grasp-point poses (`eef_state`), 22 finger joint angles per
hand, arm joint efforts, per-fingertip tactile normal force; plus one tiled camera image. The step-0
observation is in the first user message, later ones are returned in the `move_to` tool result.

## In-context demonstrations

k in {0, 1, 3, 5}. Each demo is an expert episode on the same hand with a different can position,
presented step by step in exactly the live format: observation text + tiled image, then the expert's
`move_to({"targets": {...56 dims...}, "note": "..."})` and the execution report, ending with the
final observation and `done(...)`. Demos are recorded from a scripted policy (side power grasp).

## Scoring

At `done` / `give_up` / budget exhaustion the simulator settles 1 s and scores success iff the can's
centre is within 5 cm (xy) of the target pad centre, its height is below 8 cm (resting), its speed is
below 5 cm/s, it is upright (axis within ~37 degrees of vertical), and no hand geometry touches it
(released). If the model stops without calling done, the logged actions are replayed deterministically
and scored the same way.

## Budget and model

Policy model: `claude-fable-5-1`, effort `medium`, through headless Claude Code (`claude -p`, Max
subscription) with the sim exposed as an MCP server; 35 LLM calls per trial.

## Baselines

* Scripted expert on the test seeds (upper bound).
* Nearest-demo open-loop replay: replay the action sequence of the demo (same hand) whose initial
  can position is closest to the trial's.

## Deviations from the referenced transcript

| Item | Transcript | Here | Why |
|---|---|---|---|
| Embodiment | 2 x 6-DoF yam arms + parallel grippers | 2 x xArm7 + Sharpa Wave hands | the study's purpose |
| Action dims | 14, partial targets allowed | 56, all required | user choice: test high-dim output |
| LLM budget | 20 calls | 35 calls | dexterous grasp needs more decisions |
| Images | 3 separate images per obs, image_horizon 2 | 1 tiled image per obs, no eliding | API cap of 100 images/request; Claude Code keeps history |
| Demos | none (prior_learnings only) | k expert demos in the first user message | the study's purpose |
| Scoring | human operator judgement | programmatic | reproducibility |
| Simulator | real robot | MuJoCo | n/a |
