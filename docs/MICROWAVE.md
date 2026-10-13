# Microwave task (DexJoCo-X scene, human teleop demos)

Second task of the ICL study: **"Put the hot dog in the microwave, close the door, and press the START button."**
Bimanual, multi-stage, contact-rich (door hinge, 1 kg-class articulated object, button press). Demonstrations are
*human teleoperation* episodes from the DexJoCo-X dataset (Rokoko gloves + Vive trackers, recorded in MuJoCo),
not a scripted policy. Protocol (observation format, move_to / done / give_up tools, 56-dim action space, demo
format) is unchanged from the can task (docs/PROTOCOL.md); the rig differs.

## Rig
- Scene = DexJoCo-X `benchmark7_v3_bimanual_microwave_cook_sharpa_wave.xml` used as is: two Franka Panda arms
  (bases at (-1.05, -0.32, 0.924) and (-1.05, 0.40, 0.924) world), Sharpa Wave hands from Sharpa's upstream MJCF,
  RoboCasa microwave (door hinge on the +y edge, range [-1.6, 0] rad, damping 2, frictionloss 2), hot dog, table.
  We adopted their Panda scene instead of our xArm7 rig because the demos were recorded in it; the action space is
  the same (grasp-point pose + 22 finger joints per hand).
- Patches applied at load (`dexicl/mw_env.py:patched_xml`): Panda torque actuators -> stiff position actuators
  (kp 18000/14000, kv 225/175, Panda force limits), a `grasp_site` per hand (same palm point as the can task), a
  visible green pad on the START key, `integrator=implicitfast` (explicit Euler chatters on the stiff wrist joint).
- Executor: mink IK on the grasp site (20 Hz), joint targets ramped over the 0.002 s physics substeps with 0.03 s
  velocity lead; 0.1 s control steps, 0.02 m / 0.15 rad / 0.4 rad(finger) per step, 2-30 steps per call, approver
  clamps 0.25 m / 1.0 rad per call and the per-dim bounds in `dexicl/actions.py` (microwave: no pitch clamp).
- Task frame shared by both hands: origin on the arm rail at base height; x forward, y left, z up. Start orientation
  (yaw = pitch = roll = 0) is the Panda home: palm down, fingers forward.
- Layout randomisation = DexJoCo's reset, draw for draw from `np.random.seed(seed)`: table height +[0, 5] cm (moves
  table, microwave and hot dog), hot dog x in [-0.35, -0.25], y in [-0.4, -0.3] (world), yaw +-20 deg.
- Success (DexJoCo rule, latched): START button touched while the door is closed (|angle| < 0.01 rad) and the hot dog
  is inside the interior box (1 cm margin); `done` is scored on that latch plus door closed and hot dog inside.
- Observation: `front_cam` (DexJoCo's fixed `back` camera, 45 deg fov) | `left_cam` | `right_cam` (DexJoCo wrist
  cameras), 256 px tiles, plus the same state text as the can task.

## Demonstrations (`dexicl/mw_demos.py`)
Source: `data/dexjoco/bimanual_microwave_cook/sharpa_wave/scene_000..004/native.npz` (DexJoCo-X, CC BY-NC-SA 4.0).
All 50 Sharpa episodes of this task share one start pose and one length (451 frames at 20 Hz; source 460) and
differ by 2-7 cm, so they appear to be re-executions of one human demo over 50 seeded layouts (inferred; the manifest does not say).
1. Frame conversion: flange pose (`attachment_site`) -> grasp-site pose via the fixed hand transform, finger
   actuator targets from `action[:, side, 6:28]` (measured finger states do not hold the grasp).
2. The recordings stop at the first START contact; the final approach is extrapolated for 6 frames (0.3 s).
3. Chunking: Ramer-Douglas-Peucker on the 56-dim trajectory (tolerances 6 cm / 0.6 rad / 0.6 rad finger, <= 6 s of
   source motion per chunk, <= 0.225 m / 0.9 rad per hand per call) -> 22-23 move_to calls per demo.
4. Re-execution through `MicrowaveEnv.execute` with an observation saved before every call; templated phase notes
   from door angle, hot dog contact / height / inside and finger closure. Only demos that pass the success rule are kept.
5. In prompts, images are kept for at most 48 demo decisions in total (evenly spaced; 16 per demo at k = 3, i.e. 15 decisions
   plus the final observation) so a 50-call rollout stays under the API's 100-image cap. This deviates from the task-1 protocol,
   where every demo decision carried an image; the state text is kept for every decision.

## Validation gates (2026-10-13)
| Gate | Result |
|---|---|
| Scene compiles, stored wrist pose identified | flange site FK at Panda home = `state[0, :, 0:7]` to 1e-4 |
| Seeded layout reproduces the dataset video | frame-0 render vs `front.mp4` MAE 3.4 (nominal layout 16.6 / 6.5) |
| Raw 20 Hz replay (stiff position control) passes the DexJoCo success rule | 8/8 episodes (scene_000..007), tracking error 4 mm mean / 10 mm max; 2/5 without the press extrapolation |
| Chunked demo (22-23 move_to calls) passes the success rule | 5/5 (scene_000..004) |

## Pilot (2026-10-13, 40-call budget)
- k=3, seed 1: **fail (give_up at call 28)**. The left hand opened the door by call 8 by following the demo (door reached
  0.98 rad), then four right-hand grasp attempts failed: the thumb pinned the hot dog to the table (75-156 N) while the
  fingers curled above it, so it slipped on every lift. The model's own hindsight: the trial's table is higher than in two
  of the three demos, so the demo's grasp height puts the palm on the hot dog; it also found the right arm's reach limit.
  Cost: 142k-token initial prompt, 4.9M cache-read, 41k output tokens, 475 s, about 4-5 % of a five-hour window.
- Consequence: call budget raised to 50 for this task (a faithful demo copy already needs 22-23 calls) and the sweep
  reduced to k in {0, 3} x seeds 1-6 to stay within the plan limits; stage-wise progress (`dexicl/mw_stages.py`:
  door opened, hot dog lifted, inside, START pressed) is reported next to the binary success.

## Results
See `docs/RESULTS_MICROWAVE.md`: k=3 2/6 success (door opened 6/6, hot dog lifted 5/6, inside 3/6), k=0 0/6 (door opened 1/6),
nearest-demo replay baseline 2/6 (door 6/6, inside 3/6).

## Commands
```bash
export MUJOCO_GL=egl DEXICL_TASK=microwave
python -m dexicl.mw_demos --scenes scene_000 scene_001 scene_002 scene_003 scene_004   # -> data/demos_microwave
python -m dexicl.run_trial --out runs/mw_pilot/k3_s1 --seed 1 --k 3                      # one Fable trial
python -m dexicl.run_sweep --exp runs/mw_main --ks 3 0 1 --seeds 1 2 3 4 5 6 7 8 9 10     # sweep (k in {0,1,3})
```
Trial seeds (1..10) sample new layouts; demo scenes use the DexJoCo seeds, so no overlap.
