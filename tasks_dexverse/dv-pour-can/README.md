# dv-pour-can: DexVerse FunctionalPourCan with its human teleop demos

Source: DexVerse release, collection `cross_20`, task `Dexverse-FunctionalPourCan-v0`, robot `floating_sharpa_right`:
20 demos teleoperated by a person, all successful in the source simulator.
Demonstrations and assets: CC BY 4.0, "DexVerse Project Contributors" (huggingface.co/datasets/dexverse/DexVerse_release).
Task code: BSD-3-Clause (github.com/ycyao216/DexVerse, revision 30cc673): `tasks/config/functional/pour_can_cfg.py`,
`tasks/config/functional/base_cfg.py` (`FunctionalPourEnvCfg`), `tasks/mdp/terminations.py`
(`lift_and_tilt_with_contact_zones`).

- `task.py`, `task.json`: the task for our simulator (success test copied from the source, see below).
- `layouts.json`: where the can (`object`), the bowl (`bowl`) and the source's hidden goal prim (`success_marker`) start
  in each of the 20 demos, in our world frame. `DEXBENCH_DV_LAYOUT=k` starts the task from demo k's layout.
- `demos/demo_NN.npz`: demo NN on our robot at 20 Hz (fields in `scripts/tasks/dexverse_convert.py`): right tool point pose,
  22 finger joints (measured and commanded), fingertip points, arm joints by inverse kinematics, object poses.
- `demos/demo_NN.steps.jsonl`: the same motion as joint-target commands, for `scripts/tasks/dv_demo_replay.sbatch`.
- `demos/index.json`: source episode, length and reachable share of every demo, and the scene shift
  (`scene_shift_m`: +0.50, -0.20, +0.1475 m).

## Objects

| name | file (under DexVerse `core_assets/`) | scale | mass | friction | body | collider |
|---|---|---|---|---|---|---|
| `object` | `ycb/005_tomato_soup_can/tomato_soup_can.usd` | 1.0 | 0.3 kg | 0.5 / 0.5 | loose | the file's own (mesh, convex decomposition) |
| `bowl` | `synthesis/Bowl_B0888F8FR2_SpiralCenter_1_TU/model_Bowl_B0888F8FR2_SpiralCenter_1_TU_69323.usd` | 1.5 | 1.0 kg (no effect) | simulator default | kinematic | the file's own (mesh, convex decomposition) |

The can's origin is not its centre: with the start orientation its top end is 43 mm above the origin and its base 59 mm
below. Its axis is the file's y axis; local -y points out of the top end.

## Success test

All four at the same step (the source's `lift_and_tilt_with_contact_zones` with this task's parameters):

1. lift: can origin z >= configured start height + 0.2 m = 0.7475 + 0.05 + 0.2 = 0.9975 m;
2. tilt: angle between the can's local (0, -1, 0) and world +z >= 100 degrees;
3. place: the point (0, -0.0475, 0) in the can's frame (on the can's axis, 4.5 mm beyond its top end) is within
   0.10 m, horizontally, of the goal prim, which is at the bowl's centre;
4. forbidden zone: no fingertip point of either hand inside the disc fixed to the can's top end (centre (0, -0.048, 0)
   in the can's frame, radius 30 mm, 10 mm thick, axis along the can's axis). In the simulator only: the CPU check
   has no fingertip points and evaluates 1 to 3.

`scripts/tasks/dv_task_check.py dv-pour-can` evaluates this on the recorded object states: false at frame 0 and true at the
last frame in all 20 demos. In 19 demos it is true for the last 3 or 4 frames only, which matches the source recorder
(`scripts/record_demos.py`, `--num_success_steps` default 10) stopping after 10 consecutive successful steps at 60 Hz.
In demo 15 (106 frames) it is true at frames 73 to 75 (0.15 s, about 9 source steps), false while the can sinks below
the lift height, and true again at frames 102 to 105.

## Differences from the source

- Forbidden zone: ported. The source requires that no fingertip link origin of the hand lies inside a disc fixed to
  the can's top end (a position test, not a contact test). `task.py` applies the same test (`zone_violated`) to the ten
  fingertip-link origins of both hands (the source has one hand), read from the simulator each control step by a dvkit
  `on_step` callback; if they cannot be read, the server log gets a `DV_ZONE_GATE ERROR` line and no step counts as a
  success. Not yet run in our simulator. The `fingertips` points in `demos/*.npz` are never inside the zone; they are
  the same points as the source hand description's fingertip link origins (compared by forward kinematics).
- Goal marker. The source's `success_marker` is a 10 x 10 x 120 mm green box with `visible=False` and no collision,
  at the bowl's xy, 0.2 m above the can's configured start height; the optional progress sphere is off
  (`pour_show_progress_marker = False`). Nothing is drawn in the source, so nothing is drawn here; `task.py` reads its
  recorded position from `layouts.json` as the constant `GOAL_XY`. It equals the bowl's xy in all 20 layouts.
- Hold time. The source ends the episode on the first step the test is true (60 Hz steps); here the test runs once per
  20 Hz control step and must be true for `SUCCESS_HOLD_S = 0.15` s (3 steps in a row).
- Friction. The source config sets `object_static_friction = object_dynamic_friction = 2.5` for the can, but in the
  functional task family these values are passed to `build_object_cfg_from_usd`, which ignores them; the event that
  applies them exists only in the grasping family. The demos were therefore recorded with Isaac Lab's default material
  (0.5 / 0.5, the defaults of `RigidBodyMaterialBaseCfg` in the installed isaaclab, which `SimulationCfg.physics_material` uses), and `task.py` uses 0.5 / 0.5 (`CAN_FRICTION`; the
  declared value is kept as `CAN_FRICTION_DECLARED`). The bowl, table and hand materials are this simulator's.
- Start height. The source places the can's origin 0.05 m above the table (`CAN_HALF_HEIGHT_EST`), but its base is
  0.059 m below the origin, so it starts about 9 mm inside the table top and is pushed out: in the demos the origin is
  at z 0.7975 at frame 0 and rests at 0.8068 from frame 3. `task.py` keeps the recorded start pose. The push-out speed
  depends on the simulator (the can has dvkit's default depenetration cap, 1 m/s); how the can settles here has not
  been run.
- Lift reference. As in the source, the lift is measured from the configured start height (0.7975), not from where the
  can rests (0.8068): the can has to rise 0.191 m from rest.
- Randomisation. The source resamples per reset: can x in [-0.15, 0], y in [-0.15, 0.15] about the table centre, no
  yaw; goal and bowl x in [0, 0.15], y in [-0.15, 0.15], at least 0.10 m from the can. Here the layout is one of the 20
  recorded ones.
- Solver settings. The source gives both objects 16 position and 0 velocity solver iterations at 120 Hz physics with 2
  physics steps per source step. `task.py` leaves dvkit's defaults on both: 16 position / 1 velocity iterations,
  max depenetration velocity 1 m/s, contact offset 2 mm with rest offset 0. So the velocity iterations differ (1 here,
  0 in the source); the physics step is this simulator's.
- Out-of-bounds termination (can outside the 1.5 m table footprint, or its z outside [-0.2, 1.5] m in the source
  frame, where the table top is at 0.6), rewards (fingertip distance, lift while grasping, tilt), observation terms (goal position, can top-end point
  and axis, fingertip contact sensors) and the object-pose command: not ported.
- Robot. The source hand floats freely; here it is on a 6-joint arm, and the arm joints in `demos/` are computed.
  The arm reaches every frame (`reachable_share` >= 0.999) of 10 of the 20 demos; lowest share 0.756, median 0.9925.
  Replaying a demo on our robot need not succeed: our arm tracks the wrist path with its own lag and our contact
  parameters differ.
- `distance()` is ours; the source has no distance measure.

Not yet run in our simulator: only the CPU check on recorded states has been done. Unverified there: how the can
settles from its start pose inside the table top, its grip and slip with friction 0.5, and that the bowl's collider
leaves it hollow.

Nothing in this folder is given to an agent by the existing run scripts.
