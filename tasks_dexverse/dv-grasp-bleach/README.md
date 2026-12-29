# dv-grasp-bleach: DexVerse GraspBleach with its human teleop demos

Source: DexVerse release, collection `cross_20`, task `Dexverse-GraspBleach-v0`, robot `floating_sharpa_right`:
20 demos teleoperated by a person, all successful in the source simulator (`demos/index.json` names the source episode
of each). Demonstrations and assets: CC BY 4.0, "DexVerse Project Contributors"
(huggingface.co/datasets/dexverse/DexVerse_release). Task code: BSD-3-Clause (github.com/ycyao216/DexVerse, revision
30cc673): `tasks/config/functional/grasp_bleach_cfg.py`, `tasks/config/functional/base_cfg.py` (`FunctionalPourEnvCfg`),
`tasks/mdp/terminations.py` (`lift_and_tilt_with_contact_zones`).

- `task.py`, `task.json`: the task for our simulator (success test ported from the source, see below).
- `layouts.json`: where the bottle (`object`) and the goal (`success_marker`) start in each of the 20 demos, in our world
  frame. `DEXBENCH_DV_LAYOUT=k` starts the task from demo k's layout.
- `demos/demo_NN.npz`: demo NN on our robot at 20 Hz (fields in `scripts/tasks/dexverse_convert.py`): right tool point pose,
  22 finger joints (measured and commanded), fingertip points, arm joints by inverse kinematics, bottle and goal poses.
- `demos/demo_NN.steps.jsonl`: the same motion as joint-target commands, for `scripts/tasks/dv_demo_replay.sbatch`.
- `demos/index.json`: source episode, length and reachable share of every demo, and the scene shift (`scene_shift_m`).

Nothing in this folder is given to an agent by the existing run scripts.

## The task

Despite its name, the source task is a pour-style task, not a lift-to-a-point task. One bleach bottle
(`synthesis/Bleach_1/model_Bleach_1_69323.usd`, scale 1.7, 1.0 kg; 41 cm tall, about 18 cm wide and deep, origin at the
centre of its base, base-to-cap axis = local -y) stands upright on the table. Success on a step needs all of:

1. lift: the bottle's origin is at least 0.30 m above its spawn height (table top + 0.01 m);
2. tilt: the angle between the bottle's local (0, -1, 0) axis and world +z is at least 100 degrees;
3. goal: the point (0, -0.4, -0.03) of the bottle's frame (the cap) is within 0.02 m of the goal marker, horizontally;
4. forbidden zone: no fingertip link origin of either hand is within 0.035 m of that same cap point (in the simulator
   only: the CPU check has no fingertip points and evaluates 1 to 3).

The goal marker's height and orientation are not tested by the source.

## How high the goal is, and reach

Our arm reaches every frame (`reachable_share` >= 0.999) of none of the 20 demos: the share is 0.555 to 0.835, median
0.711 (`demos/index.json`). The bottle has to be carried high.

- Goal marker: 0.310 m above our table top (z 1.0575) in every one of the 20 layouts (min = max; the source places it
  at spawn height + 0.30 m and randomises only x and y). Horizontally it is at x 0.35 to 0.74, y 0.00 to +0.40.
  The bottle starts at x 0.47 to 0.64, y -0.39 to -0.01.
- What the lift test requires: the bottle's base centre at least 0.310 m above our table top.
- Where the demos actually ended: base centre 0.416 to 0.600 m above the table top, cap point 0.199 to 0.346 m above
  it (the bottle is held upside-down-ish, tilt 102 to 145 degrees, so the base is the highest part).

## Differences from the source

- Fingertip forbidden zone: ported. The source fails any step on which one of the hand's fingertip bodies is inside
  a 35 mm sphere around the cap point (a geometric test on body positions, not contact sensing). `task.py` applies the
  same test (`zone_violated`) to the ten fingertip-link origins of both hands (the source has one hand), read from the
  simulator each control step by a dvkit `on_step` callback; if they cannot be read, the server log gets a
  `DV_ZONE_GATE ERROR` line and no step counts as a success. Not yet run in our simulator. In the 20 demos the nearest
  fingertip point at the last frame is 89 to 133 mm from the cap point (measured on the converted `fingertips`), so
  the gate was not what decided them.
- Goal marker shown. The source's `success_marker` is a 1 x 1 x 12 cm cuboid spawned with `visible=False`, kinematic,
  collision off, and the tilt-progress sphere is off by default (`pour_show_progress_marker = False`); the goal reaches
  a policy only as the observation `goal_pos_b`. Here it is drawn as a green ball of radius 2 cm (our choice of shape
  and size; the colour is the source marker's), non-colliding, and the instruction states the goal in words.
- Friction. The source config declares bottle friction 2.5 / 2.5 with combine mode "average"
  (`grasp_bleach_cfg.py:40-42`), but `build_object_cfg_from_usd` (`functional/base_cfg.py:113-153`) accepts these
  arguments and never uses them, no physics-material event exists for the functional tasks, and the USD file binds no
  physics material. So the source bottle ran with its simulator's default material (0.5 / 0.5, as for dv-pour-can and
  dv-hammer-strike). `task.py` sets that explicitly, `friction=(0.5, 0.5)`. The declared 2.5 is NOT applied here
  either; pass `friction=(2.5, 2.5)` to `usd(...)` if the declared value is wanted instead.
- Contact parameters. The bottle has dvkit's defaults: contact offset 2 mm, rest offset 0, max depenetration velocity
  1 m/s, 16 position / 1 velocity solver iterations. The source sets none of the first three; it sets 16 position
  iterations (same) and 0 velocity iterations (1 here). Physics runs at our simulator's step, not the source's 120 Hz.
- Success timing. The source evaluates success every control step at 60 Hz and its demo recorder ends a demo after 10
  successful steps in a row (0.167 s). Here it is evaluated at 20 Hz with `SUCCESS_HOLD_S = 0.15` (3 steps); the source environment itself ends on the first
  successful step, and whether the release was recorded with the recorder's default of 10 is not stated in it. On the
  recorded states the ported test is false at frame 0 and true at the last frame for all 20 demos; in 17 it first turns
  true 3 or 4 frames before the end, in demos 5, 10 and 16 it also flickers true for 1 to 3 frames earlier (the cap
  passing within 2 cm of the goal) before the final run.
- Randomisation. The source draws the bottle's start (x 0.1 to 0.3, y -0.4 to 0 from the table centre, turned
  150 degrees +- 0.3 rad about its own long axis) and the goal's x, y (0 to 0.4 each) at every reset. Here there are 20
  fixed layouts, the starts of the 20 demos; object jitter is off for dvkit objects.
- Goal position source. The source reads the marker's live pose each step; `task.py` uses the layout's marker
  position as a constant (the recorded marker does not move in any demo), so scoring does not depend on the simulator
  returning a state for the drawn-only ball.
- Cap point. The source calls (0, -0.4, -0.03) a placeholder for the spout. Checked against the mesh: the top 3 cm of
  the scaled model is centred at local x -0.003, z -0.024 and is 7 cm across, so the scored point is on the cap.
- Start orientation. Taken from the recorded demo start (layouts.json), not recomputed from the config
  (`BLEACH_ROT_INIT` there is a scipy x, y, z, w quaternion used as w, x, y, z).
- Hand and arm. The source hand floats; ours is on a 6-joint arm with limited reach (above).
- Scene. One rigid shift of the source scene (+0.35, 0.00, +0.1475 m); the source's 1.5 x 1.5 m table and its legs are
  replaced by our station table. The source ends an episode when the bottle leaves the table footprint or z range
  (-0.2 to 1.5 m); not ported.
- Observations and rewards. The source's observation terms (object pose, cap point and tilt axis in the robot frame,
  goal position, fingertip contact sensors, cameras) and its shaping rewards (fingers-to-object, lift-when-grasping,
  tilt reward) are not ported. `score()` is 1.0 / 0.0; the source defines no partial credit for success.
- Bottle colour in the task text (white jug, blue cap and label) was read from the model's diffuse texture, not from a
  render in our simulator.

Not yet run in our simulator: only the CPU check on recorded states has been done. Unverified there: that the bottle
stands at its start pose, how it grips and slips with friction 0.5, and that the green ball is drawn without colliding.
