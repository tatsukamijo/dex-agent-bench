# dv-push-t: DexVerse PushT with its human teleop demos

Source: DexVerse release, collection `cross_20`, task `Dexverse-PushT-v0`, robot `floating_sharpa_right`:
20 demos teleoperated by a person, all successful in the source simulator.
Demonstrations and assets: CC BY 4.0, "DexVerse Project Contributors" (huggingface.co/datasets/dexverse/DexVerse_release).
Task code: BSD-3-Clause (github.com/ycyao216/DexVerse, revision 30cc673); the task is
`tasks/config/non_prehensile/pusht_cfg.py`, its success test `push_t_success` (`tasks/mdp/terminations.py`) over
`push_t_overlap_ratio` (`tasks/mdp/utils.py`).

- `task.py`, `task.json`: the task for our simulator. Objects are the source's own files
  (`dexverse_authored/push_t/tee.usda`, `tee_goal_2d.usda`) loaded through `../dvkit.py`; the success test is copied
  from the source.
- `layouts.json`: where the tee (`object`) and the goal outline (`goal_tee`) start in each of the 20 demos, in our
  world frame. `DEXBENCH_DV_LAYOUT=k` starts the task from demo k's layout.
- `demos/demo_NN.npz`: demo NN on our robot at 20 Hz (fields in `scripts/tasks/dexverse_convert.py`), with the recorded tee
  and goal poses. `demos/index.json`: source episode, length and reachable share of every demo.

Check without a simulator: `python scripts/tasks/dv_task_check.py dv-push-t` evaluates `success()` on every demo's recorded
object states. Result: not-success at frame 0 and success at the last frame for all 20 demos.

## What is ported exactly

- Tee: `tee.usda` at scale 1, loose, 0.8 kg, its two authored box colliders (20 x 5 x 4 cm and 5 x 15 x 4 cm).
  Friction 0.5 static / 0.5 dynamic: the source sets no physics material on the tee or its table and removes the
  base task's material randomisation, so this is Isaac Lab's default material.
- Goal: `tee_goal_2d.usda` at scale 1, kinematic, every collider off (as in the source), 3 mm above the table top.
- Success: the tee's two rectangles are sampled on a 5 mm grid (400 + 300 points), moved by the tee's position and
  yaw, expressed in the goal's frame, and counted when inside either rectangle of the goal T (bounds inclusive).
  Success when the share is >= 0.90. Only x, y and yaw enter; no velocity, height or contact condition.

## Differences from the source

- Layouts. The source draws the tee and the goal independently at every reset, each uniformly in a 0.5 x 0.5 m square
  with yaw in 0..2 pi. Here there are only the 20 recorded layouts.
- Table. The source table is 1.5 x 1.5 m. After the fixed scene shift (+0.60, -0.10, +0.1475 m; `scene_shift_m` in
  `demos/index.json`) the source's spawn square for the two origins (0.5 x 0.5 m around the source's (-0.156, -0.100))
  is x 0.194 .. 0.694, y -0.45 .. +0.05 in our frame; our station table spans x -0.19 .. 0.91, y -0.65 .. 0.65 (top at
  z 0.7475). In layouts.json the tee origins lie in x 0.196 .. 0.690, y -0.392 .. +0.030 and the goal origins in
  x 0.219 .. 0.646, y -0.439 .. +0.020. Computed from layouts.json with the T footprint: in all 20 layouts the tee and
  the goal lie wholly on our table; the smallest distance from a footprint corner to a table edge is 10.0 cm for the
  tee (layout 10) and 7.3 cm for the goal (layout 8). This is geometry, not a simulator run.
- Episode end. The source terminates on the first 60 Hz step where the test passes. Here success must hold for
  `SUCCESS_HOLD_S` = 0.15 s (3 steps at 20 Hz). The source's recorder (`scripts/record_demos.py`, `--num_success_steps`,
  default 10) ends a demo after 10 consecutive passing 60 Hz steps, about 0.17 s: every demo's final passing run is
  3 or 4 frames at 20 Hz (earlier passes, in demos 3, 4, 9, 13, 17, are single frames).
- Episode length. The source sets 15 s (300 steps at 20 Hz). Demos 9, 10 and 14 are longer than that (349, 351 and
  627 frames), so the recording did not enforce the time limit.
- Out-of-bounds termination (`object_out_of_bound`: tee outside the source table's +-0.75 m square or z outside
  -0.2 .. 1.5 m in the source frame) is not ported; there is no failure termination here.
- Rewards are not ported: the dense pose reward (`push_t_pose_dense_reward`: 0.5 x rotation score + 0.5 x translation
  score, 3.0 on success) and the action penalties. `score()` is 1.0 / 0.0 on the success test. `task.py` also has
  `overlap(objects)` (the 0..1 share the test thresholds), which is not wired to the score.
- `distance()` is ours: the planar distance between the two origins (the quantity inside the source's translation
  score). It ignores the angle.
- Observations are not ported: the privileged tee / goal / tee-relative-to-goal states, the fingertip contact
  observation, and the tee's contact sensors.
- Contact settings of the tee. The source uses 64 position / 4 velocity solver iterations, contact offset 5 mm,
  max depenetration velocity 5 m/s, gyroscopic forces on. `task.py` sets the first three on the tee
  (`solver=(64, 4)`, `contact_offset=0.005`, `max_depenetration=5.0`); dvkit also writes rest offset 0 with the contact
  offset. Still different: dvkit does not set the gyroscopic-forces flag. The goal outline keeps dvkit's defaults
  (16 / 1 iterations, 1 m/s); it is kinematic with its colliders off.
- Table surface. The source table is a plain kinematic box with the default material. Our station table is a static
  box with no material of its own; its friction against the tee is whatever our simulator's default gives and was
  not measured.
- Rate and robot. The source steps physics at 120 Hz and control at 60 Hz with a free-floating hand; ours is 20 Hz
  control with the hand on a 6-joint arm. `demos/index.json` gives the share of each demo our arm can reach
  (`reachable_share`): 1.0 for 15 of the 20 demos, lowest 0.283, median 1.0; below 1.0 for demos 0, 2, 9, 16, 18.
- The source config's own `robot_type` default is `floating_shadow_right`; the demos here are the release's
  `floating_sharpa_right` recordings.

Not yet run in our simulator: only the CPU check above has been done. Unverified there: that the tee rests flat at its
layout pose, how it slides on our table with these contact settings, and that the outline neither collides nor moves.

Nothing in this folder is given to an agent by the existing run scripts.
