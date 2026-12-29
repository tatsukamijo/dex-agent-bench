# dv-insert-pen: DexVerse InsertPen with its human teleop demos

Source: DexVerse release, collection `cross_20`, task `Dexverse-InsertPen-v0`, robot `floating_sharpa_right`:
20 demos teleoperated by a person, all successful in the source simulator.
Demonstrations and assets: CC BY 4.0, "DexVerse Project Contributors" (huggingface.co/datasets/dexverse/DexVerse_release).
Task code: BSD-3-Clause (github.com/ycyao216/DexVerse, revision 30cc673; `tasks/config/contact_rich/insertpen_cfg.py`,
success test in `tasks/mdp/utils.py` `factory_insert_success_mask`).

- `task.py`, `task.json`: the task for our simulator (objects from the source's USD files through `../dvkit.py`,
  success test copied from the source).
- `layouts.json`: where the pen and the holder start in each of the 20 demos, in our world frame.
  `DEXBENCH_DV_LAYOUT=k` starts the task from demo k's layout.
- `demos/demo_NN.npz`: demo NN on our robot at 20 Hz (fields in `scripts/tasks/dexverse_convert.py`): right tool point pose,
  22 finger joints (measured and commanded), fingertip points, arm joints by inverse kinematics, pen and holder poses.
- `demos/demo_NN.steps.jsonl`: the same motion as joint-target commands, for `scripts/tasks/dv_demo_replay.sbatch`.
- `demos/index.json`: source episode, length and reachable share of every demo, and the scene shift (`scene_shift_m`).

Objects (both at scale 1.0, poses are the pose of the file's origin):

| name | file (under `synthesis/`) | body | collision | friction |
|---|---|---|---|---|
| `pen` | `pen/model_pen_0__collapsed__insertion_prepared_v2.usd` | loose, 0.02 kg | convex decomposition of its 6 meshes (as authored) | 0.5 static, 0.3 dynamic, restitution 0.4 (the file's own material) |
| `pen_holder` | `pen_holder001/model_pen_holder001_0__none__insertion_prepared_v2.usd` | kinematic (0.2 kg, unused) | exact triangle mesh (`approximation = none`) | same values, the file's own material |

These are the files the source loads: `prepare_insertion_usd()` returns the cached "prepared" copy when it exists and is
not older than the original, which holds for both in the release. They differ from the originals only in physics
structure (one rigid body on `/root` instead of one on the part Xform; for the holder, the collision approximation);
geometry and transforms are identical, so the recorded poses mean the same in either.

Success (as in the source): either end of the pen, taken as the points (-0.090, 0, 0.0095) and (0.0944, 0, 0.0095) in
the pen's frame, is horizontally within 0.038 m of the holder's opening centre (0, 0, 0.120 in the holder's frame) and
more than 0.03 m below it in world z. Checked against the recordings with `scripts/tasks/dv_task_check.py dv-insert-pen`:
false at the first frame and true at the last frame of all 20 demos.

## Differences from the source

- Scene: the source's 1.5 m grey table (top at z 0.600) is replaced by our station table (top at z 0.7475); everything
  is shifted by (+0.5, -0.2, +0.1475) m. Table friction is ours.
- Start poses: the source draws them at every reset (holder: 65 to 70 cm forward, 15 to 25 cm right, yaw within 10
  degrees; pen: 20 to 30 cm forward, 10 to 30 cm right, yaw within 30 degrees, in our frame). Here there are only the 20
  recorded draws; no new random layouts.
- Rigid-body solver settings: the source gives both objects 64 position / 4 velocity solver iterations, 5 m/s maximum
  depenetration velocity and gyroscopic forces, with the files' default contact offsets. `task.py` gives the pen
  `solver=(64, 4)` and `max_depenetration=5.0`, and both objects `contact_offset=None`, so dvkit writes no contact or
  rest offset and the files' own stay. Still different: dvkit does not set the gyroscopic-forces flag, and the holder
  keeps dvkit's defaults (16 / 1 iterations, 1 m/s); the holder is kinematic. Physics step: source 120 Hz with control
  at 60 Hz; ours is the station's.
- Collision shapes: the same approximations are requested (convex decomposition for the pen, triangle mesh for the
  holder), but the convex pieces are cooked by our simulator build, so they need not be identical to the source's. Not
  yet run in our simulator: only the CPU check above has been done, so whether the pen enters the holder there is untested.
- Success timing: the source tests success every 60 Hz step and ends the episode on the first pass; here the test runs
  every 20 Hz control step and must be true for `SUCCESS_HOLD_S = 0.15` s (3 steps in a row), so a shorter pass does
  not end the episode. In the recordings the test first turns true 3 or 4 frames before the last frame of every demo.
- Run limit: the source's time-out is 25 s (500 steps at 20 Hz). The source has no other termination for this task (its
  out-of-bounds term is switched off); none is added here.
- Rewards: the source's shaping terms (an "engaged" term, true when a pen end is within 0.038 m horizontally and less
  than 0.03 m above the rim; action penalties) are training rewards, not ported. `score()` is 1 or 0.
- Observations: the source's fingertip-to-pen contact sensors and contact observation, its privileged object states and
  its goal observation (holder position in the robot base frame) are not ported.
- Robot: the source hand floats freely; here it is carried by a 6-joint arm, which reaches every frame
  (`reachable_share` >= 0.999 in `demos/index.json`) of 15 of the 20 demos; lowest share 0.24, median 1.0 (below 1.0:
  demos 10, 12, 13, 15, 17).

What is the person's and what is ours: the wrist path, finger motion and object motion are the recording. The arm joints
are computed (the source hand has no arm). Replaying on our robot need not succeed: our arm tracks the wrist path with
its own lag and our contact parameters differ.

Nothing in this folder is given to an agent by the existing run scripts.
