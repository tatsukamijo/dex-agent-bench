# Robot API

`/workspace/client/robot.py` is the only connection to the robot. Python 3 with numpy and Pillow is available.

```python
import sys; sys.path.insert(0, "/workspace/client")
from robot import Robot, down_grip, project, unproject, pixel_ray
r = Robot()
```

## The robot

Two identical 6-joint arms (I2RT YAM), `left` and `right`, each with a parallel-jaw gripper. Both are mounted on the
near edge of a table and face +x across it.

World frame: +x forward (away from the arms), +y to the robot's left, +z up, metres. `spec()['arm_base_pos']` gives the
two arm bases (the left arm is at +y) and `spec()['table_top_z']` the height of the table top.

Joints and their positive direction, the same on both arms (angles in rad):

- j0: base yaw about the vertical; positive turns the arm counterclockwise seen from above.
- j1: shoulder pitch; 0 holds the upper arm level and pointing back (its lower limit), about 1.57 points it straight up
  and about 3.14 level and forward.
- j2: elbow; 0 folds the forearm back against the upper arm (its lower limit), positive opens it.
- j3: wrist pitch, parallel to the elbow; positive tilts the gripper up.
- j4: wrist yaw; positive swings the gripper to the arm's right seen from above, the opposite sense to j0.
- j5: wrist roll about the gripper's pointing axis; positive turns it clockwise seen from behind.
- gripper: 0 is closed, 1 is open (about 9.4 cm between the jaws).

Upper arm 0.26 m, forearm 0.25 m, wrist to tool point 0.25 m. Joint limits are in `spec()`. The arms start in the
ready pose `spec()['ready_joints']` with the grippers open.

The tool point of an arm is between its finger pads, 13 mm short of the pad tips. Its frame: +z is the direction the
gripper points (the approach axis) and the jaws close along x. `down_grip(yaw)` returns the rotation with the gripper
pointing straight down and, at yaw 0, the jaws closing along world y.

Joints are driven by position control with torque limits. The simulator steps at 240 Hz and takes targets at 20 Hz.

## Time

Only robot motion uses simulated time: `command` and `move_cartesian` use their duration, everything else is free.
`r.budget()` returns `sim_time_left`. When it reaches zero the episode ends and is scored as it stands.

## Calls

| Call | What it does |
|---|---|
| `r.spec()` | Instruction, joint limits, arm bases, table height, camera intrinsics, time budget. |
| `r.observe(images=True, depth=False)` | State and camera images now. Free. |
| `r.command(targets, duration, note="", images=False)` | Joint targets, ramped linearly over `duration` seconds. `targets` is any subset of `left_arm`, `right_arm` (6 angles each), `left_gripper`, `right_gripper` (0 to 1). |
| `r.move_cartesian(side, pos, rot=None, duration=1.0, gripper=None, note="")` | Tool point along a straight line to `pos`, turning to rotation `rot` (3x3). Stops where the line stops being reachable. |
| `r.ik(side, pos, rot=None, q0=None)` | Joint angles for a tool-point pose, with the errors and whether it is reachable. Free. |
| `r.fk(side, arm_q)` | Tool-point position and rotation for joint angles. Free. |
| `r.note(text)` | A note shown in the recording. Free. |
| `r.done(summary, hindsight)` | Declare the task finished. |
| `r.give_up(reason, hindsight)` | Stop without finishing. |

`command` and `move_cartesian` return an `Observation` taken after the motion.

## Observation

- `obs.state['left_arm']`, `['right_arm']`: measured joint angles. `['left_gripper']`, `['right_gripper']`: measured
  opening, 0 to 1 (a gripper commanded shut that stays partly open is holding something). The `_target` entries are
  the current targets.
- `obs.state['left_tcp']`, `['right_tcp']`: tool-point `pos` and rotation `R` (3x3) in the world frame.
- `obs.images[camera]`: RGB arrays, 640 x 360. `top_cam` looks down over the arms from a stand behind them; `left_cam`
  and `right_cam` are on the wrists, looking out along the fingers. `obs.save(prefix)` writes them as PNG files, with a
  composite of all three.
- `obs.state['camera_poses'][camera]`: camera position `pos` and rotation `R` in the world frame (columns of `R`: image
  right, image down, optical axis). With `spec()['camera_intrinsics'][camera]` (`fx, fy, cx, cy`):
  `project(points, intr, pose)` gives pixels, `pixel_ray(uv, intr, pose)` the viewing ray through a pixel, and
  `unproject(uv, depth, intr, pose)` the world point of a pixel with known depth.
- `obs.depth[camera]` (only with `observe(depth=True)`, and only if `spec()['depth']` is True): metres along the
  optical axis, 0 where there is no reading.
- `obs.budget`, `obs.text` (the state as text), `obs.stopped`, `obs.completed`, `obs.message`.

## How the episode ends

The task is scored by its own scorer, which you cannot query. The episode ends when the scorer finds the task complete
and stable, when you call `done` or `give_up`, or when the simulated time is used up. On `done` and `give_up` the robot
holds its pose for `spec()['done_hold_s']` seconds (less if less time is left) before the scene is scored. After the
episode has ended the robot no longer moves and `obs.message` reports the score.
