# Robot API

Everything goes through `/workspace/client/robot.py` (on `PYTHONPATH`; use `python3`; numpy and pillow are available).
There is no other way to reach the robot. All geometry below is in the **task frame**: origin on the arm rail between
the two arm bases at arm-base height, +x forward over the table, +y to the robot's left, +z up. Units: metres, radians,
newtons, simulated seconds.

```python
from robot import Robot, project, unproject
r = Robot()
spec = r.spec()
```

`spec()` holds what does not change: `instruction`, `side` (the hand the task is assigned to, or `bimanual`),
`control_dt` (0.05 s), `arm_joints` / `hand_joints` (names), `joint_limits`, `max_joint_vel` (rad/s), `arm_torque_limit`
(N·m per arm joint), `arm_home_q`, `image_size`, `camera_intrinsics`, `max_command_s`, and the budgets (also `r.budget()`).

## Observing (free)

```python
obs = r.observe(depth=True)
obs.state                  # dict, see below
obs.text                   # the main fields as text
obs.images["front_cam"]    # RGB uint8 (H, W, 3); also "left_cam", "right_cam"; obs.composite tiles the three
obs.depth["front_cam"]     # float32 (H, W): metres along that camera's optical axis (only with depth=True)
obs.save("step12")         # writes step12_<camera>.png and step12_composite.png; open them to look
```

`obs.state`, per side (`left_` / `right_`):

| key | meaning |
|---|---|
| `<side>_arm_q`, `_arm_qd`, `_arm_torque` | 7 arm joint angles, velocities, actuator torques (the torque includes gravity load) |
| `<side>_hand_q` | 22 finger joint angles, in `spec()['hand_joints']` order |
| `<side>_grasp_site` | `[x, y, z, yaw, pitch, roll]` of the grasp site (see the hand frame below) |
| `<side>_hand_R` | 3x3 rotation of the hand; its columns are the hand's x, y, z axes in the task frame |
| `<side>_fingertips_m` | 5 x 3 fingertip positions (thumb, index, middle, ring, pinky) in the hand frame |
| `<side>_fingertip_force_N` | contact normal force on each fingertip pad |

and for the whole robot:

| key | meaning |
|---|---|
| `contacts` | every external contact of either arm or hand: `{side, link, touching, force_N}`. `touching` names the body (`table`, the object, the other arm). Links are finger segments (for example `index_DP`, the index fingertip segment), the palm and the arm links, by their names in the robot model |
| `camera_poses` | for each camera, its pose now: `{"pos": [x, y, z], "R": 3x3}`; the columns of `R` are the camera's right, down and forward (viewing) directions in the task frame. The hand cameras move with the hands |
| `sim_time`, `episode`, `phase` | bookkeeping |

### Cameras are calibrated

`spec()['camera_intrinsics'][cam]` = `{width, height, fx, fy, cx, cy}` (pinhole, no distortion). Together with
`obs.state['camera_poses'][cam]` and the depth image that gives metric 3D:

```python
intr, pose = spec["camera_intrinsics"]["front_cam"], obs.state["camera_poses"]["front_cam"]
uv, z = project(points_xyz, intr, pose)             # task-frame points (N, 3) -> pixels (N, 2) [u right, v down], depth (N,)
pts = unproject(uv, depth_values, intr, pose)       # pixels (use pixel centres: column + 0.5, row + 0.5) and their depth -> task-frame points
```

Depth sees the surface facing the camera, so the points of an object lie on its near side, not at its centre.
`front_cam` is fixed behind and above the robot looking forward and down at the table; the arms can hide the object
from it. Each hand camera sits about 9 cm in front of the palm plane and
8 cm behind the wrist, looking along the fingers, so it sees the fingertips and whatever is between them.

## The hand frame, the grasp site and orientations

The hand frame has its origin at the wrist: **+z along the fingers, +x out of the palm** (toward what the hand
holds), +y across the palm (toward the thumb on the right hand, away from it on the left hand). An open hand has its
four fingertips near x = 0, z = 0.19-0.20 and the thumb tip out to the side near (0.015, ±0.123, 0.11).

The **grasp site** is the point (0.05, 0, 0.06) in the hand frame: 5 cm in front of the palm, 6 cm along the fingers
from the wrist. An object enclosed by the fingers has its centre about there. `ik`, `fk` and `move_cartesian` position
this point.

Orientations are `[yaw, pitch, roll]` relative to the arms' start orientation, applied in that order. At the start
orientation (all zero) the palm faces **down** and the fingers point **forward** (+x). From there:

* yaw > 0 turns the hand counterclockwise seen from above (fingers swing toward +y, the robot's left);
* pitch > 0 tips the fingertips downward (pitch 1.57: fingers straight down, palm facing back toward the robot);
* roll turns the hand about its own finger axis: roll +1.57 turns the palm to face the robot's **right** (-y), roll -1.57
  to face the **left** (+y).

`obs.state['<side>_hand_R']` always tells you where the palm (column 0) and the fingers (column 2) actually point.

## Moving

Simulated time passes only while the robot moves; each motion call returns the observation after it (`images=True`
adds the cameras), with `obs.report` saying what was executed.

```python
r.command({"right_arm": q7, "right_hand": q22}, duration=0.5, note="...")
```
Absolute joint position targets for any subset of `left_arm` (7), `right_arm` (7), `left_hand` (22), `right_hand`
(22), reached by linear interpolation over `duration` seconds. Joints not listed hold their current target. Targets are
clamped to the joint limits and the motion to `max_joint_vel`; `obs.report` says when that happened.

```python
r.move_cartesian("right", pos=[0.70, 0.0, 0.15], rpy=[0, 0, 0], duration=2.0, hand=None, note="...")
```
Moves that hand's grasp site along a straight line to `pos` / `rpy` (rotation interpolated), optionally ramping the 22
finger joints to `hand` on the way. The arm follows the inverse kinematics continuously from where it is. If part of
the line cannot be reached from the current arm configuration the motion stops there and `obs.stopped` says so.

**Guarded motions.** Both calls take `stop_on`; the motion then stops at the first control tick (0.05 s) where a
condition holds, and the targets stay where it stopped (`obs.stopped` gives the reason, `obs.completed` is False):

```python
stop_on={"fingertip_force": {"right": 2.0}}                               # any right fingertip pad reads >= 2 N
stop_on={"fingertip_force": {"right": {"thumb": 1.0, "index": 1.0}}}      # per finger
stop_on={"contact_force": {"right": 5.0}}                                 # all external contact on the right arm + hand, summed
```
The finger joints are position controlled with low gains (`spec()['hand_joint_kp']`, 3-13 N·m/rad): with plain joint
targets, force on an object comes only from commanding the joints past the point of contact.

**Fingertip force control.**
```python
r.set_fingertip_force("right", {"thumb": 3.0, "index": 3.0, "middle": 3.0})   # newtons per fingertip pad
r.command({}, duration=1.0)                                                    # let it act
obs.state["right_force_control"]     # per finger: target_N, measured_N, curl (0..1), contact ("none yet" / "yes" / "lost")
r.set_fingertip_force("right", None)                                           # off
```
A finger with a force target closes further along its flexion joints, on top of its commanded joint targets, until
its fingertip pad reads the target normal force, and keeps tracking that force during every later motion of the arm or
hand until the target is changed. A finger that has met nothing yet keeps closing (about 0.8 rad/s) until its curl
reaches 1; a fingertip that loses its contact later holds its posture (`contact: "lost"`) until its target is set again.
The controller measures the fingertip pad only; contact on other parts of the finger does not count.

```python
r.ik("right", pos=[0.70, 0.0, 0.15], rpy=[0, 0, 0])   # {'arm_q', 'position_error_m', 'orientation_error_rad', 'reachable', 'limit_margin_rad', 'joint_travel_rad'}
r.fk("right", q7)                                     # [x, y, z, yaw, pitch, roll]; fk(..., matrix=True) also returns the 3x3
r.tips_to_joints("right", tips5x3)                    # {'hand_q': 22 angles, 'fingertips_m': achieved 5 x 3}
r.joints_to_tips("right", q22)                        # fingertips 5 x 3
r.note("text")                                        # a line for the human watching the replay
```
These use no simulated time. `ik` starts from the current arm configuration and, if that fails, from the home
posture; a large `joint_travel_rad` means the answer is a different arm configuration. Neither `ik` nor the motions
avoid collisions.

## Budget and ending the episode

```python
r.budget()                          # phase, episode, sim_time_left, ...
r.done(summary, hindsight)          # you judge the task achieved: the scorer judges the scene as it stands now
r.give_up(reason, hindsight)        # the scene has become unworkable
```
`summary` says what state you are leaving the scene in; `hindsight` what you wish you had known at the start. The
scorer looks only at the scene. When the episode's simulated time is used up it ends by itself and is scored as it is.
