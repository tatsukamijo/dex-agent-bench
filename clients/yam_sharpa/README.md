# Robot API

`/workspace/client/robot.py` is the only connection to the robot. Python 3 with numpy and Pillow is available.

```python
import sys; sys.path.insert(0, "/workspace/client")
from robot import Robot, palm_down, fingers_down, project, unproject, pixel_ray
r = Robot()
```

## The robot

Two identical 6-joint arms (I2RT YAM), `left` and `right`, each carrying a five-fingered hand with 22 joints (Sharpa
Wave; a left hand on the left arm, a right hand on the right arm). Both arms are mounted on the near edge of a table
and face +x across it.

World frame: +x forward (away from the arms), +y to the robot's left, +z up, metres. `spec()['arm_base_pos']` gives the
two arm bases (the left arm is at +y) and `spec()['table_top_z']` the height of the table top.

Joints and their positive direction, the same on both arms (angles in rad):

- j0: base yaw about the vertical; positive turns the arm counterclockwise seen from above.
- j1: shoulder pitch; 0 holds the upper arm level and pointing back (its lower limit), about 1.57 points it straight up
  and about 3.14 level and forward.
- j2: elbow; 0 folds the forearm back against the upper arm (its lower limit), positive opens it.
- j3: wrist pitch, parallel to the elbow; positive tilts the hand up.
- j4: wrist yaw; positive swings the hand to the arm's right seen from above, the opposite sense to j0.
- j5: wrist roll about the forearm axis (the direction the open fingers point); positive turns it clockwise seen from
  behind. Its range is about +-120 degrees.

Upper arm 0.26 m, forearm 0.25 m. Joint limits are in `spec()`. The arms start in the ready pose
`spec()['ready_joints']` with the hands open (all hand joints 0), palms facing down and forward.

### The hands

The hand is bolted to the wrist; it has no wrist joints of its own. It is about the size of an adult's hand: the open
middle fingertip is 0.245 m from the wrist flange, the hand weighs 1.3 kg.

The tool frame of an arm moves with its hand: +z is the direction the open fingers point, +y points out of the palm,
+x lies across the palm. The tool point (its origin) is 5 cm in front of the palm, 12 cm from the wrist flange.
The thumb is on the -x side of the right hand and on the +x side of the left hand (with both palms down and the fingers
forward, each thumb points towards the other arm). `palm_down(yaw)` returns the rotation
with the palm facing straight down and, at yaw 0, the fingers pointing along world +x; `fingers_down(yaw)` the rotation
with the fingers pointing straight down and, at yaw 0, the palm facing world +x.

Hand joints, in the order of `spec()['hand_joint_names']` (limits in `spec()['hand_joint_lower']`, `['hand_joint_upper']`;
0 is the open, flat hand, and the names and positive directions are the same on both hands):

- thumb (5): `thumb_CMC_FE` swings the thumb across in front of the palm (opposition), `thumb_CMC_AA` and
  `thumb_MCP_AA` move it sideways, `thumb_MCP_FE` and `thumb_IP` bend it.
- index, middle, ring (4 each): `_MCP_FE` bends the finger towards the palm at the knuckle, `_MCP_AA` spreads it
  sideways, `_PIP` and `_DIP` bend its two outer joints.
- pinky (5): `pinky_CMC` cups the palm, then as the other fingers.

`r.joints_to_tips(side, hand_q)` gives the five fingertip points (thumb, index, middle, ring, pinky) in the tool frame
for a set of hand joint angles, and `r.tips_to_joints(side, tips)` the joint angles that put the fingertips at given
points of the tool frame. `spec()['open_hand_fingertips'][side]` are the fingertip points of the open hand.

All joints are driven by position control with torque limits: a finger pressed against something stops short of its
target. The finger motors are small (the outermost joints give about 0.2 N m, the knuckles about 1.9 N m). The fingers, the thumb and the palm collide with each other: a finger that is blocked by another one stops short of its target. The
simulator steps at 240 Hz and takes targets at 20 Hz.

## Time

Only robot motion uses simulated time: `command` and `move_cartesian` use their duration, everything else is free.
`r.budget()` returns `sim_time_left`. When it reaches zero the episode ends and is scored as it stands.

## Calls

| Call | What it does |
|---|---|
| `r.spec()` | Instruction, joint names and limits, arm bases, table height, camera intrinsics, time budget. |
| `r.observe(images=True, depth=False)` | State and camera images now. Free. |
| `r.command(targets, duration, note="", images=False)` | Joint targets, ramped linearly over `duration` seconds. `targets` is any subset of `left_arm`, `right_arm` (6 angles each), `left_hand`, `right_hand` (22 angles each). |
| `r.move_cartesian(side, pos, rot=None, duration=1.0, hand=None, note="")` | Tool point along a straight line to `pos`, turning to rotation `rot` (3x3); `hand` (22 angles) is ramped on the way. Stops where the line stops being reachable. |
| `r.ik(side, pos, rot=None, q0=None)` | Joint angles for a tool-point pose, with the errors and whether it is reachable. Free. |
| `r.fk(side, arm_q)` | Tool-point position and rotation for joint angles. Free. |
| `r.joints_to_tips(side, hand_q)` | Fingertip points in the tool frame for 22 hand joint angles. Free. |
| `r.tips_to_joints(side, tips, q0=None)` | Hand joint angles for fingertip points in the tool frame (None skips a finger), with the error per finger. Free. |
<!-- [force -->
| `r.set_fingertip_force(side, forces)` | Fingertip force targets in newtons, `{finger: N}`; `None` switches it off. Free. See "Fingertip force control". |
<!-- force] -->
| `r.note(text)` | A note shown in the recording. Free. |
| `r.done(summary, hindsight)` | Declare the task finished. |
| `r.give_up(reason, hindsight)` | Stop without finishing. |

`command` and `move_cartesian` return an `Observation` taken after the motion.

<!-- [force -->
## Fingertip force control

```python
r.set_fingertip_force("right", {"thumb": 2.0, "index": 2.0})   # newtons per fingertip
obs = r.command({}, duration=1.0)                              # let it act
obs.state["right_force_control"]     # per finger: target_N, measured_N, curl_rad, contact ("none yet" / "yes" / "lost")
r.set_fingertip_force("right", None)                           # off: the fingers go back to their joint targets
```

A finger without a force target tracks its joint position targets, as described above. A finger with a force target
bends further at its three bending joints (the thumb: `thumb_CMC_FE`, `thumb_MCP_FE`, `thumb_IP`), on top of its joint
targets, until its fingertip reads the target force, and keeps tracking that force during every later motion of the arm
or hand until the target is changed. The extra bend is `curl_rad`, the same on each of the three joints, at most
`spec()['force_control']['curl_max']` rad and inside the joint limits. Details:

- While the fingertip touches nothing it closes at `spec()['force_control']['approach']` rad/s until it meets something
  or runs out of bend (`contact`: "none yet").
- If the contact is lost after it was made, the finger holds its posture (`contact`: "lost"); setting the target again
  makes it close again.
- A target that the finger cannot reach in its posture is not held: the finger keeps bending until it runs out of bend
  or its fingertip leaves the surface.
- The largest target is `spec()['fingertip_force_max_N']`; larger values are clipped. The force that is tracked is the
  one in `obs.state['<side>_fingertip_force_N']`.
- It needs simulated time to act: the targets are set at once, the fingers move during the `command` and
  `move_cartesian` calls that follow.
<!-- force] -->

## Observation

- `obs.state['left_arm']`, `['right_arm']`: measured arm joint angles. `['left_hand']`, `['right_hand']`: measured hand
  joint angles (a finger that stays short of its target is pressing on something). The `_target` entries are the
  current targets.
- `obs.state['left_tcp']`, `['right_tcp']`: tool-point `pos` and rotation `R` (3x3) in the world frame.
- `obs.state['left_fingertips']`, `['right_fingertips']`: the five fingertip points in the world frame, from the
  measured joint angles.
<!-- [tactile -->
- `obs.state['left_fingertip_force_N']`, `['right_fingertip_force_N']`: the contact force on each fingertip, in newtons,
  `{finger: N}`, averaged over the last control tick (0.05 s). It is the sum of the contact normal forces on the last
  segment of the finger (pad, sides and back alike); friction is not included. Only the last segment of each finger
  senses: contact on the other finger segments or on the palm is not reported. One finger touching another registers.
  `['<side>_fingertip_force_vec']` is the same force as a vector in the world frame (the force acting on the fingertip:
  it points from the touched surface into the finger). `['<side>_fingertip_force_peak_N']` is the largest value since
  the last `command` or `move_cartesian` began.
<!-- tactile] -->
- `obs.images[camera]`: RGB arrays, 640 x 360. `top_cam` looks down over the arms from a stand behind them; `left_cam`
  and `right_cam` are in-hand cameras: each stands 8.5 cm off the palm side of its wrist, 8 cm behind the hand, and looks along the hand (the palm is at the top of the image, so the picture is upright when the palm faces down; the fingers run down from it, and all five fingertips and whatever they hold stay in view whether the hand is open or closed). They are cameras only: nothing collides with them. `obs.save(prefix)` writes them as PNG files, with a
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
<!-- [episodes -->

This session has several episodes of the same task (`r.budget()` gives `episode` and `n_test_episodes`). When an
episode ends, the observation that comes back has `obs.episode_over` set and `obs.message` reports its score; the scene
and the robot are then already back in the same starting state and the next episode has begun with its own simulated
time, so that observation shows the new episode. After the last episode `obs.ended` is set and the robot no longer moves.
<!-- episodes] -->
