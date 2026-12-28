---
name: robot-interface
description: The YAM robot - two 6-joint arms, each with a 22-joint five-fingered hand - its action rows (tool-point pose as a rotation vector plus hand joint targets), its state vector, frames, cameras and control response. Read before composing robot actions.
---

# Robot interface: YAM arms + five-fingered hands

Two identical 6-joint arms, `left` and `right`, are mounted on the near edge of a table
and face +x across it (the left arm is at +y). Each carries a five-fingered hand with
22 joints: a left hand on the left arm, a right hand on the right arm. There is no
gripper: every grasp is made with the fingers.
`{{ robot.status }}` reports the exact action and state layouts, the hand joint names
and limits, the arm bases and the table height; this skill explains them.

## One action row

Each `yam_step` row is one control step: it advances 50 ms of physics
({{ robot.hz }} steps per second of simulated time). All values are **absolute
targets**, not deltas. A row has 56 numbers, the left arm first:

| Slice | Meaning |
|---|---|
| `[0:3]` | left tool-point position (m, world frame) |
| `[3:6]` | left tool orientation as a rotation vector (axis x angle, rad, world frame) |
| `[6:28]` | left hand joint targets (rad), in the order of `hand_joint_names` |
| `[28:31]` | right tool-point position (m) |
| `[31:34]` | right tool rotation vector (rad) |
| `[34:56]` | right hand joint targets (rad), same joint order |

The tool point of an arm moves with its hand: it is 5 cm in front of the palm and
12 cm from the wrist. The tool frame has +z along the direction the open fingers
point, +y out of the palm and +x across the palm. The rotation vector is the
axis-angle form of the tool orientation. `yam_rotation_math` converts it to and from
the state's quaternion and a rotation matrix (`convert_rotation`), composes and
relates poses (`compose_pose`, `relative_pose`), and needs no episode. Your own code
can do the same, for example
`scipy.spatial.transform.Rotation.from_quat(q_wxyz, scalar_first=True).as_rotvec()`.
A rotation vector and its negative-angle twin near pi describe the same orientation;
keep consecutive rows on the same side so the target does not jump
(`near_rotation_vector` picks the twin closest to the previous row's).

Both arms are in every row. To move one arm, keep the other arm's part of the row at
its hold values.

**Hold still** with `yam_hold(steps=n)`, or by repeating a row built from the
measured state. A row of zeros is not a hold: it sends both tool points to the world
origin, which the arms cannot reach.

Each row counts once against the episode step limit (`episode_limits`); the episode
also ends at once on success or on a task failure condition, and later rows of the
same call are not run.

## The measured state

`state` has 58 numbers, the left arm first:

| Slice | Meaning |
|---|---|
| `[0:3]`, `[3:7]` | left tool-point position (m) and quaternion `[w, x, y, z]` |
| `[7:29]` | left hand joint positions (rad) |
| `[29:32]`, `[32:36]` | right tool-point position and quaternion `[w, x, y, z]` |
| `[36:58]` | right hand joint positions (rad) |

Build every row from the latest measured state: convert the quaternions to rotation
vectors, copy the hand joints, then change only what you intend to move
(`yam_rotation_math` `row_from_state` returns that hold row exactly). There are no
arm joint angles and no object positions in the state; find objects in the images.

## Start pose and frames

- **World frame:** +x forward (away from the arms), +y to the robot's left, +z up,
  metres. `{{ robot.status }}` gives the two arm bases (`arm_base_position_m`) and
  the height of the table top (`table_top_z_m`).
- The arms start in a ready pose with the hands open (all hand joints 0), palms
  facing down and forward; read the start tool poses from the first observation.
- Each arm has an upper arm of 0.26 m and a forearm of 0.25 m, so a tool point
  reaches roughly half a metre from its base. The wrist roll about the forearm axis
  covers about +-120 degrees.
- **Orientation examples** (rotation matrices, columns are the tool frame's x, y, z
  axes in the world; turn them into rotation vectors with `convert_rotation`):
  palm facing straight down with the fingers pointing along world +x is
  `[[0, 0, 1], [-1, 0, 0], [0, -1, 0]]`; fingers pointing straight down with the palm
  facing world +x is `[[0, 1, 0], [1, 0, 0], [0, 0, -1]]`. Turning the hand about
  the vertical multiplies these on the left by a rotation about world z.
- The thumb is on the tool frame's -x side of the right hand and on the +x side of
  the left hand: with both palms down and the fingers forward, each thumb points
  towards the other arm.
- The open middle fingertip is 0.245 m from the wrist, about 0.12 m beyond the tool
  point. A tool-point target is not a fingertip target: to put a point on the hand
  somewhere, measure its offset in the tool frame (`relative_pose` of a located
  fingertip against the measured tool pose) and get the tool pose that places it
  with `yam_rotation_math` `tool_target`.
- Hand joints are 0 for the open, flat hand; their ranges are in
  `hand_joint_limits_rad`. Targets outside a range are clipped.

## Control response

- **Arm:** each row's tool-point pose is turned into arm joint targets by inverse
  kinematics, starting from the arm's current joint targets, and the joints track
  them with position control. A pose the arm cannot reach within 1 cm and 0.15 rad
  is not sent: that arm keeps its previous joint targets, and the reply counts such
  rows in `transition.arm_poses_not_reached_by_ik`. Check that count and the measured
  state after every motion. Send long moves as a sequence of nearby targets (about
  1 cm and a few degrees apart per row), and hold a few steps before precise
  contact. The arm avoids nothing: plan clearance over the table and objects
  yourself.
- **Elbow:** only the tool-point pose is commanded; the arm's posture is the
  inverse kinematics' own. Check the overview image for elbow contact on wide or
  low moves. Low palm-down poses close to the arm bases can be out of reach.
- **Hand:** each joint is a position servo with a torque limit, and the finger
  motors are small (the outermost joints give about 0.2 N m, the knuckles about
  1.9 N m). A finger stopped by an object presses with a force that grows with the
  remaining target error up to that limit, so command flexion beyond the contact
  angle to squeeze, and verify grasps visually; see
  [hand-control](../hand-control/SKILL.md). The fingers, the thumb and the palm
  collide with each other: a finger blocked by another one stops short of its
  target.
- How fast the arm and the fingers follow a target change is not listed here:
  measure it on the empty hand before relying on timing (command a small change,
  hold, and read the measured state every few steps).

## Cameras

{% for camera in robot.cameras %}
- `{{ camera }}`{% if 'wrist' in camera %}: in the {{ camera.split('_')[1] }} hand, moving with it. It stands off the palm side of the wrist and looks along the hand: the palm is at the top of the image and the fingers run down from it, so the fingertips and whatever they hold stay in view{% else %}: the overview, looking down over the arms from a stand behind them{% endif %}.
{% endfor %}

Images are 640x360 RGB. Motion replies return the final frame inline and save every
10th step as a frame sequence.
{% if camera_geometry %}
Depth images and `camera_intrinsics` / `camera_poses` (world frame) come with every
observation; see [object-localization](../object-localization/SKILL.md).
{% else %}
For locating objects without depth, see [object-localization](../object-localization/SKILL.md).
{% endif %}

## Related skills

- [hand-control](../hand-control/SKILL.md) for finger postures, grasps and releases.
- [object-localization](../object-localization/SKILL.md) for where objects are.
{% if not formal_episode %}
- [references/pose-records.md](references/pose-records.md) for how poses and executed
  rows are recorded for reuse.
{% endif %}
