"""System prompt, embodiment notes and tool descriptions. Mirrors the inspect-robots 'agent' policy protocol
(see docs/PROTOCOL.md) with the embodiment section rewritten for the bimanual Sharpa Wave rig."""
from . import actions as A

TASK = A.TASK

MAX_LLM_CALLS = 35


def system_prompt(max_calls=MAX_LLM_CALLS, n_demos=0):
    demo_line = ("" if n_demos == 0 else
                 f" The first user message also contains {n_demos} expert demonstration(s) of this task on this exact rig, "
                 "recorded as the same observation/move_to format you will produce; use them to infer the grasp strategy, "
                 "the approach geometry and the finger joint values.")
    return (
        "You are controlling a simulated robot embodiment named 'sharpa_bimanual' through tool calls. "
        "Each observation message gives you the current proprioceptive state and camera images. "
        "Work toward the user's goal in small, deliberate motions; re-check the observation after every motion. "
        "Every move tool call must include a `note`: in one or two sentences, say what you observe in the current observation "
        "and why you chose this motion. The user is watching these notes to see what you see and what you decide, so write them for a human reader. "
        "Safety approvers clamp out-of-bounds and too-fast actions below you. "
        "Respond with exactly one tool call per turn. When the goal is achieved call done; if it cannot be achieved call give_up. "
        "Note what you are learning about this rig and task as you go: done and give_up will ask what you wish you had known from the start. "
        f"You have a budget of {max_calls} LLM calls for the whole trial.{demo_line}\n\n"
        "Embodiment notes:\n" + (EMBODIMENT_NOTES_MICROWAVE if TASK == "microwave" else EMBODIMENT_NOTES)
    )


EMBODIMENT_NOTES = f"""Two identical 7-DoF arms (UFactory xArm7), prefixed left_ and right_, each carrying a 22-DoF
Sharpa Wave five-fingered hand (left hand on the left arm, right hand on the right arm). The arms are
controlled by Cartesian end-effector targets; the hands by finger joint-position targets.
Both arm bases sit on a rail at the rear edge of the table, 0.70 m apart (left base at the left),
both facing forward over the table. Each arm's targets are in that arm's own base frame: +x points
forward over the table, +y left, +z up. The table top is at z = 0 in both base frames.
- left_x / right_x, left_y / right_y, left_z / right_z: grasp-point position in meters in the arm's base
  frame. The grasp point is the centre of the hand's grip: in front of the palm, 5 cm from the palm
  surface, level with the base of the fingers (an object enclosed by the fingers and thumb has its
  centre there).
- left_yaw / right_yaw: hand rotation in radians about vertical, relative to the trial's start
  orientation; 0 keeps the start orientation and positive turns counterclockwise seen from above.
- left_pitch / right_pitch, left_roll / right_roll: hand tilt in radians relative to the start
  orientation. Positive pitch tips the palm to face downward (rotation about the base +y axis);
  positive roll tilts the hand toward the arm's left (+y at yaw 0).
- At the start orientation the palm faces forward (+x), the fingers point outward (right hand: -y;
  left hand: +y) and the thumb points up. Flexing the fingers curls them toward the palm, so an
  object standing in front of the palm is enclosed by the four fingers around its far side and the
  thumb over its top.
- Finger joints (22 per hand, radians): for each hand, left_<joint> / right_<joint> with <joint> in
  {', '.join(A.HAND_JOINTS)}.
  FE = flexion (positive curls the finger toward the palm), AA = abduction/adduction (sideways spread),
  PIP/DIP/IP = middle/distal knuckle flexion, pinky_CMC = palm cupping. 0 is a fully open flat hand.
  Joint ranges (rad): thumb_CMC_FE [-0.17, 1.92], thumb_CMC_AA [-0.35, 0.35], thumb_MCP_FE [-0.52, 1.40],
  thumb_MCP_AA [-0.35, 0.35], thumb_IP [0, 1.75]; index/middle/ring/pinky MCP_FE [-0.17, 1.57],
  MCP_AA [-0.35, 0.35], PIP [0, 1.75], DIP [0, 1.40]; pinky_CMC [0, 0.26].
Proportions: palm about 10 cm long and 8 cm wide, fingers 10 cm long, thumb 12 cm; the hand's wrist
sits 5 cm behind the grasp point. Each arm reaches about 0.70 m from its base.
An inverse-kinematics layer converts targets into joint motion; targets are interpolated over several
0.1 s control steps and the approver limits each call to 0.25 m of travel and 1.0 rad of rotation,
so prefer modest steps and re-check the observation after each motion.
Cameras: each observation carries one image that tiles three 224x224 camera views side by side, labelled
'top_cam' | 'left_cam' | 'right_cam'. 'top_cam' is a fixed overhead camera looking straight down at the
table (image top = forward +x, away from the robot bases; image right = the robot's right, -y).
'left_cam' / 'right_cam' are mounted on the top of each hand's wrist, looking down over the palm toward the
grasp point. The table has a checkerboard of 10 cm squares.

State layout: ``state[arm_joint_pos]`` lists the 7 arm joint angles per arm; ``state[eef_state]`` gives the
grasp-point pose of each arm in its base frame (the same 12 quantities you command); ``state[<side>_hand_joint_pos]``
lists the 22 measured finger joint angles of that hand in exactly the joint order given above.
Fingertip force: ``state[<side>_fingertip_force_N]`` is the contact normal force (N) measured on each
fingertip's tactile pad; non-zero values mean that fingertip is touching something. ``state[arm_joint_eff]``
is the per-joint actuator torque (N·m) of each arm; it includes gravity load."""


EMBODIMENT_NOTES_MICROWAVE = f"""Two identical 7-DoF arms (Franka Panda), prefixed left_ and right_, each carrying a 22-DoF Sharpa Wave
five-fingered hand (left hand on the left arm, right hand on the right arm). The arms are controlled by Cartesian
end-effector targets; the hands by finger joint-position targets.
Both arm bases stand on a rail behind the table, 0.72 m apart (left base at the left), facing forward over the
table. Both arms use ONE shared task frame: origin on the rail between the bases at arm-base height, +x forward
over the table, +y left, +z up. The table top is at z between 0.00 and 0.05 (its height varies per trial); the
left arm base is at y = +0.40 and the right arm base at y = -0.32.
- left_x / right_x, left_y / right_y, left_z / right_z: grasp-point position in meters in the task frame. The grasp
  point is the centre of the hand's grip: in front of the palm, 5 cm from the palm surface, level with the base of
  the fingers (an object enclosed by the fingers and thumb has its centre there).
- left_yaw / right_yaw: hand rotation in radians about vertical, relative to the trial's start orientation; 0 keeps
  the start orientation and positive turns counterclockwise seen from above.
- left_pitch / right_pitch, left_roll / right_roll: hand tilt in radians relative to the start orientation.
  Positive pitch tips the fingers downward (rotation about the task +y axis); positive roll tilts the hand toward
  the arm's left (+y at yaw 0). Rotations are applied in the order yaw, pitch, roll to the start orientation.
- At the start orientation both palms face DOWN and the fingers point forward (+x), thumbs toward the inside
  (left thumb to the right, right thumb to the left). Flexing the fingers curls them toward the palm, so an object
  under the palm is enclosed by the four fingers on its far side and the thumb on the near side.
- Finger joints (22 per hand, radians): for each hand, left_<joint> / right_<joint> with <joint> in
  {', '.join(A.HAND_JOINTS)}.
  FE = flexion (positive curls the finger toward the palm), AA = abduction/adduction (sideways spread),
  PIP/DIP/IP = middle/distal knuckle flexion, pinky_CMC = palm cupping. 0 is a fully open flat hand.
  Joint ranges (rad): thumb_CMC_FE [-0.17, 1.92], thumb_CMC_AA [-0.35, 0.35], thumb_MCP_FE [-0.52, 1.40],
  thumb_MCP_AA [-0.35, 0.35], thumb_IP [0, 1.75]; index/middle/ring/pinky MCP_FE [-0.17, 1.57],
  MCP_AA [-0.35, 0.35], PIP [0, 1.75], DIP [0, 1.40]; pinky_CMC [0, 0.26].
Proportions: palm about 10 cm long and 8 cm wide, fingers 10 cm long, thumb 12 cm; the hand's wrist sits 5 cm
behind the grasp point. Each arm reaches about 0.80 m from its base.
Scene: a countertop microwave (about 0.6 m wide, 0.5 m deep, 0.36 m tall) stands on the table with its door facing the
robots. The door is hinged on its LEFT edge (+y side) and opens toward the robots by pulling the vertical handle on
the door's right edge; fully open it has swung 60-90 degrees toward the robots. The keypad is on the right part of the
microwave front, to the right of the door; the START button is the key marked by a bright green pad at the bottom of
the keypad. A hot dog lies on the table in front of the right arm; the microwave's turntable is inside, behind the door.
Success requires: the hot dog resting inside the microwave, the door closed, and the START button pressed (touched
with a fingertip while the door is closed and the hot dog is inside).
An inverse-kinematics layer converts targets into joint motion; targets are interpolated over several 0.1 s control
steps (about 0.2 m/s) and the approver limits each call to 0.25 m of travel and 1.0 rad of rotation, so prefer modest
steps and re-check the observation after each motion.
Cameras: each observation carries one image that tiles three 256x256 camera views side by side, labelled
'front_cam' | 'left_cam' | 'right_cam'. 'front_cam' is a fixed camera behind and above the robots looking forward at
the table (image left = the robots' left, +y). 'left_cam' / 'right_cam' are mounted on the back of each hand's wrist,
looking along the fingers.

State layout: ``state[arm_joint_pos]`` lists the 7 arm joint angles per arm; ``state[eef_state]`` gives the
grasp-point pose of each hand in the task frame (the same 12 quantities you command); ``state[<side>_hand_joint_pos]``
lists the 22 measured finger joint angles of that hand in exactly the joint order given above.
Fingertip force: ``state[<side>_fingertip_force_N]`` is the contact normal force (N) measured on each
fingertip's tactile pad; non-zero values mean that fingertip is touching something. ``state[arm_joint_eff]``
is the per-joint actuator torque (N·m) of each arm; it includes gravity load."""


def move_to_description(require_all=True):
    bounds = ", ".join(f"{n}: [{A.dim_bounds(n)[0]:.3g}, {A.dim_bounds(n)[1]:.3g}]" for n in A.DIM_NAMES)
    req = ("`targets` MUST contain ALL 56 dimension names with a numeric value each (the full bimanual action: "
           "6 end-effector values + 22 finger joint values per arm); a call with missing dimensions is rejected "
           "without executing any motion and still consumes one LLM call." if require_all else
           "Dimensions omitted from `targets` hold their current commanded value.")
    return (
        "Command absolute targets for the end-effector poses and finger joints of both arms/hands. "
        + req +
        " The controller interpolates linearly from the current commanded values to the targets over several "
        "0.1 s control steps (speed-limited). Angles are in radians and interpolate linearly without wrapping. "
        "Per-dimension bounds: " + bounds + "."
    )


TOOL_NOTE_DESCRIPTION = ("One or two plain sentences for the human operator watching the robot: describe the scene as it "
                         "currently looks (images, if any, and state) and state the goal of this motion. Shown live and in the saved transcript.")
HINDSIGHT_DESCRIPTION = ("What do you know now that you wish you had known at the start of this episode? Concrete, transferable facts "
                         "about this rig, task, or embodiment (camera mounting and extrinsics, table and base geometry, grasp point and "
                         "finger behaviour, controller behavior, metric scale), written as advice to a future agent attempting the same task. "
                         "Say 'none' if nothing qualifies.")
