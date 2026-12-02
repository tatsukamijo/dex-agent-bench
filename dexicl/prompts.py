"""System prompt, embodiment notes and tool descriptions. Mirrors the inspect-robots 'agent' policy protocol
(see docs/PROTOCOL.md) with the embodiment section rewritten for the bimanual Sharpa Wave rig."""
import os
import re
from . import actions as A

TASK = A.TASK

MAX_LLM_CALLS = 35


def system_prompt(max_calls=MAX_LLM_CALLS, n_demos=0, prior=False, episodes=1):
    stop = os.environ.get("DEXICL_STOP_ON_SUCCESS", "0") == "1"
    ep_line = ("" if episodes <= 1 else
               f" This trial consists of {'up to ' if stop else ''}{episodes} episodes in this one conversation"
               + (" and ends at the first episode scored a success" if stop else "") + ": when you call done or give_up (or exhaust the "
               f"budget), the episode is scored, the scene resets with a new object layout, and the next episode's initial observation "
               "is returned to you. Each episode has its own budget. This is a new embodiment and new sensors for you, so treat the "
               "early episodes as practice and use what you learn to do better in the later ones.")
    demo_line = ("" if n_demos == 0 else
                 f" The first user message also contains {n_demos} expert demonstration(s) of this task on this exact rig, "
                 "recorded as the same observation/move_to format you will produce; use them to infer the grasp strategy, "
                 "the approach geometry and the finger joint values.")
    demo_line += PRIOR_NOTE if prior else ""
    return (
        f"You are controlling a simulated robot embodiment named '{'sharpa_floating_right' if TASK.startswith('ds_') else 'sharpa_bimanual'}' through tool calls. "
        "Each observation message gives you the current proprioceptive state and camera images. "
        "Work toward the user's goal in small, deliberate motions; re-check the observation after every motion. "
        "Every move tool call must include a `note`: in one or two sentences, say what you observe in the current observation "
        "and why you chose this motion. The user is watching these notes to see what you see and what you decide, so write them for a human reader. "
        "Safety approvers clamp out-of-bounds and too-fast actions below you. "
        "Respond with exactly one tool call per turn. When the goal is achieved call done; if it cannot be achieved call give_up. "
        "Note what you are learning about this rig and task as you go: done and give_up will ask what you wish you had known from the start. "
        f"You have a budget of {max_calls} LLM calls" + (" per episode." if episodes > 1 else " for the whole trial.") + f"{ep_line}{demo_line}\n\n"
        "Embodiment notes:\n" + embodiment_notes()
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
the table (image left = the robots' left, +y). 'left_cam' / 'right_cam' are in-hand cameras mounted in front of each palm just
behind the wrist, looking along the fingers at the grasp region: that hand's fingertips appear at the bottom of its image, an
object in front of the palm (where the fingers close) appears above them. In 'right_cam' the thumb side is image right; in
'left_cam' the thumb side is image LEFT (both cameras show their hand the same way, so the left hand's thumb, on its other
side, appears on the left).

State layout: ``state[arm_joint_pos]`` lists the 7 arm joint angles per arm; ``state[eef_state]`` gives the
grasp-point pose of each hand in the task frame (the same 12 quantities you command); ``state[<side>_hand_joint_pos]``
lists the 22 measured finger joint angles of that hand in exactly the joint order given above.
Fingertip force: ``state[<side>_fingertip_force_N]`` is the contact normal force (N) measured on each
fingertip's tactile pad; non-zero values mean that fingertip is touching something. ``state[arm_joint_eff]``
is the per-joint actuator torque (N·m) of each arm; it includes gravity load."""


EMBODIMENT_NOTES_PICK = f"""Two identical 7-DoF arms (Franka Panda), prefixed left_ and right_, each carrying a 22-DoF Sharpa Wave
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
Scene: the table is empty except for one upright red can (radius 2.6 cm, height 10 cm, 100 g, with a white stripe)
standing in the middle of the table between the two arms (about 0.6-0.8 m forward of the rail, near y = 0). The can is light and round: it can be
grasped from the side (palm facing it, fingers wrapping around its far side, thumb over the top) or from above.
Success requires: at the end of the trial the can's bottom is at least 10 cm above the table top and the can is
touching the assigned hand (held, not thrown or dropped).
An inverse-kinematics layer converts targets into joint motion; targets are interpolated over several 0.1 s control
steps (about 0.2 m/s) and the approver limits each call to 0.25 m of travel and 1.0 rad of rotation, so prefer modest
steps and re-check the observation after each motion.
Cameras: each observation carries one image that tiles three 256x256 camera views side by side, labelled
'front_cam' | 'left_cam' | 'right_cam'. 'front_cam' is a fixed camera behind and above the robots looking forward at
the table (image left = the robots' left, +y). 'left_cam' / 'right_cam' are in-hand cameras mounted in front of each palm just
behind the wrist, looking along the fingers at the grasp region: that hand's fingertips appear at the bottom of its image, an
object in front of the palm (where the fingers close) appears above them. In 'right_cam' the thumb side is image right; in
'left_cam' the thumb side is image LEFT (both cameras show their hand the same way, so the left hand's thumb, on its other
side, appears on the left).

State layout: ``state[arm_joint_pos]`` lists the 7 arm joint angles per arm; ``state[eef_state]`` gives the
grasp-point pose of each hand in the task frame (the same 12 quantities you command); ``state[<side>_hand_joint_pos]``
lists the 22 measured finger joint angles of that hand in exactly the joint order given above.
Fingertip force: ``state[<side>_fingertip_force_N]`` is the contact normal force (N) measured on each
fingertip's tactile pad; non-zero values mean that fingertip is touching something. ``state[arm_joint_eff]``
is the per-joint actuator torque (N·m) of each arm; it includes gravity load."""


# Unlock-tablet task (dexicl.ipad_env): the rig text is shared with the other DexJoCo tasks (everything before "Scene:" and
# from the inverse-kinematics paragraph on), with the tablet scene in between. DEXICL_IPAD_RULE selects the press rule.
IPAD_RULE = os.environ.get("DEXICL_IPAD_RULE", "free")
_RIG_HEAD, _rest = EMBODIMENT_NOTES_PICK.split("Scene: ", 1)
_RIG_TAIL = _rest[_rest.index("An inverse-kinematics layer"):]
_IPAD_PRESS_RULE = (
    "A press registers when a fingertip of EITHER hand touches a digit disc (or the screen within 2.8 cm of the disc's centre), "
    "but only while the tablet is OFF its stand (lifted at least 2 cm and not touching it): one hand must hold the tablet in "
    "the air while a fingertip presses, or the holding hand's own thumb or finger can press. "
    if IPAD_RULE == "free" else
    "A press registers when a fingertip of the RIGHT hand touches a digit disc (or the screen within 2.8 cm of the disc's "
    "centre); the tablet does not have to be lifted for a press to count. ")
EMBODIMENT_NOTES_IPAD = _RIG_HEAD + (
    "Scene: a tablet (a 27 x 41 cm slab, 3 cm thick, about 150 g) leans on a low stand on the table, 0.62-0.74 m forward of\n"
    "the rail and near the table's centre line; its centre sits over the stand, about 15 cm above the table.\n"
    "It sits in landscape orientation with its screen facing the robots and leaning back about 30 degrees from vertical; the\n"
    "stand is a small dark block with a back plate that the tablet rests against. The screen shows ten round digit buttons\n"
    "(4.8 cm across) laid out like a phone keypad.\n"
    "Because the tablet is turned sideways the keypad is rotated in the images: seen from the robots, the digits 1, 2, 3 form\n"
    "the right-hand column of the keypad with 1 at the top and 3 at the bottom, and 0 is at the far left. Read the digits off\n"
    "the screen rather than assuming their positions. " + _IPAD_PRESS_RULE +
    "After a correct press the fingertip must lift off the screen before the next press counts; pressing a wrong digit locks\n"
    "the tablet for the rest of the episode. The tablet is light but large: it can be gripped by an edge between the fingers\n"
    "and thumb, or held from behind with the palm against its back while the fingers curl over its edge.\n"
    "Success requires: the digits 1, 2 and 3 registered in that order (the screen then changes to its unlocked picture).\n"
    "The observation text includes a state[tablet] line with the tablet's lift, which hands touch it, the digits registered\n"
    "so far and the next digit expected.\n") + _RIG_TAIL

# Peg-in-tray assembly (dexicl.assembly_env): same rig text, DexJoCo's bimanual_assembly objects.
ASSEMBLY_RULE = os.environ.get("DEXICL_ASSEMBLY_RULE", "free")
EMBODIMENT_NOTES_ASSEMBLY = _RIG_HEAD + (
    "Scene: a brass-coloured round peg (3.6 cm diameter, 22.5 cm long, about 25 g) lies flat on the table in front of the right\n"
    "arm, 0.70-0.75 m forward of the rail at y between -0.25 and -0.20, pointing roughly forward (+x) with its ROUND end\n"
    "toward the robots and its SQUARE end away from them: the first 13.5 cm from the round end are a cylinder, the rest is a\n"
    "square bar of the same width. A dark square tray (18 x 18 cm base, 1.4 cm thick, about 60 g, loose on the table) stands\n"
    "in front of the left arm, 0.70-0.80 m forward at y between 0.15 and 0.25, turned by up to 20 degrees; in its centre a\n"
    "raised square socket (walls 11 cm tall, 4 cm square opening, open at the top) is the hole. The peg's round section fits\n"
    "the socket with about 2 mm of clearance, so the peg must be held vertical, round end down, and centred over the opening\n"
    "before it is pushed down; pushing while the tray slides or tilts fails, so the tray is best held still with the other hand.\n"
    "Success requires: the peg's round end resting on the socket's bottom plate for 0.6 s.\n"
    "The observation text includes a state[assembly] line with the distance from the peg's round end to the socket bottom,\n"
    "whether that end is inside the socket, how vertical the peg is relative to the socket axis (cosine), which hands touch\n"
    "the peg and the tray, and whether the peg is resting on the bottom.\n") + _RIG_TAIL

# Bottle opening (dexicl.bottle_env): same rig text, a capped bottle between the arms.
EMBODIMENT_NOTES_BOTTLE = _RIG_HEAD + (
    "Scene: a glass lab bottle with a blue screw cap stands upright on the table between the two arms, 0.60-0.70 m forward of\n"
    "the rail at y between -0.02 and +0.10. It is 12.4 cm tall: a 6.2 cm wide cylindrical body (0-8.5 cm), a short shoulder\n"
    "and neck, and a wide ribbed blue cap 5.3 cm across and 2.5 cm tall on top (9.9-12.4 cm above the table).\n"
    "The bottle weighs about 250 g and stands loose on a slippery base. The cap turns about the bottle's axis like a screw cap:\n"
    "turning it counterclockwise seen from above loosens it, it cannot be tightened past closed, and it only turns when\n"
    "twisted with a firm grip, more firmly than it takes to spin the whole bottle on the table, so a cap twisted without\n"
    "the bottle being held mostly spins the bottle. An orange mark on the side of the cap and a black mark on the bottle's\n"
    "shoulder show how far the cap has turned. Hand yaw is limited to [-pi, pi] and each move to 1 rad of rotation.\n"
    "Success requires: the cap turned at least one full turn (360 degrees) counterclockwise relative to the bottle, and the\n"
    "bottle standing upright at the end.\n"
    "The observation text includes a state[bottle] line with how far the cap has turned relative to the bottle, how far the\n"
    "bottle itself has turned, whether it is upright, and which hands touch the cap and the bottle.\n") + _RIG_TAIL


# Door opening (dexicl.door_env): same rig text, a latched door in a frame / a cabinet with a hinged middle door.
EMBODIMENT_NOTES_DOOR = _RIG_HEAD + (
    "Scene: a wooden door in a white frame stands on the far side of the table, facing you, its plane 0.88-0.98 m forward of\n"
    "the rail and its centre at y between +0.01 and +0.07. The door is 36 cm wide and 44 cm tall (3-47 cm above the table),\n"
    "hinged on its left edge (the +y side) and opening toward you (-x); it cannot open away from you. A metal lever handle\n"
    "22 cm above the table, 5 cm in from the door's right edge (-y side), sticks out about 6 cm toward you and points toward\n"
    "the hinge (+y), 12 cm long; an orange mark is at its tip. The door is latched: it only swings while the lever is pressed\n"
    "down at least 35 degrees (at most 70); released, the lever springs back up and, once the door is back in the frame, the\n"
    "latch snaps in again. A small stop on the frame keeps the door from swinging away from you.\n"
    "Success requires: the door opened at least 45 degrees toward you.\n"
    "The observation text includes a state[door] line with the door's opening angle, how far the lever is pressed, whether the\n"
    "door is latched, and which hands touch the lever and the door.\n") + _RIG_TAIL
EMBODIMENT_NOTES_CABINET = _RIG_HEAD + (
    "Scene: a dark wooden cabinet, 34 cm wide, 28 cm deep and 52 cm tall, stands on the far side of the table facing you, its\n"
    "centre 0.92-1.00 m forward of the rail (front face 14 cm closer) at y between +0.01 and +0.07. It has a fixed drawer at\n"
    "the bottom and one at the top, each with a horizontal bar handle, and between them (18-34 cm above the table) a middle\n"
    "compartment closed by a door 30 cm wide and 14 cm tall. The door is hinged on its right edge (the -y side) and opens toward\n"
    "you (-x); a vertical metal bar handle, 10 cm long and 3.5 cm out from the door, sits 3.5 cm in from its left edge (+y\n"
    "side). A magnetic catch holds the door shut: within the first 4 degrees it takes a firm pull (about 2-3 N at the handle);\n"
    "beyond that it swings freely. An orange mark is at the door's top right corner.\n"
    "Success requires: the middle door opened at least 60 degrees toward you.\n"
    "The observation text includes a state[cabinet] line with the door's opening angle, whether it is still held by the\n"
    "catch, and which hands touch the bar handle and the door.\n") + _RIG_TAIL


# DexSuite tasks (dexicl.dexsuite_env): one floating right Sharpa Wave hand, same pose convention as the rig.
_DS_HEAD = f"""One 22-DoF Sharpa Wave five-fingered RIGHT hand on a floating wrist (no arm): the wrist is moved directly to any
pose, so there is no reach limit or arm to collide with. All names are prefixed right_. The hand is controlled by a
pose target for its grasp point and by finger joint-position targets.
World frame: +x forward over the table (away from where a robot would stand), +y left, +z up; the table top is at z = 0
and the hand starts above the table at about x = 0.4, y = 0, z = 0.52 (grasp point a little lower).
- right_x, right_y, right_z: grasp-point position in meters in the world frame. The grasp point is the centre of the
  hand's grip: in front of the palm, 5 cm from the palm surface, 6 cm along the fingers from the wrist (an object
  enclosed by the fingers and thumb has its centre there).
- right_yaw: hand rotation in radians about vertical, relative to the episode's start orientation; 0 keeps the start
  orientation and positive turns counterclockwise seen from above.
- right_pitch, right_roll: hand tilt in radians relative to the start orientation. Rotations are applied in the order
  yaw, pitch, roll to the start orientation. pitch +1.57 = fingers point straight down with the palm facing back (-x);
  roll turns the hand about its own finger axis: roll +1.57 = palm faces RIGHT (-y), roll -1.57 = palm faces LEFT (+y),
  thumb up in both. state[hand_pose] reports where the palm actually faces.
- At the start orientation the palm faces DOWN, the fingers point forward (+x) and the thumb points left (+y).
  Flexing the fingers curls them toward the palm.
- Finger joints (22, radians): right_<joint> with <joint> in
  {', '.join(A.HAND_JOINTS)}.
  FE = flexion (positive curls the finger toward the palm), AA = abduction/adduction (sideways spread),
  PIP/DIP/IP = middle/distal knuckle flexion, pinky_CMC = palm cupping. 0 is a fully open flat hand.
  Joint ranges (rad): thumb_CMC_FE [-0.17, 1.92], thumb_CMC_AA [-0.35, 0.35], thumb_MCP_FE [-0.52, 1.40],
  thumb_MCP_AA [-0.35, 0.35], thumb_IP [0, 1.75]; index/middle/ring/pinky MCP_FE [-0.17, 1.57],
  MCP_AA [-0.35, 0.35], PIP [0, 1.75], DIP [0, 1.40]; pinky_CMC [0, 0.26].
Proportions: palm about 10 cm long and 8 cm wide, fingers 10 cm long, thumb 12 cm.
"""
_DS_TAIL = """Targets are interpolated over several 0.1 s control steps (about 0.4 m/s) and the approver limits each call to
0.25 m of travel and 1.0 rad of rotation per angle, so prefer modest steps and re-check the observation after each motion.
The wrist is stiff but not rigid: pushing hard against fixed objects leaves the hand short of its commanded pose
(state[hand_pose] then says NOT reached).
Cameras: each observation carries one image that tiles three 224x224 views side by side, labelled 'front' | 'overhead' |
'wrist'. 'front' is a fixed camera beyond the far end of the table (x = 1.3 m, 0.5 m up) looking back toward the hand's
start, so the hand appears small near the top centre and image left = world -y (the hand's right), image right = +y.
'overhead' looks straight down from 1.35 m above x = 0.4: image up = +x (forward), image left = +y. 'wrist' is mounted
on the back of the hand looking along the fingers: the fingertips appear at the top edge of its image.

State layout: ``state[eef_state]`` gives the measured grasp-point pose (the same 6 quantities you command);
``state[right_hand_joint_pos]`` lists the 22 measured finger joint angles in exactly the joint order given above;
``state[right_finger_torque_Nm]`` lists the 22 finger joint torques in the same order (they rise when a finger presses
on something)."""
EMBODIMENT_NOTES_DS_SAFE = _DS_HEAD + """Scene: a small metal safe stands on the table to the LEFT of the hand's start, around x = 0.58, y = 0.60 (each
episode moves it up to 3 cm and turns it up to 10 deg). Its door faces right (toward -y, toward the hand's start). On
the door is a handle that turns about the axis through the door (like a wheel or lever) and a dial. The door is bolted
until the handle has been turned a quarter turn (90 deg, either direction); once unlocked the bolt stays released. The
door is hinged on one vertical edge and swings outward.
Success requires: the handle has unlocked the door AND the door is opened at least 45 deg.
The observation text includes a state[safe] line with the handle's turn, whether the door is unlocked, the door's
opening angle and the handle's position.
""" + _DS_TAIL
EMBODIMENT_NOTES_DS_COFFEE = _DS_HEAD + """Scene: a coffee machine and a mug stand on the table in front of the hand (positions vary per episode). The
machine has a tray under its spout where a mug goes.
Success requires: the mug's centre is within 6 cm of the tray spot (in 3D, so it must stand on the tray, not hover) AND
the mug is turned more than 63 deg (1.1 rad) about vertical from the tray's reference direction (this is how the task
scores the mug's orientation on the tray; the state line reports the current turn).
The observation text includes a state[coffee] line with the mug's position, the tray spot, the distance between them
and the mug's turn.
""" + _DS_TAIL


def move_to_description(require_all=True):
    names = A.ACTION_DIM_NAMES
    bounds = ", ".join(f"{n}: [{A.action_dim_bounds(n)[0]:.3g}, {A.action_dim_bounds(n)[1]:.3g}]" for n in names)
    if A.FINGER_SPACE == "tips":
        what = "6 end-effector values + 15 fingertip coordinates per hand"
        head = ("Command absolute targets for the end-effector poses of both arms and the fingertip positions of both hands. "
                "Fingertip coordinates are metres in the hand's wrist frame, the same frame and units as state[<side>_fingertips_m]; "
                "an inverse-kinematics solver converts the five fingertip targets of a hand into its 22 finger joint angles "
                "(unreachable or self-intersecting targets are approximated). ")
    else:
        what = "6 end-effector values + 22 finger joint values per arm"
        head = "Command absolute targets for the end-effector poses and finger joints of both arms/hands. "
    if A.GRASP_TOOL:
        what = "6 end-effector values per arm"
        head = ("Command absolute targets for the end-effector poses of both arms. The fingers keep their current commanded "
                "posture; set them with the grasp tool. ")
    if len(A.SIDES) == 1 and not A.GRASP_TOOL:
        what = "6 hand-pose values + 22 finger joint values"
        head = "Command absolute targets for the hand pose and the finger joints of the one hand. "
    req = (f"`targets` MUST contain ALL {len(names)} dimension names with a numeric value each (the full {'bimanual ' if len(A.SIDES) == 2 else ''}action: {what}); "
           "a call with missing dimensions is rejected without executing any motion and still consumes one LLM call." if require_all else
           "Dimensions omitted from `targets` hold their current commanded value.")
    return (head + req +
            " The controller interpolates linearly from the current commanded values to the targets over several "
            "0.1 s control steps (speed-limited). Angles are in radians and interpolate linearly without wrapping. "
            "Per-dimension bounds: " + bounds + ".")


FINGER_PARAGRAPH_TIPS = """- Fingertip targets (15 per hand, metres): left_<finger>_tip_x / _y / _z and right_<finger>_tip_x / _y / _z for
  <finger> in thumb, index, middle, ring, pinky, expressed in that hand's wrist frame: origin at the wrist, +z along the
  fingers toward the fingertips, +x out of the palm (the side an object is held against), +y across the palm toward the
  thumb side for the right hand (for the left hand the thumb is on the -y side). An inverse-kinematics solver turns the
  five fingertip targets into the 22 finger joint angles. The fully open flat hand has all fingertips near x = 0 with the
  four fingers at z about 0.17-0.20 (read state[<side>_fingertips_m] at the start); curling a finger moves its tip toward
  +x and to smaller z; a closed grasp brings the finger tips and the thumb tip together in front of the palm (x about 0.03-0.07).
  The grasp point you command with <side>_x/y/z sits at (0.05, 0, 0.06) in this same frame: 5 cm out from the palm, 6 cm along the
  fingers from the wrist origin, so an object centred at the grasp point is enclosed by fingertips commanded around that point.
  The fingers are position-controlled: to grip, command the fingertips 1-2 cm inside the object's surface (the grip force comes
  from that penetration); commanding exactly the measured contact positions gives no grip, and going much deeper pushes the object out.
  Targets outside the finger workspace are approximated by the nearest reachable posture."""
STATE_TIPS_SENTENCE = (" ``state[<side>_fingertips_m]`` lists the measured fingertip positions (thumb, index, middle, ring, pinky) "
                       "of that hand in its wrist frame in metres: the same frame and units as your fingertip targets.")
if A.FINGER_SPACE == "tips":
    _pat = re.compile(r"- Finger joints \(22 per hand, radians\):.*?pinky_CMC \[0, 0\.26\]\.", re.S)
    _state_pat = "lists the 22 measured finger joint angles of that hand in exactly the joint order given above."
    _state_new = "is not reported in this configuration." + STATE_TIPS_SENTENCE
    _hands = "the hands by finger joint-position targets."
    _hands_new = "the hands by fingertip position targets (solved to finger joint angles)."
    EMBODIMENT_NOTES = _pat.sub(FINGER_PARAGRAPH_TIPS, EMBODIMENT_NOTES).replace(_state_pat, _state_new).replace(_hands, _hands_new)
    EMBODIMENT_NOTES_MICROWAVE = _pat.sub(FINGER_PARAGRAPH_TIPS, EMBODIMENT_NOTES_MICROWAVE).replace(_state_pat, _state_new).replace(_hands, _hands_new)
    EMBODIMENT_NOTES_PICK = _pat.sub(FINGER_PARAGRAPH_TIPS, EMBODIMENT_NOTES_PICK).replace(_state_pat, _state_new).replace(_hands, _hands_new)
    # The tablet and assembly notes were stitched from the pick notes above, before this rewrite: apply it to them too.
    for _n in ("EMBODIMENT_NOTES_IPAD", "EMBODIMENT_NOTES_ASSEMBLY", "EMBODIMENT_NOTES_BOTTLE"):
        globals()[_n] = _pat.sub(FINGER_PARAGRAPH_TIPS, globals()[_n]).replace(_state_pat, _state_new).replace(_hands, _hands_new)


# Agents read "roll tilts the hand toward the arm's left" as "the palm turns to face left" and chose the wrong sign for every
# side grip (bottle trials, 2026-10-25): with DEXICL_POSE_WORDS the roll is described by where the palm turns, with worked poses.
_ROLL_OLD = ("positive roll tilts the hand toward\n  the arm's left (+y at yaw 0). Rotations are applied in the order yaw, pitch, "
             "roll to the start orientation.")
_ROLL_NEW = ("roll turns the hand about\n  its own finger axis. Rotations are applied in the order yaw, pitch, roll to the start "
             "orientation. Where the palm ends up\n  (both hands, yaw 0): roll +1.57 = palm faces RIGHT (-y), roll -1.57 = palm "
             "faces LEFT (+y), so a hand standing\n  to the LEFT of an object grips it from the side with roll about +1.57 (palm "
             "facing right, toward it, thumb up) and a hand\n  to the RIGHT of an object with roll about -1.57 (palm facing left, thumb up); pitch +1.57 = fingers point "
             "straight down with the palm facing\n  back toward the robots (-x); pitch +1.57 with yaw +1.57 = fingers down, palm "
             "facing right (-y); with yaw -1.57 = fingers\n  down, palm facing left (+y). state[hand_pose] reports where each palm "
             "actually faces.")
_STATE_OLD = "grasp-point pose of each hand in the task frame (the same 12 quantities you command);"
_STATE_NEW = (_STATE_OLD + " ``state[hand_pose]`` says in words, per hand, where the palm faces, where the fingers and the "
              "thumb point (forward = +x, left = +y, up = +z) and how far the hand is from its commanded pose;")
if A.POSE_WORDS:
    for _n in ("EMBODIMENT_NOTES_MICROWAVE", "EMBODIMENT_NOTES_PICK", "EMBODIMENT_NOTES_IPAD", "EMBODIMENT_NOTES_ASSEMBLY",
               "EMBODIMENT_NOTES_BOTTLE"):
        assert _ROLL_OLD in globals()[_n] and _STATE_OLD in globals()[_n], _n
        globals()[_n] = globals()[_n].replace(_ROLL_OLD, _ROLL_NEW).replace(_STATE_OLD, _STATE_NEW)


GRASP_TOOL_NOTES = """
Grasp tool (finger control in this configuration): move_to sets only the hand poses. The fingers are set with
grasp(side, grasp_id, overrides, note), which drives one hand's 22 finger joints to a grasp template from the GRASP
taxonomy (Feix et al. 2016; the figure in the first user message shows the human grasps) realised on this hand. `overrides`
optionally replaces individual joint angles of the template (joint names as in the finger joint list above, without the
side prefix; radians, in that hand's own convention). The fingers move to the posture at the normal finger speed and the
arm holds its pose. Each template lists the fingers that make contact and target fingertip forces: the observation after a
grasp call reports the measured fingertip forces next to these targets; the report also names the body each finger touches
(e.g. the object versus the table), so force on the table or a pushed object is not mistaken for grip. If the grip is too
weak, close the contact fingers further with overrides and call grasp again. release(side, note) opens that hand fully. Template angles are for the RIGHT hand; for the left hand the abduction joints
(the *_AA joints) are applied with the opposite sign automatically.
Grasp templates (grasp_id, name, class, opposition, virtual fingers, thumb, typical objects, contact fingers with target forces,
template joint angles):
"""


def embodiment_notes():
    """The embodiment notes of the current task (DEXICL_TASK).
    DEXICL_SCENE_NOTES=0 drops the task-specific "Scene: ... Success requires: ..." paragraph (generalization test: the agent
    gets only the embodiment, the controller and the cameras, and learns the scene from the instruction and the images)."""
    notes = {"microwave": EMBODIMENT_NOTES_MICROWAVE, "pick": EMBODIMENT_NOTES_PICK, "ipad": EMBODIMENT_NOTES_IPAD,
             "assembly": EMBODIMENT_NOTES_ASSEMBLY, "bottle": EMBODIMENT_NOTES_BOTTLE,
             "door": EMBODIMENT_NOTES_DOOR, "cabinet": EMBODIMENT_NOTES_CABINET,
             "ds_open_safe": EMBODIMENT_NOTES_DS_SAFE, "ds_make_coffee": EMBODIMENT_NOTES_DS_COFFEE}.get(TASK, EMBODIMENT_NOTES)
    if A.GRASP_TOOL:
        from dexicl import grasps as _GR
        notes = notes.replace("the hands by finger joint-position targets.", "the hands by grasp templates (grasp tool, below).")
        notes += GRASP_TOOL_NOTES + _GR.table_text()
    if os.environ.get("DEXICL_SCENE_NOTES", "1") == "0":
        import re
        notes, n = re.subn(r"\nScene: .*?(?=\nAn inverse-kinematics layer)", "", notes, count=1, flags=re.S)
        assert n == 1, "DEXICL_SCENE_NOTES=0: scene paragraph not found"
    return notes


TOOL_NOTE_DESCRIPTION = ("One or two plain sentences for the human operator watching the robot: describe the scene as it "
                         "currently looks (images, if any, and state) and state the goal of this motion. Shown live and in the saved transcript.")
HINDSIGHT_DESCRIPTION = ("What do you know now that you wish you had known at the start of this episode? Concrete, transferable facts "
                         "about this rig, task, or embodiment (camera mounting and extrinsics, table and base geometry, grasp point and "
                         "finger behaviour, controller behavior, metric scale), written as advice to a future agent attempting the same task. "
                         "Say 'none' if nothing qualifies.")

# ---- VITRA-1M human hand priors (run_trial --prior-port; tools served by dexicl.mcp_server through dexicl.prior) ----
# DEXICL_PRIOR_PROMPT selects how strongly the system prompt pushes the agent to use them: "soft" (tools are merely
# described) or "guided" (retrieval + finger replay is the prescribed grasp procedure).
PRIOR_PROMPT = os.environ.get("DEXICL_PRIOR_PROMPT", "guided")
# DEXICL_EXPERIENCE_TOOLS selects the agent-facing experience interface:
#   "video"  (default) one tool, retrieve_past_experience, that returns the best-matching clips as raw video frames and nothing
#            else (no hand-pose overlay, no fingertip numbers, no replay);
#   "legacy" the interface of the runs up to 2026-10-21: retrieve_hand_prior (text + fingertip keyframes), inspect_experience,
#            replay_fingers, replay_hand.
EXPERIENCE_TOOLS = os.environ.get("DEXICL_EXPERIENCE_TOOLS", "video")
assert EXPERIENCE_TOOLS in ("video", "legacy"), EXPERIENCE_TOOLS
# Clips returned per retrieve_past_experience call. Fixed on the harness side (2026-10-22): the agent used to pass hand and k
# itself and narrowed the search to its pre-chosen hand and one clip, which defeated the point of showing it several clips
# from either hand and letting it decide the arm from what the humans did.
EXPERIENCE_K = int(os.environ.get("DEXICL_EXPERIENCE_K", "4"))
# DEXICL_EXPERIENCE_VIEW: "annotated" (default) = frames cropped to the hands with the reconstructed hands drawn on them and
# per-frame / per-clip motion numbers (tools/vitra1m/annotate.py); "raw" = the uncropped video frames only (runs before 2026-10-25).
EXPERIENCE_VIEW = os.environ.get("DEXICL_EXPERIENCE_VIEW", "annotated")
assert EXPERIENCE_VIEW in ("annotated", "raw"), EXPERIENCE_VIEW
EXPERIENCE_LEGEND = (
    "Drawn on each frame (the frames are cropped to follow the hands): the person's hands as reconstructed from the video, the "
    "left hand in pink labelled L and the right hand in cyan labelled R; fingertip dots: red thumb, orange index, yellow middle, "
    "green ring, violet pinky; a white arrow from each wrist to where it is in the next frame. At the bottom of each frame, per "
    "hand: 'turn' = how far that hand has rotated about its own long axis (wrist to middle knuckle) since the clip's first frame, "
    "in degrees, positive = counterclockwise as seen looking from the wrist toward the fingertips; 'gap' = distance from the "
    "thumb tip to the index tip. Under each clip's caption, one line per hand sums up its motion over the clip in that hand's "
    "own directions at the start of the clip (toward its fingertips, toward its palm, toward its thumb side), which carry over to "
    "your hand. The reconstruction is estimated from the video and can be off by a few centimetres and some degrees.")
assert 1 <= EXPERIENCE_K <= 8, EXPERIENCE_K

PRIOR_NOTE_VIDEO = (
    " You have access to a record of past human experience: hundreds of thousands of short egocentric video clips of human "
    f"hands doing everyday tasks in kitchens. Search it by words with retrieve_past_experience(instruction): it returns the "
    f"{EXPERIENCE_K} clips whose description best matches your sentence, most relevant first, from either hand, each as a strip "
    "of video frames from the start to the end of the clip" + (", with the person's hands drawn on the frames and their motion "
    "given in numbers (wrist travel and turn in the hand's own directions, thumb-index gap)" if EXPERIENCE_VIEW == "annotated" else "") + ". Describe the object and the manipulation in your sentence, not a "
    "hand or a side: the clip descriptions mention hands, so naming one would skew the search toward it. Study the clips before "
    "acting: which hand the people used and from which side it came, how the wrist is oriented when it makes contact, which part "
    "of the object it takes hold of, how the fingers close, and how the object moves. If the goal names no hand, both arms are "
    "yours to use: decide which arm to use from the clips, after looking at them, not before. If the goal assigns you a hand, "
    "keep to it; clips of the other hand still apply, reflected left-to-right. This is required, not optional: in every episode, "
    "retrieve past experience for the manipulation you are about to do before your first move, so that neither arm has been sent "
    "toward the object before you have seen the clips. In the note of your first move after a retrieval, which may run to three "
    "or four sentences as an exception to the two-sentence rule, name the clip you are following by its id, the arm you chose and "
    "why, and what else you took from the clip. Each call consumes one LLM call.")

PRIOR_NOTE_SOFT = (
    " You also have two tools backed by a database of about 450k short egocentric video episodes of human hands in "
    "kitchens (Ego4D) with reconstructed 3D hand motion. retrieve_hand_prior(instruction, hand, k) returns the k episodes "
    "whose language description is closest to your instruction, each with an id, its duration and the thumb-to-index "
    "fingertip gap at its start / middle / end. replay_fingers(prior_id, note, hand, speed, segment) replays that "
    "episode's finger motion on the robot hand (retargeted from the human hand, one control step per video frame) while "
    "the wrist stays where it is; afterwards the fingers hold the final posture. The human wrist motion is not replayed: "
    "first place the hand with move_to so the object sits at the grasp point in the right orientation, then replay the "
    "human finger closure (segment 'close' = up to the tightest thumb-index pinch, 'all' = the whole episode, 'open' = "
    "from the tightest pinch on), then move the wrist again with move_to. Each of these tools consumes one LLM call.")

PRIOR_NOTE_GUIDED = (
    " You also have two tools backed by a database of about 450k short egocentric video episodes of human hands in "
    "kitchens (Ego4D) with reconstructed 3D hand motion; they are your prior for HOW a human hand closes on this kind of "
    "object, and the required grasp procedure is built around them:\n"
    "(1) Before your first grasp attempt, call retrieve_hand_prior(instruction, hand, k) with a short imperative sentence "
    "describing the manipulation (for example 'Pick up the can from the table.') for the hand you control. It returns the "
    "k closest human episodes, each with an id, its duration and the thumb-to-index fingertip gap at its start / middle / "
    "end in cm (a gap that shrinks is a closing grasp).\n"
    "(2) Choose the episode whose description and gap trajectory best match the object and the grasp you intend.\n"
    "(3) Only the finger motion of the episode is replayed, never the human wrist motion, so first place the hand with "
    "move_to such that the object sits at the grasp point in the orientation that grasp implies (for a standing can a human "
    "usually wraps the fingers around its side with the palm facing it, or closes down over it from above), with the fingers "
    "open.\n"
    "(4) Close the hand with replay_fingers(prior_id, note, hand, speed, segment='close'): it replays the human finger "
    "closure retargeted to the 22 Sharpa joints, one control step per video frame, while the wrist stays put; afterwards "
    "the fingers hold the final posture. Do not hand-write finger joint targets for the initial closure.\n"
    "(5) Then lift with move_to, keeping the finger joints at the values the replay left them at: copy them from "
    "state[<side>_hand_joint_pos] of the latest observation into your move_to targets (tightening them slightly is fine).\n"
    "If the grasp fails, re-position and repeat from (3), possibly with another retrieved episode or segment ('all' = the "
    "whole episode, 'open' = from the tightest pinch on). Each of these tools consumes one LLM call.")

PRIOR_NOTE_GUIDED_TIPS = (
    " You have access to a massive record of prior human experience: hundreds of thousands of short clips of human hands "
    "doing everyday tasks, with their 3D hand motion. Search it by words with retrieve_hand_prior(instruction, hand, k). "
    "Each result gives the human's fingertip positions at the start, middle and end of the clip, already mapped to this "
    "robot hand in the same frame and units as state[<side>_fingertips_m] and your fingertip targets (finger motion only, "
    "no wrist motion). Use what you retrieve as a prior for how to grasp: command those fingertip postures with move_to, "
    "replay the clip's finger motion with replay_fingers, or replay the clip's wrist motion and fingers together with "
    "replay_hand (the robot hand follows how the human's wrist moved, starting from where the hand is now); "
    "inspect_experience(prior_id, what) shows a clip's video frames ('video'), its fingertip trajectory ('trajectory'), how "
    "its wrist moved ('hand_motion') or the clips just before and after it in the same video ('neighbors'). This is required, not "
    "optional: in every episode, before your "
    "first attempt to close the hand on the object, search your experience for the manipulation you are about to do and base "
    "your grasp posture on a retrieved clip; say in your notes which clip you are following. Each of these tools consumes one "
    "LLM call.")

PRIOR_NOTE_GUIDED_JOINTS = (
    " You have access to a massive record of prior human experience: hundreds of thousands of short clips of human hands "
    "doing everyday tasks, with their 3D hand motion. Search it by words with retrieve_hand_prior(instruction, hand, k); each "
    "result gives the clip's description, duration and thumb-to-index gap over time. Use what you retrieve as a prior for how "
    "to grasp and manipulate: replay a clip's finger motion on the robot hand with replay_fingers (the wrist stays where you put "
    "it), or inspect it with inspect_experience(prior_id, what) ('video' = its frames, 'trajectory' = its finger motion, "
    "'hand_motion' = how its wrist moved, 'neighbors' = the clips before/after it), or replay wrist and fingers together with "
    "replay_hand. This is required, not optional: in every episode, before your first attempt to "
    "grasp or pull anything, search your experience for the manipulation you are about to do and base your hand motion on a "
    "retrieved clip; say in your notes which clip you are following. Each of these tools consumes one LLM call.")

# DEXICL_REFLECT=1 (2026-10-26): after an episode that was not a success, the next episode opens with a reflection step: the
# agent must call analyze_failure (what went wrong, its cause, and a search aimed at that failure) before any move. The
# whole-task query kept returning the same clips, so the agent is pushed to search for the part that failed instead.
REFLECT = os.environ.get("DEXICL_REFLECT", "0") == "1"
REFLECT_NOTE = (
    " After an episode that was not scored a success, the next episode starts with a reflection step: before any move, call "
    "analyze_failure(what_happened, cause, instruction) once. Look back at the observations of the failed episode, say what went "
    "wrong and when it started to go wrong, find the cause in your own actions, and search for human experience that shows how "
    "to do exactly the part that failed, not the whole task again (for example, if a handle slipped out of the fingers while "
    "pulling, search for how people hook their fingers behind a handle, not for 'open the door' again). This search counts as "
    "the episode's required retrieval; in the note of your first move after it, say what you will do differently and which "
    "clip shows it.")
ANALYZE_FAILURE_DESCRIPTION = (
    "Reflect on the previous, failed episode and search past human experience for how to avoid that failure. `what_happened`: "
    "what went wrong in the previous episode, from what you observed: the moment it started to go wrong and how it ended. "
    "`cause`: the cause in your own actions, in one or two sentences. `instruction`: a short imperative search sentence naming "
    "the object and the specific part of the manipulation that failed, not the whole task, with no hand or side in it. Returns "
    f"the {EXPERIENCE_K} best-matching clips exactly as retrieve_past_experience does. Required once at the start of an episode "
    "that follows a failed one, before any move. Consumes one LLM call.")

PRIOR_NOTE = (PRIOR_NOTE_VIDEO + (REFLECT_NOTE if REFLECT else "") if EXPERIENCE_TOOLS == "video" else
              (PRIOR_NOTE_GUIDED_TIPS if A.FINGER_SPACE == "tips" else PRIOR_NOTE_GUIDED_JOINTS) if PRIOR_PROMPT == "guided" else PRIOR_NOTE_SOFT)
if os.environ.get("DEXICL_MW_GOAL", "full") == "open":
    EMBODIMENT_NOTES_MICROWAVE = EMBODIMENT_NOTES_MICROWAVE.replace(
        "Success requires: the hot dog resting inside the microwave, the door closed, and the START button pressed (touched\n"
        "with a fingertip while the door is closed and the hot dog is inside).",
        "Success requires: the microwave door swung open by at least 60 degrees toward the robots (pull the handle on the door's\n"
        "right edge). The hot dog and the START button are not part of this task.")
if os.environ.get("DEXICL_HAND_CAM", "inhand") == "original":
    _orig = ("'left_cam' / 'right_cam' are mounted on the back of each hand's wrist,\nlooking along the fingers.")
    for _n in ("EMBODIMENT_NOTES_MICROWAVE", "EMBODIMENT_NOTES_PICK"):
        _v = globals()[_n]
        _i = _v.find("'left_cam' / 'right_cam' are in-hand cameras")
        if _i >= 0:
            _j = _v.find("thumb side of that hand.", _i) + len("thumb side of that hand.")
            globals()[_n] = _v[:_i] + _orig + _v[_j:]

RETRIEVE_PAST_EXPERIENCE_DESCRIPTION = (
    "Search a record of past human experience (hundreds of thousands of short egocentric video clips of human hands doing "
    "everyday tasks) by language and look at the best matches. `instruction`: a short imperative sentence naming the object and "
    "the manipulation, with no hand or side in it (clip descriptions mention hands, so 'left' or 'right' in your sentence would "
    f"skew the search toward that hand), e.g. 'Pull the microwave door open by its handle.'. Returns the {EXPERIENCE_K} best-matching clips in rank "
    "order, from either hand (the search is not filtered by hand and the number of clips is fixed): for each clip, one line "
    "with its id (P1, P2, ...), description, which hand the person used and duration, followed by one image: the clip's video "
    "frames from start to end, left to right, top row before bottom row"
    + (", cropped to the hands, with the person's reconstructed hands drawn on them, and a line per hand with the hand's motion in "
       "numbers (how far the wrist moved and turned, how the thumb-index gap changed)" if EXPERIENCE_VIEW == "annotated" else "")
    + ". Consumes one LLM call.")

RETRIEVE_PRIOR_DESCRIPTION = (
    "Search a database of ~450k human-hand video episodes (egocentric kitchen videos with reconstructed 3D hand motion) by "
    "language. `instruction`: a short imperative sentence describing the hand action, e.g. 'Pick up the can from the table.'; "
    "`hand`: 'left' or 'right' (default: the hand you control); `k`: number of episodes (1-10). Returns one line per "
    "episode: an id (P1, P2, ...), its description, duration and the thumb-to-index fingertip gap at start / middle / end "
    "in cm. Use the ids with replay_fingers. Consumes one LLM call.")

INSPECT_EXPERIENCE_DESCRIPTION = (
    "Look closer at a retrieved human clip. `prior_id`: an id from retrieve_hand_prior (or from an earlier inspect_experience); "
    "`what`: 'video' returns six frames of the clip's egocentric video (start to end) so you can see how the human grasps; "
    "'hand_motion' returns how the human's wrist moved during the clip (translation in cm and rotation, relative to its start, in "
    "the robot hand's frame: +x out of the palm, +y thumb side, +z along the fingers); "
    "'trajectory' returns the clip's whole fingertip trajectory mapped to this robot hand, one line per 0.1 s with the "
    "thumb-index gap, in the same frame and units as state[<side>_fingertips_m]; 'neighbors' returns the clips recorded just "
    "before and after it in the same video (what the person did next, e.g. lifting or carrying), with new ids. Consumes one LLM call.")

REPLAY_HAND_DESCRIPTION = (
    "Replay a retrieved human clip's wrist motion AND finger motion together on the robot hand: the hand follows the human wrist's "
    "relative translation and rotation starting from where the hand is now (so position the hand first), while the fingers replay "
    "the clip's finger motion, one 0.1 s control step per video frame, speed-limited like move_to. `prior_id`: an id from "
    "retrieve_hand_prior / inspect_experience; `note`: what you observe and why; `hand`: 'left' or 'right'; `speed`: playback factor "
    "(0.1-4); `segment`: 'all', 'close' (start to the tightest thumb-index pinch) or 'open' (from the pinch on); `translation_scale`: "
    "scales the wrist travel (0-2, 1 = as the human). Returns the execution report and the new observation. Consumes one LLM call.")

REPLAY_FINGERS_DESCRIPTION = (
    "Replay the finger motion of a retrieved human hand episode on the robot hand, retargeted from the human hand to the "
    "22 Sharpa finger joints and executed densely (one 0.1 s control step per video frame, speed-limited like move_to). "
    "The wrist pose and the other hand keep their current commanded values; the human wrist motion is not replayed, so "
    "position the hand with move_to first. `prior_id`: an id returned by retrieve_hand_prior; `note`: what you observe and "
    "why you replay this episode now; `hand`: 'left' or 'right' (default: the hand you control); `speed`: playback speed "
    "factor (1 = human real time, 0.5 = half speed); `segment`: 'all' (whole episode), 'close' (start to the tightest "
    "thumb-index pinch), or 'open' (tightest pinch to the end). Returns the execution report and the new observation. "
    "Consumes one LLM call.")
