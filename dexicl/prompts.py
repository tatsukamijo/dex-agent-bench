"""System prompt, embodiment notes and tool descriptions. Mirrors the inspect-robots 'agent' policy protocol
(see docs/PROTOCOL.md) with the embodiment section rewritten for the bimanual Sharpa Wave rig."""
import os
import re
from . import actions as A

TASK = A.TASK

MAX_LLM_CALLS = 35


def system_prompt(max_calls=MAX_LLM_CALLS, n_demos=0, prior=False, episodes=1):
    ep_line = ("" if episodes <= 1 else
               f" This trial consists of {episodes} episodes in this one conversation: when you call done or give_up (or exhaust the "
               f"budget), the episode is scored, the scene resets with a new object layout, and the next episode's initial observation "
               "is returned to you. Each episode has its own budget. This is a new embodiment and new sensors for you, so treat the "
               "early episodes as practice and use what you learn to do better in the later ones.")
    demo_line = ("" if n_demos == 0 else
                 f" The first user message also contains {n_demos} expert demonstration(s) of this task on this exact rig, "
                 "recorded as the same observation/move_to format you will produce; use them to infer the grasp strategy, "
                 "the approach geometry and the finger joint values.")
    demo_line += PRIOR_NOTE if prior else ""
    return (
        "You are controlling a simulated robot embodiment named 'sharpa_bimanual' through tool calls. "
        "Each observation message gives you the current proprioceptive state and camera images. "
        "Work toward the user's goal in small, deliberate motions; re-check the observation after every motion. "
        "Every move tool call must include a `note`: in one or two sentences, say what you observe in the current observation "
        "and why you chose this motion. The user is watching these notes to see what you see and what you decide, so write them for a human reader. "
        "Safety approvers clamp out-of-bounds and too-fast actions below you. "
        "Respond with exactly one tool call per turn. When the goal is achieved call done; if it cannot be achieved call give_up. "
        "Note what you are learning about this rig and task as you go: done and give_up will ask what you wish you had known from the start. "
        f"You have a budget of {max_calls} LLM calls" + (" per episode." if episodes > 1 else " for the whole trial.") + f"{ep_line}{demo_line}\n\n"
        "Embodiment notes:\n" + (EMBODIMENT_NOTES_MICROWAVE if TASK == "microwave" else EMBODIMENT_NOTES_PICK if TASK == "pick" else EMBODIMENT_NOTES)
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
object in front of the palm (where the fingers close) appears above them, and image right is the thumb side of that hand.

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
object in front of the palm (where the fingers close) appears above them, and image right is the thumb side of that hand.

State layout: ``state[arm_joint_pos]`` lists the 7 arm joint angles per arm; ``state[eef_state]`` gives the
grasp-point pose of each hand in the task frame (the same 12 quantities you command); ``state[<side>_hand_joint_pos]``
lists the 22 measured finger joint angles of that hand in exactly the joint order given above.
Fingertip force: ``state[<side>_fingertip_force_N]`` is the contact normal force (N) measured on each
fingertip's tactile pad; non-zero values mean that fingertip is touching something. ``state[arm_joint_eff]``
is the per-joint actuator torque (N·m) of each arm; it includes gravity load."""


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
    req = (f"`targets` MUST contain ALL {len(names)} dimension names with a numeric value each (the full bimanual action: {what}); "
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

PRIOR_NOTE = (PRIOR_NOTE_GUIDED_TIPS if A.FINGER_SPACE == "tips" else PRIOR_NOTE_GUIDED_JOINTS) if PRIOR_PROMPT == "guided" else PRIOR_NOTE_SOFT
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
