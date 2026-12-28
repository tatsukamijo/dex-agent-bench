"""YAM + Sharpa MCP tool schemas, host-side request validation and depth-pixel geometry.

The tool set mirrors the harness's DexJoCo tools one for one (status, observe, step, hold,
pixel-to-position, rotation math), without the robot-only preview. Pure Python + numpy: safe to
import in the host harness interpreter.
"""

from __future__ import annotations

import math

import numpy as np

from services.yam import rotation_math as RM
from services.yam.tasks import ACTION_DIM, ARM_ACTION, ARM_STATE, CAMERAS, CONTROL_HZ, N_HAND, SIDES, STATE_DIM
from services.simulator.io import RejectedBeforeAction, reject_unless

STATUS, OBSERVE = "yam_status", "yam_observe"
STEP, HOLD = "yam_step", "yam_hold"
PIXEL_TO_POSITION = "yam_pixel_to_position"
ROTATION_MATH = RM.TOOL
ROBOT_TOOLS = frozenset({STATUS, OBSERVE, STEP, HOLD, PIXEL_TO_POSITION, ROTATION_MATH})
MUTATING = frozenset({STEP, HOLD})
MAX_ACTION_ROWS = 150
# Every FRAME_STRIDE-th executed step is saved as a frame (plus the final step).
FRAME_STRIDE = 10
# Geometry-only fields removed by the RGB-only profile.
GEOMETRY_KEYS = frozenset({"camera_poses", "camera_intrinsics", *(f"{camera}_depth_m" for camera in CAMERAS)})

HAND_JOINTS = ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
               "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
               "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
               "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
               "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP")
CONTROL_TEXT = f"{CONTROL_HZ} Hz, 50 ms of physics per step"
ROBOT = "two I2RT YAM 6-joint arms, each with a 22-joint five-fingered hand (Sharpa Wave)"


def action_layout(hand_joints=HAND_JOINTS):
    fields = []
    for k, side in enumerate(SIDES):
        o = k * ARM_ACTION
        fields += [{"slice": [o, o + 3], "name": f"{side}_tool_position_m", "frame": "world"},
                   {"slice": [o + 3, o + 6], "name": f"{side}_tool_rotation_vector_rad", "frame": "world", "note": "axis-angle"},
                   {"slice": [o + 6, o + ARM_ACTION], "name": f"{side}_hand_joint_targets_rad", "joints": list(hand_joints)}]
    return {"dim": ACTION_DIM, "fields": fields,
            "semantics": "absolute targets; each arm's joint targets come from inverse kinematics of the tool-point "
                         "pose (a pose it cannot reach within 1 cm and 0.15 rad keeps that arm's previous joint "
                         "targets), the hands track joint targets with position control"}


def state_layout(hand_joints=HAND_JOINTS):
    fields = []
    for k, side in enumerate(SIDES):
        o = k * ARM_STATE
        fields += [{"slice": [o, o + 3], "name": f"{side}_tool_position_m", "frame": "world"},
                   {"slice": [o + 3, o + 7], "name": f"{side}_tool_quaternion_wxyz", "frame": "world"},
                   {"slice": [o + 7, o + ARM_STATE], "name": f"{side}_hand_joint_positions_rad", "joints": list(hand_joints)}]
    return {"dim": STATE_DIM, "fields": fields}


_NUMBER = {"type": "number"}


def _vector(n):
    return {"type": "array", "items": _NUMBER, "minItems": n, "maxItems": n}


_ROTATION = {
    "type": "object", "minProperties": 1, "maxProperties": 1, "additionalProperties": False,
    "description": "Exactly one representation (world frame unless a pose says otherwise).",
    "properties": {
        "quaternion_wxyz": _vector(4),
        "rotation_vector": {**_vector(3), "description": "axis times angle (rad), as in action rows"},
        "matrix": {"type": "array", "items": _vector(3), "minItems": 3, "maxItems": 3, "description": "rows of R"},
        "axis_angle": {"type": "object", "required": ["axis", "angle_rad"], "additionalProperties": False,
                       "properties": {"axis": _vector(3), "angle_rad": _NUMBER}}}}
_POSE = {"type": "object", "minProperties": 1, "additionalProperties": False,
         "description": "position_m (m) and rotation; a missing position is zero, a missing rotation the identity.",
         "properties": {"position_m": _vector(3), "rotation": _ROTATION}}


def tool_definitions():
    return [
        {"name": STATUS, "description": (
            "Episode status, step budget, action and state layouts, hand joint names and limits, cameras and "
            "instruction. No physics."),
         "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
        {"name": OBSERVE, "description": (
            "Current observation: the three cameras' RGB (640x360) and depth attachments, calibration, the state "
            "vector (tool-point poses and hand joints of both arms) and the instruction. No physics; the "
            "observation is cached after the last motion."),
         "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
        {"name": STEP, "description": (
            f"Execute 1..{MAX_ACTION_ROWS} action rows, one control step each ({CONTROL_TEXT}). A row has "
            f"{ACTION_DIM} numbers: for the left arm and then the right arm, [tool-point xyz (m, world), tool-point "
            f"rotation vector (rad, world), {N_HAND} hand joint targets (rad)]. Targets are absolute; status gives "
            "the exact layout. Stops early when the episode ends. Returns the final frame and saves every "
            f"{FRAME_STRIDE}th frame."),
         "inputSchema": {"type": "object", "required": ["actions"], "additionalProperties": False, "properties": {
             "actions": {"type": "array", "minItems": 1, "maxItems": MAX_ACTION_ROWS,
                         "items": {"type": "array", "items": _NUMBER, "minItems": ACTION_DIM, "maxItems": ACTION_DIM}}}}},
        {"name": HOLD, "description": (
            f"Hold the current pose for 1..{MAX_ACTION_ROWS} control steps: the first held step targets the current "
            "measured tool-point poses and hand joints, consecutive holds keep that target. Each held step reports "
            "the row it sent as its executed_action and counts against the episode limit."),
         "inputSchema": {"type": "object", "required": ["steps"], "additionalProperties": False, "properties": {
             "steps": {"type": "integer", "minimum": 1, "maximum": MAX_ACTION_ROWS}}}},
        {"name": PIXEL_TO_POSITION, "description": (
            "Back-project 1..32 pixels of the current observation's depth images into world-frame points "
            "(metres), using each camera's calibration. Pass the observation's step_id."),
         "inputSchema": {"type": "object", "required": ["observation_step_id", "selections"],
                         "additionalProperties": False, "properties": {
                             "observation_step_id": {"type": "integer"},
                             "selections": {"type": "array", "minItems": 1, "maxItems": 32, "items": {
                                 "type": "object", "required": ["camera", "u", "v"], "additionalProperties": False,
                                 "properties": {"camera": {"type": "string", "enum": list(CAMERAS)},
                                                "u": {"type": "number"}, "v": {"type": "number"}}}},
                             "depth_window_radius": {"type": "integer", "minimum": 0, "maximum": 5}}}},
        {"name": ROTATION_MATH, "description": (
            "Rotation and pose arithmetic for yam_step rows (scipy Rotation: rotation vector <-> quaternion wxyz). "
            "Operations: convert_rotation (to quaternion_wxyz, rotation_vector and matrix); compose_pose (pose_a, "
            "then pose_b expressed in pose_a's frame); relative_pose (pose_b expressed in pose_a's frame); "
            "tool_target (the tool-point pose that puts a point fixed to the hand, given by its offset in the tool "
            "frame, at point_target_m with the tool orientation `rotation`); row_from_state (the hold row built "
            "from a state vector). Poses reply with row_prefix: position then rotation vector, the tool-point part "
            "of one arm's row. near_rotation_vector selects the equivalent rotation vector closest to it, so "
            "consecutive rows do not jump across the angle-pi boundary. Pure geometry: needs no episode and reads "
            "no scene state."),
         "inputSchema": {"type": "object", "required": ["operation"], "additionalProperties": False, "properties": {
             "operation": {"type": "string", "enum": list(RM.OPERATIONS)},
             "rotation": _ROTATION, "pose_a": _POSE, "pose_b": _POSE,
             "point_target_m": {**_vector(3), "description": "tool_target: world position the hand point must reach"},
             "point_offset_m": {**_vector(3), "description": "tool_target: the hand point in the tool frame (m)"},
             "near_rotation_vector": {**_vector(3), "description": "e.g. the previous row's rotation vector"},
             "state": {"type": "array", "items": _NUMBER, "minItems": STATE_DIM, "maxItems": STATE_DIM,
                       "description": f"row_from_state: the state vector ({STATE_DIM} values)"}}}},
    ]


def _only(arguments, allowed):
    unknown = set(arguments) - set(allowed)
    reject_unless(not unknown, f"Unknown arguments: {sorted(unknown)}")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_actions(actions):
    reject_unless(isinstance(actions, list) and 1 <= len(actions) <= MAX_ACTION_ROWS,
                  f"actions must be a list of 1..{MAX_ACTION_ROWS} rows")
    for row in actions:
        reject_unless(isinstance(row, list) and len(row) == ACTION_DIM, f"each action row must have {ACTION_DIM} numbers")
        reject_unless(all(_finite(v) for v in row), "action rows must contain finite numbers")


def validate_request(name, arguments, *, action_dim=None):
    """Complete schema/shape validation before dispatch; raises RejectedBeforeAction."""
    reject_unless(isinstance(arguments, dict), "arguments must be an object")
    if name in (STATUS, OBSERVE):
        _only(arguments, ())
    elif name == STEP:
        _only(arguments, ("actions",))
        validate_actions(arguments.get("actions"))
    elif name == HOLD:
        _only(arguments, ("steps",))
        steps = arguments.get("steps")
        reject_unless(type(steps) is int and 1 <= steps <= MAX_ACTION_ROWS, f"steps must be an integer 1..{MAX_ACTION_ROWS}")
    elif name == ROTATION_MATH:
        RM.validate(arguments)
    elif name == PIXEL_TO_POSITION:
        _only(arguments, ("observation_step_id", "selections", "depth_window_radius"))
        reject_unless(type(arguments.get("observation_step_id")) is int, "observation_step_id must be an integer")
        selections = arguments.get("selections")
        reject_unless(isinstance(selections, list) and 1 <= len(selections) <= 32, "selections must have 1..32 items")
        for item in selections:
            reject_unless(isinstance(item, dict) and set(item) == {"camera", "u", "v"}, "selection needs camera, u, v")
            reject_unless(item["camera"] in CAMERAS, f"unknown camera {item['camera']!r}")
            reject_unless(_finite(item["u"]) and _finite(item["v"]), "pixel coordinates must be finite numbers")
        radius = arguments.get("depth_window_radius", 1)
        reject_unless(type(radius) is int and 0 <= radius <= 5, "depth_window_radius must be 0..5")
    else:
        raise RejectedBeforeAction(f"Unknown YAM tool: {name}")


def quaternion_matrix(q_wxyz):
    w, x, y, z = (float(v) for v in q_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (y * y + x * x)],
    ])


def pixel_to_world(depth_m, intrinsics, pose, u, v, radius=1):
    """Back-project one pixel of a depth image into the world frame.

    The cameras look along their +Z axis with +X to the image right and +Y down the image
    (computer-vision convention); image row 0 is at the top. Depth is the distance along the
    optical axis. Uses the median valid depth in a (2r+1)^2 window.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    height, width = depth.shape[:2]
    reject_unless(0 <= u < width and 0 <= v < height, f"pixel ({u}, {v}) outside {width}x{height}")
    iu, iv = int(round(u)), int(round(v))
    window = depth[max(0, iv - radius):iv + radius + 1, max(0, iu - radius):iu + radius + 1]
    valid = window[np.isfinite(window) & (window > 0)]
    if valid.size == 0:
        return {"valid": False, "reason": "no valid depth near the pixel"}
    z = float(np.median(valid))
    K = np.asarray(intrinsics["matrix"], dtype=np.float64)
    point_camera = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    point = quaternion_matrix(pose["quaternion_wxyz"]) @ point_camera + np.asarray(pose["position_m"], dtype=np.float64)
    return {"valid": True, "position_m": point.tolist(), "depth_m": z, "frame": "world",
            "depth_spread_m": float(valid.max() - valid.min())}
