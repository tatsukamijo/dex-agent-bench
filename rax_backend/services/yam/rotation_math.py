"""Rotation and pose arithmetic for yam_step rows: the ``yam_rotation_math`` tool.

The computation is the harness's own (services/dexjoco/rotation_math.py: scipy ``Rotation``,
rotation vector <-> quaternion wxyz, pose composition); only the tool name, the name of the
commanded frame (the arm's tool point instead of a flange) and the state layout differ.
Pure computation: no episode, simulator or scene state.
"""

from __future__ import annotations

from services.dexjoco import rotation_math as RM
from services.simulator.io import reject_unless
from services.yam.tasks import ARM_STATE, N_HAND, STATE_DIM

TOOL = "yam_rotation_math"
OPERATIONS = ("convert_rotation", "compose_pose", "relative_pose", "tool_target", "row_from_state")
ARGUMENTS = {**{k: v for k, v in RM.ARGUMENTS.items() if k not in ("flange_target", "row_from_state")},
             "tool_target": RM.ARGUMENTS["flange_target"], "row_from_state": ({"state"}, set())}


def validate(arguments):
    """Complete validation before computation; raises RejectedBeforeAction."""
    reject_unless(isinstance(arguments, dict), "arguments must be an object")
    operation = arguments.get("operation")
    reject_unless(operation in OPERATIONS, f"operation must be one of {', '.join(OPERATIONS)}")
    required, optional = ARGUMENTS[operation]
    present = set(arguments) - {"operation"}
    reject_unless(required <= present, f"{operation} needs {', '.join(sorted(required))}")
    reject_unless(present <= required | optional,
                  f"{operation} does not take {', '.join(sorted(present - required - optional))}")
    for key in present & {"rotation"}:
        RM._rotation(arguments[key], key)
    for key in present & {"pose_a", "pose_b"}:
        RM._pose(arguments[key], key)
    for key in present & {"near_rotation_vector", "point_target_m", "point_offset_m"}:
        RM._vector(arguments[key], 3, key)
    if "state" in present:
        state = arguments["state"]
        reject_unless(isinstance(state, list) and len(state) == STATE_DIM and all(RM._finite(v) for v in state),
                      f"state must be the state vector: {STATE_DIM} finite numbers")


def hold_row(state):
    """The row that targets a measured state: per arm, the tool point's position, its quaternion
    as a rotation vector, and the hand joints."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    s = np.asarray(state, dtype=np.float64)
    row = []
    for k in range(2):
        arm = s[k * ARM_STATE:(k + 1) * ARM_STATE]
        row += [*arm[:3], *Rotation.from_quat(arm[3:7], scalar_first=True).as_rotvec(), *arm[7:7 + N_HAND]]
    return [float(v) for v in row]


def rotation_math(arguments):
    """The reply of one yam_rotation_math call."""
    import numpy as np

    validate(arguments)
    operation = arguments["operation"]
    if operation == "tool_target":
        rotation = RM._from(arguments["rotation"])
        offset = np.asarray(arguments["point_offset_m"], dtype=np.float64)
        position = np.asarray(arguments["point_target_m"], dtype=np.float64) - rotation.apply(offset)
        return {"operation": operation,
                "tool_pose": RM._pose_reply(position, rotation, arguments.get("near_rotation_vector")),
                "note": "row_prefix is the tool-point part of one arm's row: position (m) then rotation vector (rad)"}
    if operation == "row_from_state":
        row = hold_row(arguments["state"])
        return {"operation": operation, "row": row, "row_dim": len(row),
                "note": "the row yam_hold builds from this state: it targets the measured poses and joints"}
    return RM.rotation_math(arguments)
