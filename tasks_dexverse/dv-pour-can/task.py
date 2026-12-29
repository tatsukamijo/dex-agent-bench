"""On the station table: a loose tomato soup can and a fixed bowl. The can is a red-and-white labelled tin, 68 mm across
and 102 mm tall, 300 g, standing upright on its base to the right of the midline. The bowl is white with a blue leaf
pattern inside, 174 mm across and 88 mm tall, open side up; it stands further from the arm bases than the can and
cannot be moved. Nothing else is on the table.
"""
# Port of DexVerse's Dexverse-FunctionalPourCan-v0 (github.com/ycyao216/DexVerse, BSD-3-Clause, revision 30cc673;
# tasks/config/functional/pour_can_cfg.py on top of FunctionalPourEnvCfg in tasks/config/functional/base_cfg.py and
# mdp.lift_and_tilt_with_contact_zones in tasks/mdp/terminations.py). Same object files, scale, mass and start
# orientation; the success test is the source's tilt + goal-distance test with its fingertip forbidden zone.
# CHANGED from the source (2026-12-24): the source also requires the can's origin 20 cm above its start height
# (z >= 0.9975, 25 cm above the table). That is dropped: the instruction does not ask for it and a pour just above the
# bowl failed it. In its place the can's top end must be above the bowl's rim. Scores from before this date used the
# source's test.
# The whole source scene is shifted by one fixed offset (scripts/tasks/dexverse_convert.py) and the can and bowl start where
# they started in one of the 20 human teleop demos of that task: DEXBENCH_DV_LAYOUT (0..19, default 0) picks which;
# demos/demo_NN.* is that demo.
#
# The source's goal object `success_marker` is a hidden prim (visible=False) at the bowl's xy, 0.2 m above the can's
# configured start height; it is not drawn in the source, so it is not an object here: its recorded position is read
# from layouts.json and used as a constant.
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from dvkit import ASSETS, on_step, usd  # noqa: E402

SCENE = "station"
TABLE_Z = 0.7475                              # station table top (source: 0.600, DEFAULT_TABLE_TOP_HEIGHT)

CAN_USD = ASSETS / "ycb/005_tomato_soup_can/tomato_soup_can.usd"
CAN_SCALE = 1.0                               # CAN_SCALE
CAN_MASS = 0.3                                # kg, CAN_MASS
CAN_HALF_HEIGHT_EST = 0.05                    # the source's configured start height of the can's origin above the table
# Friction: the source config declares object_static/dynamic_friction = 2.5, but the functional task family never
# applies it (build_object_cfg_from_usd drops the arguments; only the grasping family has the material event), so the
# demos were recorded with Isaac Lab's default material, 0.5 / 0.5. That effective value is used here.
CAN_FRICTION_DECLARED = (2.5, 2.5)
CAN_FRICTION = (0.5, 0.5)

BOWL_USD = ASSETS / "synthesis/Bowl_B0888F8FR2_SpiralCenter_1_TU/model_Bowl_B0888F8FR2_SpiralCenter_1_TU_69323.usd"
BOWL_SCALE = 1.5                              # BOWL_SCALE
BOWL_MASS = 1.0                               # kg; the bowl is kinematic, so this has no effect (as in the source)

# success (lift_and_tilt_with_contact_zones with this task's parameters)
POUR_LIFT_HEIGHT = 0.2                        # source only, not required here: can origin this far above its start height
BOWL_HEIGHT = 0.088                           # m, the scaled bowl; its rim is this far above the bowl's origin
POUR_ANGLE_RAD = float(np.radians(100.0))     # angle between the can's POUR_AXIS_LOCAL and world +z at least this
POUR_AXIS_LOCAL = (0.0, -1.0, 0.0)            # can frame; points straight up when the can stands as it starts
POUR_POINT_LOCAL = (0.0, -0.0475, 0.0)        # can frame: on the axis, 4.5 mm beyond the top end (pour_goal_object_local_offset)
POUR_GOAL_XY_THRESHOLD = 0.10                 # that point within this of the goal, horizontally
SUCCESS_HOLD_S = 0.15  # 3 steps at 20 Hz. The source environment ends on the first passing step; its demo recorder asked for 10 steps in a row at 60 Hz (0.167 s)

LAYOUTS = json.loads((pathlib.Path(__file__).resolve().parent / "layouts.json").read_text())
LAYOUT = LAYOUTS[int(os.environ.get("DEXBENCH_DV_LAYOUT", "0")) % len(LAYOUTS)]

GOAL_XY = np.asarray(LAYOUT["success_marker"]["pos"][:2], float)   # the bowl's centre (the bowl is placed under it)
LIFT_Z = TABLE_Z + CAN_HALF_HEIGHT_EST + POUR_LIFT_HEIGHT           # 0.9975: the source's lift height (not required here)
RIM_Z = float(LAYOUT["bowl"]["pos"][2]) + BOWL_HEIGHT               # the bowl's rim

OBJECTS = [
    usd("object", CAN_USD, pos=LAYOUT["object"]["pos"], quat_xyzw=LAYOUT["object"]["quat_xyzw"], scale=CAN_SCALE,
        mass=CAN_MASS, friction=CAN_FRICTION),
    usd("bowl", BOWL_USD, pos=LAYOUT["bowl"]["pos"], quat_xyzw=LAYOUT["bowl"]["quat_xyzw"], scale=BOWL_SCALE,
        mass=BOWL_MASS, kinematic=True),
]


# ---- the source's fingertip forbidden zone ---------------------------------------------------------------------------
# Source: tasks/mdp/terminations.py `_eval_zone_violation` (:472-510), called from this task's success term with
# asset_cfg = the robot's fingertip bodies. On a step, success is refused if the ORIGIN of any fingertip body lies inside
# a zone fixed in an object's root frame: a point test on body positions with strict <, no margin and no contact
# sensing, on that step only (no history). Zone coordinates are metres in the object's root frame (the frame whose pose
# success() gets), so the object's model scale does not apply to them.
# Fingertip bodies: the source hand's `<finger>_fingertip` links. Our articulation merges those fixed links into the
# `<finger>_DP` bodies, so each point is that body's pose plus the fixed offset to the fingertip link (TIP_FROM_DP,
# from the hand description). The source has one hand (5 points); here both hands are tested (10 points).
# success() gets object states only, so the points are read from the simulator by a dvkit on_step callback, which runs
# after every control step just before success()/score(). If reading them fails, one "DV_ZONE_GATE ERROR" line goes to
# the server log and no step counts as a success. Without a simulator (scripts/tasks/dv_task_check.py: recorded object states
# only) there are no points and the zone is not tested.
ZONE_OBJECT = "object"            # the zones are fixed in this object's root frame
ZONES = (
    # pour_can_cfg.py:127-135 forbidden_zones: a disc at the can's top end, centre (0, -0.048, 0), radius 30 mm, half height
    # 5 mm. CAN_FORBIDDEN_ZONE_ROT_OFFSET (:34-39, w, x, y, z = +90 degrees about x) turns the disc's axis from the
    # can frame's z onto its y, the can's own axis.
    ("cylinder", (0.0, -0.048, 0.0), 0.03, 0.005, (float(np.cos(np.pi / 4.0)), float(np.sin(np.pi / 4.0)), 0.0, 0.0)),
)
ROBOTS = ("left_robot", "right_robot")
TIP_BODIES = ("thumb_DP", "index_DP", "middle_DP", "ring_DP", "pinky_DP")
TIP_FROM_DP = (0.027611, 0.026009, 0.026009, 0.026009, 0.026009)   # m along each DP body's own +x to its `_fingertip` link origin
_TIPS = {"points": None, "error": None, "steps": 0}


def _matrix(quat_xyzw) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat_xyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _np(x) -> np.ndarray:
    return getattr(x, "torch", x).detach().cpu().numpy().astype(np.float64)


@on_step
def _read_fingertips(env) -> None:
    """In the simulator, once per control step before scoring: the ten fingertip points in the world frame."""
    _TIPS["steps"] += 1
    try:
        base = env.unwrapped
        origin = _np(base.scene.env_origins)[0]
        points = []
        for robot in ROBOTS:
            art = base.scene[robot]
            names = list(art.body_names)
            pose = _np(art.data.body_link_pose_w)[0]             # per body: position, quaternion x, y, z, w (as dvkit._state reads it)
            for body, d in zip(TIP_BODIES, TIP_FROM_DP):
                p = pose[names.index(body)]
                points.append(p[:3] - origin + d * _matrix(p[3:7])[:, 0])
        _TIPS["points"], _TIPS["error"] = np.array(points), None
        if _TIPS["steps"] in (1, 2, 4, 8):                       # to compare with the server's own `right_fingertips`
            print(f"DV_ZONE_GATE tips step {_TIPS['steps']}: left {np.round(points[:5], 4).tolist()} right {np.round(points[5:], 4).tolist()}", flush=True)
    except Exception as e:                                       # scoring must not stop a run; it fails closed instead
        if _TIPS["error"] is None:
            print(f"DV_ZONE_GATE ERROR: fingertip positions not read ({type(e).__name__}: {e}); no step counts as a success", flush=True)
        _TIPS["points"], _TIPS["error"] = None, f"{type(e).__name__}: {e}"


def zone_violated(objects, tips=None) -> bool:
    """True if a fingertip point is inside a forbidden zone. `tips`: (N, 3) world points; default: the points read
    from the simulator on this step."""
    if tips is None:
        if _TIPS["error"] is not None:
            return True
        tips = _TIPS["points"]
    if tips is None:
        return False                                             # no simulator: nothing to test
    o = objects[ZONE_OBJECT]
    local = (np.asarray(tips, float).reshape(-1, 3) - np.asarray(o.pos, float)) @ _matrix(o.quat_xyzw)   # rows: R^T (p - pos)
    for kind, center, *size in ZONES:
        d = local - np.asarray(center, float)
        if kind == "sphere":                                     # (radius,)
            inside = (d * d).sum(axis=1) < size[0] ** 2
        elif kind == "cylinder":                                 # (radius, half height, rotation offset w, x, y, z): axis = the offset's z
            w, x, y, z = size[2]
            d = d @ _matrix((x, y, z, w))
            inside = ((d[:, :2] ** 2).sum(axis=1) < size[0] ** 2) & (np.abs(d[:, 2]) < size[1])
        else:
            raise ValueError(f"zone kind {kind!r}")
        if inside.any():
            return True
    return False


def _rotation(quat_xyzw) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat_xyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def tilt_angle(objects) -> float:
    """Radians between the can's pour axis and world +z: 0 standing as it starts, pi upside down."""
    axis_w = _rotation(objects["object"].quat_xyzw) @ np.asarray(POUR_AXIS_LOCAL, float)
    return float(np.arccos(np.clip(axis_w[2], -1.0, 1.0)))


def pour_point(objects) -> np.ndarray:
    """World position of the can's pour point: on its axis, just beyond its top end."""
    can = objects["object"]
    return np.asarray(can.pos, float) + _rotation(can.quat_xyzw) @ np.asarray(POUR_POINT_LOCAL, float)


def poured(objects) -> bool:
    """Tilted, with the top end over the bowl and above its rim. The source's 20 cm lift is not required."""
    tilted = tilt_angle(objects) >= POUR_ANGLE_RAD
    top = pour_point(objects)
    d = top[:2] - GOAL_XY
    over_goal = float(d @ d) <= POUR_GOAL_XY_THRESHOLD ** 2
    above_rim = float(top[2]) >= RIM_Z
    return bool(tilted and over_goal and above_rim)


def success(objects) -> bool:
    """Poured and, on the same step, no fingertip in the source's forbidden zone."""
    return bool(poured(objects) and not zone_violated(objects))


def score(objects) -> float:
    return 1.0 if success(objects) else 0.0


def distance(objects) -> float:
    """Metres: horizontal distance from the can's top end to the bowl's centre, combined with how far that end is
    still below the bowl's rim. Not in the source (it has no distance); the tilt is not part of it."""
    top = pour_point(objects)
    dxy = float(np.linalg.norm(top[:2] - GOAL_XY))
    short = max(0.0, RIM_Z - float(top[2]))
    return float(np.hypot(dxy, short))
