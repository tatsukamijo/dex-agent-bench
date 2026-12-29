"""On the station table: one loose bleach bottle standing upright, and a green ball drawn in the air above the table.

The bottle is a white plastic jug with a blue screw cap and a blue label, 41 cm tall and about 18 cm wide and deep,
1.0 kg. It stands on its base 47 to 64 cm in front of the arm bases and 1 to 39 cm right of the midline, turned by some
angle about the vertical. Its cap is at the top, about 3 cm off the bottle's centre line.

The green ball (4 cm across) hangs 31 cm above the table top, 35 to 74 cm in front of the arm bases and 0 to 40 cm left
of the midline. It is only drawn: it does not move and nothing can touch it. Nothing else is on the table.
"""
# Port of DexVerse's Dexverse-GraspBleach-v0 (github.com/ycyao216/DexVerse, BSD-3-Clause, revision 30cc673;
# tasks/config/functional/grasp_bleach_cfg.py on functional/base_cfg.py's FunctionalPourEnvCfg). Despite its name the
# source task is "pour-style": its success term is mdp.lift_and_tilt_with_contact_zones (tasks/mdp/terminations.py),
# ported below with its fingertip forbidden zone (see README.md).
# The bottle is the source's own USD file at the source's scale and mass. The whole source scene is shifted by one fixed
# offset (scripts/tasks/dexverse_convert.py), and the bottle and the goal start where they were in one of the 20 human teleop
# demos of that task: DEXBENCH_DV_LAYOUT (0..19, default 0) picks which; demos/demo_NN.* is that demo.
# The green ball is ours: the source's success_marker is spawned invisible (base_cfg.py SUCCESS_MARKER_CFG, visible=False).
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from dvkit import ASSETS, marker, on_step, usd  # noqa: E402

SCENE = "station"
TABLE_TOP = 0.7475                      # station table top (m); the source's is 0.600
BOTTLE_USD = ASSETS / "synthesis/Bleach_1/model_Bleach_1_69323.usd"     # grasp_bleach_cfg.py:23
BOTTLE_SCALE = 1.7                      # grasp_bleach_cfg.py:38 object_scale
BOTTLE_MASS = 1.0                       # kg, grasp_bleach_cfg.py:37 object_mass
SPAWN_Z = TABLE_TOP + 0.01              # the source's default root height: table top + object_half_height (grasp_bleach_cfg.py:39)
LIFT_MIN = 0.3                          # m: bottle origin (centre of its base) at least this far above SPAWN_Z (pour_lift_height, :51)
TILT_MIN = np.radians(100.0)            # angle between the bottle's base-to-cap axis and straight up (POUR_ANGLE_RAD, base_cfg.py:79)
TILT_AXIS = (0.0, -1.0, 0.0)            # that axis in the bottle's own frame (pour_axis_local, :53)
CAP_POINT = (0.0, -0.4, -0.03)          # the cap ("spout") point in the bottle's own frame, metres (pour_goal_object_local_offset, :72)
GOAL_XY_TOL = 0.02                      # m: cap point within this of the goal, horizontally (pour_goal_xy_threshold, :55)
MARKER_RADIUS = 0.02                    # drawn ball; ours (chosen equal to GOAL_XY_TOL)
SUCCESS_HOLD_S = 0.15  # 3 steps at 20 Hz. The source environment ends on the first passing step; its demo recorder asked for 10 steps in a row at 60 Hz (0.167 s)

LAYOUTS = json.loads((pathlib.Path(__file__).resolve().parent / "layouts.json").read_text())
LAYOUT = LAYOUTS[int(os.environ.get("DEXBENCH_DV_LAYOUT", "0")) % len(LAYOUTS)]
GOAL = np.array(LAYOUT["success_marker"]["pos"], float)     # fixed for the episode (the source marker is kinematic and never moves)

OBJECTS = [
    # Loose rigid body with the file's own collider (convex decomposition of its one mesh). Friction 0.5 / 0.5: the
    # source declares 2.5 (grasp_bleach_cfg.py:40-41) but its functional base never applies it (see README.md).
    usd("object", BOTTLE_USD, pos=LAYOUT["object"]["pos"], quat_xyzw=LAYOUT["object"]["quat_xyzw"], scale=BOTTLE_SCALE, mass=BOTTLE_MASS,
        friction=(0.5, 0.5)),   # the source simulator's default material: the declared 2.5 is never applied there (see README)
    # Drawn only. The goal is read from GOAL, not from this object's simulated state (the source reads the marker's pose).
    marker("success_marker", GOAL, radius=MARKER_RADIUS, color=(0.1, 0.9, 0.1)),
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
    # grasp_bleach_cfg.py:81-83 forbidden_zones: a sphere of radius 35 mm around the cap point (the same point as CAP_POINT;
    # metres in the bottle's root frame, like CAP_POINT: the model scale 1.7 does not apply).
    ("sphere", (0.0, -0.4, -0.03), 0.035),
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


def _rotate(quat_xyzw, v) -> np.ndarray:
    x, y, z, w = (float(c) for c in quat_xyzw)
    u, v = np.array([x, y, z]), np.asarray(v, float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def lift(objects) -> float:
    """Metres the bottle's origin is above the height it was spawned at."""
    return float(objects["object"].pos[2]) - SPAWN_Z


def tilt(objects) -> float:
    """Radians between the bottle's base-to-cap axis and straight up: 0 upright, pi/2 lying flat, pi upside down."""
    return float(np.arccos(np.clip(_rotate(objects["object"].quat_xyzw, TILT_AXIS)[2], -1.0, 1.0)))


def cap_point(objects) -> np.ndarray:
    b = objects["object"]
    return np.asarray(b.pos, float) + _rotate(b.quat_xyzw, CAP_POINT)


def distance(objects) -> float:
    """Metres, measured horizontally, from the bottle's cap point to the goal ball."""
    return float(np.linalg.norm(cap_point(objects)[:2] - GOAL[:2]))


def poured(objects) -> bool:
    """The source's lift_and_tilt_with_contact_zones without its fingertip zone: lifted, tipped, cap over the goal."""
    return bool(lift(objects) >= LIFT_MIN and tilt(objects) >= TILT_MIN and distance(objects) <= GOAL_XY_TOL)


def success(objects) -> bool:
    """The source's `lift_and_tilt_with_contact_zones`: poured and, on the same step, no fingertip in the zone."""
    return bool(poured(objects) and not zone_violated(objects))


def score(objects) -> float:
    return 1.0 if success(objects) else 0.0
