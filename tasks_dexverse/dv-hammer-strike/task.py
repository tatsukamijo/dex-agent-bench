"""On the station table: a claw hammer on a round stand, right of the midline, and a wooden block with a nail in it.
The hammer (steel head, light wooden handle, loose, 0.6 kg, about 40 cm long and 4 cm thick) rests on its side on the
stand, slightly tilted, with part of it sticking out past the stand's edge above the table. The stand is a dark brown
disc, 20 cm across and 5 cm tall, fixed to the table, 48 to 75 cm in front of the arm bases and 30 to 44 cm right of the
midline. The block is a light brown 10 cm cube, fixed to the table, 45 to 68 cm in front of the arm bases and 5 to
15 cm left of the midline. A grey steel
nail stands upright in the centre of the block's top face: shaft 16 mm thick, flat round head 40 mm across, head top
88 mm above the block. The nail can only slide straight down into the block, by up to 70 mm; it stays where it is left.
"""
# Port of DexVerse's Dexverse-FunctionalHammerStrike-v0 (github.com/ycyao216/DexVerse, BSD-3-Clause, revision 30cc673;
# tasks/config/functional/hammer_strike_cfg.py, success in tasks/mdp/terminations.py `hammer_strike_success`). Same
# object files, scale, mass and joint gains; the success test is the source's: the joint test and the fingertip
# forbidden zone at the nail head (see README for what is left out).
# The whole source scene is shifted by one fixed offset (scripts/tasks/dexverse_convert.py) and every object starts where it
# started in one of the 20 human teleop demos of that task: DEXBENCH_DV_LAYOUT (0..19, default 0) picks which.
#
# Values and where they come from (hammer_strike_cfg.py unless said otherwise):
#   hammer      ycb/048_hammer_usd/048_hammer.usd (:66), scale 1.2 (:200), mass 0.6 kg (:73, :199), start rotation identity
#               plus a yaw (:72, :217; the yaw is in the layout). Collider: the file's own convexDecomposition mesh collider.
#               Friction: the cfg declares 2.0/2.0 (:205-206) but functional/base_cfg.py build_object_cfg_from_usd (:113-153)
#               never uses those arguments and no event sets a material, so the source hammer has the simulator's default
#               material, 0.5/0.5 (isaaclab SimulationCfg.physics_material). 0.5/0.5 is what is set here.
#   hammer_stand  primitive cylinder radius 0.1, height 0.05 (:99-100), kinematic (:314-318), colour (:102).
#   hammer_target dexverse_authored/nail_board/nail_board.usd (:75), scale 1 (:76; the file itself was authored at 2x), root
#               fixed to the world (the file's root_joint; fix_root_link=True :121), joint `nail_prismatic` (:83) with
#               stiffness 0, damping 0.1 (:231-232), no joint friction, start 0 (:130), limits 0..0.07 m as authored;
#               positive = driven into the block. As in the source, gravity is switched off for the block and nail
#               (:119, gravity=False) and the nail drive is capped at effort 1.0 / velocity 10.0 (:233-234).
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from dvkit import ASSETS, Joint, on_step, usd  # noqa: E402
from yam_arena.task_file import Cylinder  # noqa: E402

SCENE = "station"
HAMMER_USD = ASSETS / "ycb/048_hammer_usd/048_hammer.usd"
HAMMER_SCALE = 1.2
HAMMER_MASS = 0.6              # kg
HAMMER_FRICTION = (0.5, 0.5)   # static, dynamic: the source's effective value (its declared 2.0 is never applied)
STAND_RADIUS = 0.1             # m
STAND_HEIGHT = 0.05            # m
STAND_COLOR = (0.35, 0.22, 0.12)
NAIL_BOARD_USD = ASSETS / "dexverse_authored/nail_board/nail_board.usd"
NAIL_BOARD_SCALE = 1.0
NAIL_JOINT = "nail_prismatic"
NAIL_STIFFNESS = 0.0
NAIL_DAMPING = 0.1             # N s/m
NAIL_TRAVEL = 0.07             # m: the joint's authored upper limit (lower limit 0)
PRESS_DISTANCE = 0.06          # m the nail must have moved from its start position (source: press_distance_m)
SUCCESS_HOLD_S = 0.15  # 3 steps at 20 Hz. The source environment ends on the first passing step; its demo recorder asked for 10 steps in a row at 60 Hz (0.167 s)

LAYOUTS = json.loads((pathlib.Path(__file__).resolve().parent / "layouts.json").read_text())
LAYOUT = LAYOUTS[int(os.environ.get("DEXBENCH_DV_LAYOUT", "0")) % len(LAYOUTS)]
NAIL_START = float(LAYOUT["hammer_target"]["joints"][0])
JOINT_ORDER = {"hammer_target": [NAIL_JOINT]}

OBJECTS = [
    usd("object", HAMMER_USD, pos=LAYOUT["object"]["pos"], quat_xyzw=LAYOUT["object"]["quat_xyzw"], scale=HAMMER_SCALE,
        mass=HAMMER_MASS, friction=HAMMER_FRICTION),
    Cylinder("hammer_stand", pos=tuple(LAYOUT["hammer_stand"]["pos"]), radius=STAND_RADIUS, height=STAND_HEIGHT, color=STAND_COLOR),
    usd("hammer_target", NAIL_BOARD_USD, pos=LAYOUT["hammer_target"]["pos"], quat_xyzw=LAYOUT["hammer_target"]["quat_xyzw"],
        scale=NAIL_BOARD_SCALE,
        gravity=False,                    # hammer_strike_cfg.py:119 disable_gravity (so that the nail does not sink before it is struck)
        joints=[Joint(NAIL_JOINT, stiffness=NAIL_STIFFNESS, damping=NAIL_DAMPING, start=NAIL_START,
                      effort_limit=1.0, velocity_limit=10.0)])   # :233-234,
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
ZONE_OBJECT = "hammer_target"            # the zones are fixed in this object's root frame
ZONES = (
    # hammer_strike_cfg.py:246-252 target_forbidden_zones: a sphere of radius 25 mm (NAIL_HEAD_FORBIDDEN_RADIUS) where the nail
    # head is at joint position 0, 134 mm above the block's centre (NAIL_HEAD_UNIT_Z x scale 1). It is fixed to the block:
    # it does not move down with the nail.
    ("sphere", (0.0, 0.0, 0.134), 0.025),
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


def press(objects) -> float:
    """Metres the nail has moved from its start position (the source's `joint_relative_move`, mode "displacement")."""
    return abs(float(objects["hammer_target"].joints[NAIL_JOINT]) - NAIL_START)


def success(objects) -> bool:
    """The source's `hammer_strike_success`: the nail driven far enough and, on the same step, no fingertip in the zone."""
    return bool(press(objects) >= PRESS_DISTANCE and not zone_violated(objects))


def score(objects) -> float:
    return 1.0 if success(objects) else 0.0


def distance(objects) -> float:
    """Metres the nail still has to move to count as driven."""
    return float(max(0.0, PRESS_DISTANCE - press(objects)))
