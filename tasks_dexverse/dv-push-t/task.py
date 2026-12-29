"""On the station table: a loose red T-shaped block and a blue outline of the same T drawn flat on the table top.
The block is two bars joined in one piece, a 20 x 5 cm bar and a 5 x 15 cm bar meeting the middle of its long side,
4 cm thick, 0.8 kg, lying flat. The blue outline is 2 mm thick, has the block's footprint, is fixed in place and is not
solid: things pass through it. Block and outline each lie 20 to 69 cm in front of the arm bases, between 44 cm right
and 3 cm left of the midline, each at any angle about the vertical.
Nothing else is on the table.
"""
# Port of DexVerse's Dexverse-PushT-v0 (github.com/ycyao216/DexVerse, BSD-3-Clause, revision 30cc673;
# tasks/config/non_prehensile/pusht_cfg.py, success test tasks/mdp/terminations.py push_t_success and
# tasks/mdp/utils.py push_t_overlap_ratio). Objects are the source's own USD files at scale 1 with the source's mass and
# kinematic / collision flags. The source sets no physics material on the tee (or its table), so the tee gets Isaac Lab's
# default (static 0.5, dynamic 0.5). The whole source scene is shifted by one fixed offset (scripts/tasks/dexverse_convert.py);
# tee and goal start where they were in one of the 20 human teleop demos of the task: DEXBENCH_DV_LAYOUT (0..19, default 0)
# picks which; demos/demo_NN.* is that demo. See README.md for what differs from the source.
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dvkit import ASSETS, usd  # noqa: E402

SCENE = "station"
TEE_USD = ASSETS / "dexverse_authored/push_t/tee.usda"
GOAL_USD = ASSETS / "dexverse_authored/push_t/tee_goal_2d.usda"
TEE_MASS = 0.8                       # kg (pusht_cfg.py TEE_CFG mass_props; also authored in tee.usda)
GOAL_MASS = 0.01                     # kg (GOAL_TEE_CFG; kinematic, so it has no effect)
TEE_FRICTION = (0.5, 0.5)            # static, dynamic: Isaac Lab's default material; the source sets none

OVERLAP_SUCCESS_THRESHOLD = 0.90     # pusht_cfg.py: share of the tee's sample points inside the goal T
OVERLAP_POINT_STEP = 0.005           # m, spacing of the sample points (pusht_cfg.py overlap_point_step)
HORIZONTAL_SIZE = (0.20, 0.05)       # m, the long bar (x, y) in the tee's own frame (push_t_overlap_ratio defaults)
VERTICAL_SIZE = (0.05, 0.15)         # m, the stem
COM_Y = 0.0375                       # m: the long bar's centre is at y = -COM_Y of the tee's origin
SUCCESS_HOLD_S = 0.15  # 3 steps at 20 Hz. The source environment ends on the first passing step; its demo recorder asked for 10 steps in a row at 60 Hz (0.167 s)

LAYOUTS = json.loads((Path(__file__).resolve().parent / "layouts.json").read_text())
LAYOUT = LAYOUTS[int(os.environ.get("DEXBENCH_DV_LAYOUT", "0")) % len(LAYOUTS)]

OBJECTS = [
    usd("object", TEE_USD, pos=LAYOUT["object"]["pos"], quat_xyzw=LAYOUT["object"]["quat_xyzw"], mass=TEE_MASS, friction=TEE_FRICTION,
        solver=(64, 4), max_depenetration=5.0, contact_offset=0.005),   # pusht_cfg.py:56,62,67,
    usd("goal_tee", GOAL_USD, pos=LAYOUT["goal_tee"]["pos"], quat_xyzw=LAYOUT["goal_tee"]["quat_xyzw"], mass=GOAL_MASS,
        kinematic=True, collide=False),
]


def _yaw(quat_xyzw) -> float:
    """Yaw of the source's euler_xyz_from_quat."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rect_points(center_y: float, size_x: float, size_y: float) -> np.ndarray:
    nx = max(1, int(math.ceil(size_x / OVERLAP_POINT_STEP)))
    ny = max(1, int(math.ceil(size_y / OVERLAP_POINT_STEP)))
    dx, dy = size_x / nx, size_y / ny
    xs = np.linspace(-0.5 * size_x + 0.5 * dx, 0.5 * size_x - 0.5 * dx, nx)
    ys = np.linspace(center_y - 0.5 * size_y + 0.5 * dy, center_y + 0.5 * size_y - 0.5 * dy, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)


_H_CENTER_Y = -COM_Y
_V_CENTER_Y = _H_CENTER_Y + 0.5 * HORIZONTAL_SIZE[1] + 0.5 * VERTICAL_SIZE[1]
_LOCAL = np.concatenate([_rect_points(_H_CENTER_Y, *HORIZONTAL_SIZE), _rect_points(_V_CENTER_Y, *VERTICAL_SIZE)])   # 400 + 300 points


def _inside_count(objects) -> int:
    """How many of the tee's sample points lie inside the goal T, both projected onto the table (push_t_overlap_ratio)."""
    o, g = objects["object"], objects["goal_tee"]
    oy, gy = _yaw(o.quat_xyzw), _yaw(g.quat_xyzw)
    co, so, cg, sg = math.cos(oy), math.sin(oy), math.cos(gy), math.sin(gy)
    wx = _LOCAL[:, 0] * co - _LOCAL[:, 1] * so + float(o.pos[0])
    wy = _LOCAL[:, 0] * so + _LOCAL[:, 1] * co + float(o.pos[1])
    dx, dy = wx - float(g.pos[0]), wy - float(g.pos[1])
    px, py = dx * cg + dy * sg, -dx * sg + dy * cg
    hx, hy, vx, vy = 0.5 * HORIZONTAL_SIZE[0], 0.5 * HORIZONTAL_SIZE[1], 0.5 * VERTICAL_SIZE[0], 0.5 * VERTICAL_SIZE[1]
    in_h = (px >= -hx) & (px <= hx) & (py >= _H_CENTER_Y - hy) & (py <= _H_CENTER_Y + hy)
    in_v = (px >= -vx) & (px <= vx) & (py >= _V_CENTER_Y - vy) & (py <= _V_CENTER_Y + vy)
    return int(np.count_nonzero(in_h | in_v))


def overlap(objects) -> float:
    """Share (0..1) of the tee's footprint that lies inside the goal outline."""
    return _inside_count(objects) / len(_LOCAL)


def success(objects) -> bool:
    """The source task's `push_t_success`: overlap >= 0.90 (compared in float32, as the source does)."""
    return bool(np.float32(_inside_count(objects)) / np.float32(len(_LOCAL)) >= np.float32(OVERLAP_SUCCESS_THRESHOLD))


def score(objects) -> float:
    return 1.0 if success(objects) else 0.0


def distance(objects) -> float:
    """Metres between the tee's origin and the goal outline's origin on the table plane (the angle is not counted)."""
    o, g = objects["object"], objects["goal_tee"]
    return float(np.linalg.norm(np.asarray(o.pos, float)[:2] - np.asarray(g.pos, float)[:2]))
