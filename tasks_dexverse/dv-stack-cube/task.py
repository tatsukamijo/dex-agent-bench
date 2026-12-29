"""On the station table: a loose blue cube and a fixed orange cube, both 5 cm. The blue cube lies nearer the arm bases;
the orange cube stands 52 cm in front of the bases on the midline and cannot be moved. Nothing else is on the table.
"""
# Port of DexVerse's Dexverse-StackCube-v0 (github.com/ycyao216/DexVerse, BSD-3-Clause; tasks/config/grasping/
# stack_cube_cfg.py): same cube size and mass, same success test. The whole source scene is shifted by one fixed offset
# so the right arm reaches it (scripts/tasks/dexverse_convert.py), and the blue cube starts where it started in one of the 20
# human teleop demos of that task: DEXBENCH_DV_LAYOUT (0..19, default 0) picks which; demos/demo_NN.* is that demo.
import json
import os
from pathlib import Path

import numpy as np

from yam_arena.task_file import Box

SCENE = "station"
CUBE = 0.05                    # edge (m)
CUBE_MASS = 0.08               # kg
XY_TOL = 0.035                 # blue cube's centre within this of the orange cube's centre, horizontally
Z_TOL = 0.025                  # and its height above the orange cube's centre within this of one cube edge
LIN_VEL_MAX = 0.08             # m/s
ANG_VEL_MAX = 1.0              # rad/s
SUCCESS_HOLD_S = 1.0

LAYOUTS = json.loads((Path(__file__).resolve().parent / "layouts.json").read_text())
LAYOUT = LAYOUTS[int(os.environ.get("DEXBENCH_DV_LAYOUT", "0")) % len(LAYOUTS)]

OBJECTS = [
    Box("cube", pos=tuple(LAYOUT["cube"]["pos"]), size=(CUBE,) * 3, mass=CUBE_MASS, color=(0.2, 0.45, 0.9), yaw=LAYOUT["cube"]["yaw"]),
    Box("base_cube", pos=tuple(LAYOUT["base_cube"]["pos"]), size=(CUBE,) * 3, color=(0.9, 0.35, 0.2)),
]


def stacked(objects) -> bool:
    """The source task's `cube_stacked`: centred and settled on top of the fixed cube."""
    c, b = objects["cube"], objects["base_cube"]
    d = np.asarray(c.pos, float) - np.asarray(b.pos, float)
    return bool(np.linalg.norm(d[:2]) <= XY_TOL and abs(d[2] - CUBE) <= Z_TOL
                and np.linalg.norm(c.lin_vel) <= LIN_VEL_MAX and np.linalg.norm(c.ang_vel) <= ANG_VEL_MAX)


def success(objects) -> bool:
    return stacked(objects)


def score(objects) -> float:
    return 1.0 if stacked(objects) else 0.0


def distance(objects) -> float:
    """Metres from the blue cube's centre to the stacked position (one edge above the orange cube's centre)."""
    c, b = objects["cube"], objects["base_cube"]
    return float(np.linalg.norm(np.asarray(c.pos, float) - (np.asarray(b.pos, float) + [0.0, 0.0, CUBE])))
