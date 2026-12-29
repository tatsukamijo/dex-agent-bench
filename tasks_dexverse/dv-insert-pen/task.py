"""On the station table: a loose pen and a fixed pen holder. The pen is black with gold trim, 185 mm long and about
19 mm thick, 20 g; it lies flat on the table 20 to 30 cm in front of the arm bases and 10 to 30 cm right of the midline,
turned by up to 30 degrees about the vertical. The pen holder is a wood-coloured round cup, 80 mm across and 120 mm tall,
open at the top (the opening is about 70 mm wide, the cavity about 115 mm deep); it stands upright 65 to 70 cm in front
of the bases and 15 to 25 cm right of the midline and cannot be moved. Nothing else is on the table.
"""
# Port of DexVerse's Dexverse-InsertPen-v0 (github.com/ycyao216/DexVerse, BSD-3-Clause, revision 30cc673;
# tasks/config/contact_rich/insertpen_cfg.py). Same object files, scale, masses and success test. The whole source scene
# is shifted by one fixed offset (scripts/tasks/dexverse_convert.py) and both objects start where they started in one of the 20
# human teleop demos of that task: DEXBENCH_DV_LAYOUT (0..19, default 0) picks which; demos/demo_NN.* is that demo.
#
# Object files: the source does not load model_pen_0.usd / model_pen_holder001_0.usd directly but the copies that
# prepare_insertion_usd() caches next to them (synthesis_insertion_assets.py:57-88; insertpen_cfg.py:50-54). Both caches
# exist in the release and are not older than their sources, so they are what the source resolves to:
#   pen:    one rigid body on /root, the six meshes keep their authored convexDecomposition colliders
#   holder: one rigid body on /root, its single mesh re-authored to approximation "none" (exact triangle mesh), which is
#           what keeps the cup hollow; valid in PhysX because the holder is kinematic
# /root and the part Xforms carry identity transforms in both the original and the prepared files (the cap sub-Xform's
# 9 mm offset is the same in both), so the origin the recorded poses refer to is the same either way.
# Friction: neither cfg sets a physics material, so the one bound inside the files applies (static 0.5, dynamic 0.3,
# restitution 0.4 on every collider of both files). friction= is left unset here so dvkit keeps that binding.
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from dvkit import ASSETS, usd  # noqa: E402

SCENE = "station"

PEN_USD = ASSETS / "synthesis/pen/model_pen_0__collapsed__insertion_prepared_v2.usd"
HOLDER_USD = ASSETS / "synthesis/pen_holder001/model_pen_holder001_0__none__insertion_prepared_v2.usd"
ASSET_SCALE = 1.0              # insertpen_cfg.py:56
PEN_MASS = 0.02                # kg, insertpen_cfg.py:109
HOLDER_MASS = 0.2              # kg, insertpen_cfg.py:140 (no effect while kinematic)

# Reference points in each object's own frame (m), insertpen_cfg.py:59-76.
PEN_CENTERLINE_Z = 0.0095
PEN_TIP_LOCAL = (-0.090, 0.0, PEN_CENTERLINE_Z)       # the pen's -x end
PEN_TIP2_LOCAL = (0.0944, 0.0, PEN_CENTERLINE_Z)      # the pen's +x end
HOLDER_OPENING_LOCAL = (0.0, 0.0, 0.120)              # centre of the rim, at the holder's height

# Success thresholds, insertpen_cfg.py:89-90 (both comparisons strict, mdp/utils.py:483-486).
SUCCESS_CENTER_DIST = 0.038    # a pen end within this of the opening centre, horizontally (world xy)
SUCCESS_Z = -0.03              # and that end more than 3 cm below the rim (world z)
SUCCESS_HOLD_S = 0.15  # 3 steps at 20 Hz. The source environment ends on the first passing step; its demo recorder asked for 10 steps in a row at 60 Hz (0.167 s)

LAYOUTS = json.loads((pathlib.Path(__file__).resolve().parent / "layouts.json").read_text())
LAYOUT = LAYOUTS[int(os.environ.get("DEXBENCH_DV_LAYOUT", "0")) % len(LAYOUTS)]

OBJECTS = [
    usd("pen", PEN_USD, pos=LAYOUT["pen"]["pos"], quat_xyzw=LAYOUT["pen"]["quat_xyzw"], scale=ASSET_SCALE, mass=PEN_MASS,
        solver=(64, 4), max_depenetration=5.0, contact_offset=None),   # the source's solver settings; contact offsets as the file has them,
    usd("pen_holder", HOLDER_USD, pos=LAYOUT["pen_holder"]["pos"], quat_xyzw=LAYOUT["pen_holder"]["quat_xyzw"],
        scale=ASSET_SCALE, mass=HOLDER_MASS, kinematic=True, contact_offset=None),
]


def _tip_offsets(objects):
    """For each pen end: (horizontal distance to the opening centre, height above the rim). World frame, as the source."""
    pen, holder = objects["pen"], objects["pen_holder"]
    target = holder.to_world(HOLDER_OPENING_LOCAL)
    out = []
    for local in (PEN_TIP_LOCAL, PEN_TIP2_LOCAL):
        d = pen.to_world(local) - target
        out.append((float(np.linalg.norm(d[:2])), float(d[2])))
    return out


def inserted(objects) -> bool:
    """The source task's `factory_insert_success` (mdp/utils.py:443-488): either end centred and below the rim."""
    return any(xy < SUCCESS_CENTER_DIST and z < SUCCESS_Z for xy, z in _tip_offsets(objects))


def success(objects) -> bool:
    return inserted(objects)


def score(objects) -> float:
    return 1.0 if inserted(objects) else 0.0


def distance(objects) -> float:
    """Metres the nearer pen end is from the success region (the 38 mm cylinder about the opening's vertical axis, from
    3 cm below the rim downwards); 0 inside it."""
    return float(min(np.hypot(max(0.0, xy - SUCCESS_CENTER_DIST), max(0.0, z - SUCCESS_Z)) for xy, z in _tip_offsets(objects)))
