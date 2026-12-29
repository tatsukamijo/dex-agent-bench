"""On the station table: a two-handle faucet on a pedestal, with a sink basin in front of it. Everything except the two
handles is fixed in place.

- Faucet (`articulation`): dark grey metal, 34 cm wide, 16 cm tall, bolted down. Its base is centred at
  x {fx:.3f}, y {fy:.3f}, z {fz:.3f} (m; x forward from the arm bases, y left, z up). The curved spout rises from the
  middle of the base and reaches 14 cm back toward the arm bases, over the sink. A lever handle sits at each end of the
  base, 10 cm either side of the spout: the right handle (joint `RevoluteJoint_faucet_3_right`) pivots at
  y {yr:.3f}, the left handle (joint `RevoluteJoint_faucet_3_left`) at y {yl:.3f}. Each lever is 8 cm long, lies
  1 to 4 cm above the base and starts pointing straight out sideways, away from the spout. Each turns about a
  vertical axis through its pivot, by at most 90 degrees, and only in the direction that swings its free end toward the
  arm bases. The handles are not sprung: they stay where they are left.
- Pedestal (`faucet_support`): a fixed light grey block, 12 cm (x) by 32 cm (y) by 10 cm high, standing on the table
  under the faucet. It is only drawn: it is not solid and things pass through it.
- Sink (`sink`): a fixed white ceramic rectangular basin, 38 cm (x) by 35 cm (y) by 10 cm high, standing on the table
  with its centre at x {sx:.3f}, y {sy:.3f}, between the faucet and the arm bases.
"""
# Port of DexVerse's Dexverse-OpenFaucet-v0 (github.com/ycyao216/DexVerse, BSD-3-Clause, revision 30cc673;
# tasks/config/articulation/openfaucet_cfg.py on top of articulation_base/articulation_base_cfg.py). Same faucet and sink
# files, scales, orientations, joint settings and success test. The whole source scene is shifted by one fixed offset
# (layouts.json), and the faucet stands where it stood in one of the 20 human teleop demos of that task:
# DEXBENCH_DV_LAYOUT (0..19, default 0) picks which; demos/demo_NN.* is that demo. The source moves the faucet per episode
# (x +0..0.2 m, y -0.2..0.2 m) and re-seats the sink and pedestal relative to it; here that spread is the 20 layouts.
#
# Faucet file: the source names model_faucet_3.usd, but make_articulation_cfg (articulation_base_cfg.py:99-101) swaps it
# for cached repairs that ship beside it: ensure_single_articulation_root -> model_faucet_3__cleaned.usd (the original
# also marks the left joint prim as an articulation root), then simplify_collision_approximation ->
# model_faucet_3__cleaned__collsimple.usd (the six "sdf" colliders become convexDecomposition), then
# normalize_joint_limits (no change: both joints already have lower <= upper). So the source simulates the collsimple
# file, and so do we; no SDF collider is involved on either side.
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from dvkit import ASSETS, Joint, ghost_box, usd  # noqa: E402

from yam_arena.task_file import Box  # noqa: E402

SCENE = "station"

FAUCET_USD = ASSETS / "synthesis/faucet001/model_faucet_3__cleaned__collsimple.usd"
FAUCET_SCALE = 0.75                         # openfaucet_cfg.py:106 articulation_scale
FAUCET_BASE_BODY = "E_body_1"               # the body the source bolts to the world (articulation_fix_root_link = True, :114)
JOINT_STIFFNESS = 0.0                       # openfaucet_cfg.py:188
JOINT_DAMPING = 0.0                         # :189
JOINT_STATIC_FRICTION = 0.4                 # :138 faucet_joint_static_friction (N m)
JOINT_DYNAMIC_FRICTION = 0.3                # :139
JOINT_ARMATURE = 0.01                       # :140
SINK_USD = ASSETS / "synthesis/sink/sink.usd"
SINK_SCALE = 0.83                           # :144
SINK_MASS = 1.0                             # :61 (kinematic, so only nominal)
SUPPORT_SIZE = (0.12, 0.32, 0.10)           # :166 support_footprint and :232 height = articulation_half_height_est
SUPPORT_COLOR = (0.8, 0.8, 0.8)             # :167

SUCCESS_ANGLE = float(np.radians(80.0))     # :130 success_threshold: |joint angle - start angle| >= this (rad), any joint
SUCCESS_HOLD_S = 0.15  # 3 steps at 20 Hz. The source environment ends on the first passing step; its demo recorder asked for 10 steps in a row at 60 Hz (0.167 s)

# The source simulator's joint order (the columns of obj_articulation_joints in the demos). Column 1 is the one that
# moves in all 20 demos, from 0 to -1.571 rad: only the right joint's limits (-90..0 degrees) allow that; the left
# joint's are 0..+90 degrees. It is also the order the joints appear in the file.
JOINT_ORDER = {"articulation": ["RevoluteJoint_faucet_3_left", "RevoluteJoint_faucet_3_right"]}

LAYOUTS = json.loads((pathlib.Path(__file__).resolve().parent / "layouts.json").read_text())
LAYOUT = LAYOUTS[int(os.environ.get("DEXBENCH_DV_LAYOUT", "0")) % len(LAYOUTS)]
_F, _S, _P = LAYOUT["articulation"], LAYOUT["sink"], LAYOUT["faucet_support"]
JOINT_START = dict(zip(JOINT_ORDER["articulation"], (float(v) for v in _F["joints"])))   # the source's reference angles (0, 0)

OBJECTS = [
    # Kinematic rigid body with the file's own convexDecomposition collider (openfaucet_cfg.py:47-64).
    usd("sink", SINK_USD, pos=_S["pos"], quat_xyzw=_S["quat_xyzw"], scale=SINK_SCALE, mass=SINK_MASS, kinematic=True),
    # A primitive cuboid in the source too (:83-97), with collision switched off there and here.
    ghost_box("faucet_support", pos=_P["pos"], size=SUPPORT_SIZE, color=SUPPORT_COLOR, yaw=_P["yaw"]),
    # Fixed-base articulation; link masses (4 kg base, 0.13 kg per handle) and the contact material (static 0.8,
    # dynamic 0.4, restitution 0.6) are the file's own, as in the source, which overrides neither. Both joints are
    # passive: zero drive gains; joint friction (static and dynamic) and armature only.
    usd("articulation", FAUCET_USD, pos=_F["pos"], quat_xyzw=_F["quat_xyzw"], scale=FAUCET_SCALE, fix_base=FAUCET_BASE_BODY,
        joints=[Joint(n, stiffness=JOINT_STIFFNESS, damping=JOINT_DAMPING, friction=JOINT_STATIC_FRICTION, start=JOINT_START[n],
                      armature=JOINT_ARMATURE, dynamic_friction=JOINT_DYNAMIC_FRICTION)
                for n in JOINT_ORDER["articulation"]]),
]

# Handle pivots in the faucet's own frame are at x -0.1295 (left) and +0.1315 (right), before scaling; the faucet is
# turned -90 degrees about z, which puts its +x on the world's -y.
__doc__ = __doc__.format(fx=_F["pos"][0], fy=_F["pos"][1], fz=_F["pos"][2], sx=_S["pos"][0], sy=_S["pos"][1],
                         yr=_F["pos"][1] - 0.1315 * FAUCET_SCALE, yl=_F["pos"][1] + 0.1295 * FAUCET_SCALE)


def turned(objects) -> np.ndarray:
    """How far each handle has turned from its start angle (rad, >= 0), in JOINT_ORDER."""
    q = objects["articulation"].joints
    return np.array([abs(float(q[n]) - JOINT_START[n]) for n in JOINT_ORDER["articulation"]])


def opened(objects) -> bool:
    """The source's success term: mdp.joint_relative_move(mode="displacement", op=">=", reduce="any") over all joints."""
    return bool((turned(objects) >= SUCCESS_ANGLE).any())


def success(objects) -> bool:
    return opened(objects)


def score(objects) -> float:
    """The source's reward term for this task, mdp.joint_open_reward (articulation_base_cfg.py:249-256, weight 5 there):
    the largest absolute joint angle as a fraction of the success angle, clipped to 0..1. It is 1.0 exactly when
    success() is true, because both handles start at 0."""
    q = objects["articulation"].joints
    return float(np.clip(max(abs(float(q[n])) for n in JOINT_ORDER["articulation"]) / SUCCESS_ANGLE, 0.0, 1.0))


def distance(objects) -> float:
    """Radians (not metres) the most-turned handle still has to turn to reach the success angle; 0 once reached."""
    return float(max(0.0, SUCCESS_ANGLE - turned(objects).max()))
