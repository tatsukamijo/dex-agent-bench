"""Scripted experts for the pick task (dexicl.pick_env): full 56-dim move_to targets from the privileged can pose.

Two grasp strategies on the palm-down start pose of the Panda rig:
  side: rotate the hand so the palm faces forward with the thumb up (as in the xArm7 can task), approach the can from
        behind at mid height, seat it against the palm, wrap the fingers, lift.
  top:  keep the palm down, lower the palm onto the can's top with the knuckles just past its far edge, curl the
        fingers down its far side and the thumb down its near side, lift.
Long motions are split so every call stays within the approver's 0.25 m / 1.0 rad limits.
"""
import math
import numpy as np
from . import actions as A
from .scripted import posture, OPEN, CLOSED
from .pick_env import OBJECT_HALF_H

HOVER_DZ = 0.22          # grasp-point height above the table top while travelling
APPROACH_DIST = 0.12
OVERSHOOT = 0.02
LIFT_DZ = 0.28           # grasp-point height above the table top after the lift (can bottom ~ 20 cm up)
SIDE_ORIENT = {"right": (-math.pi / 2, 0.0, -math.pi / 2), "left": (math.pi / 2, 0.0, math.pi / 2)}   # (yaw, pitch, roll)
TOP_CLOSED = dict(thumb=(1.2, 0.0, 0.8, 0.0, 0.6), fingers=(1.2, 1.2, 0.6), pinky_cmc=0.1)
TOP_DX = 0.03            # grasp point this far past the can axis so the knuckles clear the far edge
MAX_POS, MAX_ROT = 0.24, 0.95


class PickExpert:
    def __init__(self, env, side, strategy="side"):
        assert strategy in ("side", "top"), strategy
        self.env, self.side, self.strategy = env, side, strategy

    def _target(self, pos, orient, hand):
        vec = self.env.cmd.copy()
        i0 = A.DIM_INDEX[f"{self.side}_x"]
        vec[i0:i0 + 3] = pos
        vec[i0 + 3:i0 + 6] = orient
        vec[i0 + 6:i0 + 28] = hand
        return vec

    def _split(self, start_vec, target_vec, note):
        """Waypoints from start to target so that each call moves <= MAX_POS m and rotates <= MAX_ROT rad per dim."""
        i0 = A.DIM_INDEX[f"{self.side}_x"]
        dp = np.linalg.norm(target_vec[i0:i0 + 3] - start_vec[i0:i0 + 3])
        dr = np.max(np.abs(target_vec[i0 + 3:i0 + 6] - start_vec[i0 + 3:i0 + 6]))
        n = max(1, math.ceil(dp / MAX_POS), math.ceil(dr / MAX_ROT))
        out = []
        for k in range(1, n + 1):
            v = start_vec + (target_vec - start_vec) * (k / n)
            if k < n:
                v[i0 + 6:i0 + 28] = start_vec[i0 + 6:i0 + 28]      # fingers only at the last waypoint
            out.append((v, note if k == n else note + f" (part {k} of {n})"))
        return out

    def plan(self):
        env, s = self.env, self.side
        ox, oy, _, _ = env.object_init
        ztab = env.table_top_z()
        open_p, closed_p = posture(side=s, **OPEN), posture(side=s, **CLOSED)
        cur = env.cmd.copy()
        steps = []

        def go(pos, orient, hand, note):
            nonlocal cur
            tgt = self._target(pos, orient, hand)
            steps.extend(self._split(cur, tgt, note))
            cur = tgt

        i0 = A.DIM_INDEX[f"{s}_x"]
        if cur[i0 + 2] < ztab + HOVER_DZ - 0.02:                       # clear the table (and the can) before any lateral motion
            go([cur[i0], cur[i0 + 1], ztab + HOVER_DZ], (0.0, 0.0, 0.0), open_p,
               f"The red can stands upright on the table near the {s} hand. Raising the open {s} hand straight up first so it clears the can.")
        if self.strategy == "side":
            yaw, pitch, roll = SIDE_ORIENT[s]
            n = np.array([1.0, 0.0])                                   # approach straight from behind (-x)
            zg = ztab + OBJECT_HALF_H + 0.01
            pre = np.array([ox, oy]) - APPROACH_DIST * n
            seat = np.array([ox, oy]) + OVERSHOOT * n
            go([pre[0], pre[1], ztab + HOVER_DZ], (yaw, pitch, roll), open_p,
               f"The red can stands upright on the table ahead of the {s} hand. Turning the open {s} hand so its palm faces forward with the thumb up, and moving it above a point behind the can.")
            go([pre[0], pre[1], zg], (yaw, pitch, roll), open_p,
               f"The {s} palm faces the can from behind, above it. Lowering the open hand to the can's mid height.")
            go([seat[0], seat[1], zg], (yaw, pitch, roll), open_p,
               f"The open {s} palm is at can height a few centimetres behind it. Advancing forward until the can is seated against the palm between the fingers and the thumb.")
            go([seat[0], seat[1], zg], (yaw, pitch, roll), closed_p,
               f"The can touches the {s} palm. Curling the four fingers around its far side and flexing the thumb down over its top to enclose it.")
            go([seat[0], seat[1], ztab + LIFT_DZ], (yaw, pitch, roll), closed_p,
               f"The fingertips report contact and the can is enclosed in the {s} hand. Lifting it straight up and holding it.")
        else:
            top_closed = posture(side=s, **TOP_CLOSED)
            zt = ztab + 2 * OBJECT_HALF_H                              # can top
            gx = ox + TOP_DX
            go([gx, oy, zt + 0.10], (0.0, 0.0, 0.0), open_p,
               f"The red can stands upright on the table ahead of the {s} hand. Moving the open {s} hand, palm down, to hover above the can with the knuckles just past its far edge.")
            go([gx, oy, zt - 0.02], (0.0, 0.0, 0.0), open_p,
               f"The open {s} palm hovers above the can. Lowering it until the palm rests on the can's top.")
            go([gx, oy, zt - 0.02], (0.0, 0.0, 0.0), top_closed,
               f"The {s} palm is on the can's top. Curling the fingers down its far side and the thumb down its near side to clamp it.")
            go([gx, oy, ztab + LIFT_DZ], (0.0, 0.0, 0.0), top_closed,
               f"The can is clamped under the {s} palm between the fingers and the thumb. Lifting it straight up and holding it.")
        return steps
