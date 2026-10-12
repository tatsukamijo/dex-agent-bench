"""Scripted expert for the side power grasp pick-and-place. Produces full 56-dim move_to targets."""
import math
import numpy as np
from . import actions as A
from .scene import ARM_BASE, TARGET_POS, OBJECT_HALF_H, GRASP_PITCH

# Finger postures (22 values in HAND_JOINTS order). AA joints are mirrored for the left hand by sign.
def posture(thumb=(0, 0, 0, 0, 0), fingers=(0, 0, 0), pinky_cmc=0.0, side="right"):
    """thumb=(CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP); fingers=(MCP_FE, PIP, DIP) applied to index..pinky."""
    v = np.zeros(22)
    v[0:5] = thumb
    for base in (5, 9, 13):           # index, middle, ring: MCP_FE, MCP_AA, PIP, DIP
        v[base] = fingers[0]; v[base + 2] = fingers[1]; v[base + 3] = fingers[2]
    v[17] = pinky_cmc                 # pinky CMC
    v[18] = fingers[0]; v[20] = fingers[1]; v[21] = fingers[2]
    if side == "left":                # mirror abduction joints
        for i in (1, 3, 6, 10, 14, 19):
            v[i] = -v[i]
    return v

OPEN = dict(thumb=(0.0, 0.0, 0.0, 0.0, 0.0), fingers=(0.0, 0.0, 0.0))
CLOSED = dict(thumb=(1.3, 0.0, 0.9, 0.0, 0.7), fingers=(1.0, 1.4, 0.8), pinky_cmc=0.1)

HOVER_Z = 0.20
GRASP_Z = OBJECT_HALF_H + 0.02      # grasp point 2 cm above the can centre (fingers wrap the upper half, thumb on top)
APPROACH_DIST = 0.12
OVERSHOOT = 0.02        # advance slightly past the can centre so the palm seats the can against itself
LIFT_Z = 0.22
PLACE_Z = OBJECT_HALF_H + 0.02


def cube_yaw_aligned(yaw):
    """Equivalent cube yaw in (-45, 45] degrees (a cube has 4-fold symmetry)."""
    y = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    return y


class ScriptedExpert:
    """Generates the sequence of (targets_vec, note) for an episode; uses privileged object pose."""

    def __init__(self, env, side):
        self.env = env
        self.side = side
        self.other = "left" if side == "right" else "right"

    def _eef(self, p_world, yaw):
        return np.r_[p_world - ARM_BASE[self.side], yaw, GRASP_PITCH, 0.0]

    def _target(self, eef, hand_posture):
        vec = self.env.cmd.copy()
        i0 = A.DIM_INDEX[f"{self.side}_x"]
        vec[i0:i0 + 6] = eef
        vec[i0 + 6:i0 + 28] = hand_posture
        return vec

    def plan(self):
        env = self.env
        ox, oy, oyaw = env.object_init
        yaw = 0.0                                              # the can is round: approach straight from behind (-x)
        n = np.array([math.cos(yaw), math.sin(yaw), 0.0])      # palm normal (approach direction)
        obj = np.array([ox, oy, OBJECT_HALF_H])
        tgt = TARGET_POS[self.side].copy()
        s = self.side
        open_p = posture(side=s, **OPEN)
        closed_p = posture(side=s, **CLOSED)
        pre = obj - APPROACH_DIST * n
        seat = obj + OVERSHOOT * n
        steps = [
            (self._target(self._eef(np.r_[pre[:2], HOVER_Z], yaw), open_p),
             f"The red can stands on the table ahead of the {s} hand; the blue target pad is further forward. Moving the open {s} hand up and over to a point behind the can, palm facing forward toward it."),
            (self._target(self._eef(np.r_[pre[:2], GRASP_Z], yaw), open_p),
             f"The {s} hand is above the pre-grasp point behind the can. Lowering the open hand to the can's mid-height so the palm faces its near side."),
            (self._target(self._eef(np.r_[seat[:2], GRASP_Z], yaw), open_p),
             f"The open {s} palm is at can height a few centimetres behind the can. Advancing straight forward until the can is seated against the palm between the fingers and thumb."),
            (self._target(self._eef(np.r_[seat[:2], GRASP_Z], yaw), closed_p),
             f"The can is against the {s} palm. Curling all four fingers around the can's far side and flexing the thumb down over it to enclose it."),
            (self._target(self._eef(np.r_[seat[:2], LIFT_Z], yaw), closed_p),
             f"The fingertips report contact and the can is enclosed in the {s} hand. Lifting straight up."),
            (self._target(self._eef(np.r_[tgt[:2], LIFT_Z], yaw), closed_p),
             f"The can is held up in the {s} hand. Carrying it over to the blue target pad."),
            (self._target(self._eef(np.r_[tgt[:2], PLACE_Z], yaw), closed_p),
             f"The held can is above the blue target pad. Lowering it until its base rests on the pad."),
            (self._target(self._eef(np.r_[tgt[:2], PLACE_Z], yaw), open_p),
             f"The can is resting on the target pad. Opening the fingers and thumb to release it."),
            (self._target(self._eef(np.r_[tgt[:2] - APPROACH_DIST * n[:2], PLACE_Z + 0.04], yaw), open_p),
             f"The can has been released on the pad. Retreating the open {s} hand backward and up, away from the can."),
        ]
        return steps
