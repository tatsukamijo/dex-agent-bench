"""GRASP-taxonomy (Feix et al., 2016) grasp types realised on the Sharpa Wave hand.

Each type: taxonomy metadata (number, name, power/intermediate/precision, opposition, virtual fingers, thumb abducted or
adducted), ONE template posture (22 joint angles, right hand; mirrored for the left), the fingers that make contact
(active), and default fingertip force targets in newtons. The agent picks a template and may override any joint values.

Joint conventions (right hand, from the calibration renders): thumb CMC_FE swings the thumb across/in front of the palm
(opposition); CMC_AA > 0 brings the thumb next to the index (adduction), < 0 spreads it out; MCP_FE / IP flex toward the
palm. Finger MCP_FE / PIP / DIP flex toward the palm; MCP_AA > 0 moves a finger toward the pinky side.
"""
import numpy as np
from . import actions as A

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
IDX = {j: i for i, j in enumerate(A.HAND_JOINTS)}
FINGER_JOINTS = {"thumb": A.HAND_JOINTS[0:5], "index": A.HAND_JOINTS[5:9], "middle": A.HAND_JOINTS[9:13],
                 "ring": A.HAND_JOINTS[13:17], "pinky": A.HAND_JOINTS[17:22]}
FLEX = {j for j in A.HAND_JOINTS if j.endswith(("_FE", "_PIP", "_DIP", "_IP")) and j != "thumb_CMC_FE"}
TUCK = (1.4, 0.0, 1.6, 1.2)          # finger (MCP_FE, MCP_AA, PIP, DIP) folded into the palm, out of the way


def _q(thumb=(0, 0, 0, 0, 0), index=(0, 0, 0, 0), middle=(0, 0, 0, 0), ring=(0, 0, 0, 0), pinky=(0, 0, 0, 0), pinky_cmc=0.0):
    v = np.zeros(22)
    v[0:5] = thumb; v[5:9] = index; v[9:13] = middle; v[13:17] = ring
    v[17] = pinky_cmc; v[18:22] = pinky
    return v


def _all4(f, spread=(0.0, 0.0, 0.0, 0.0)):
    """same (MCP_FE, PIP, DIP) on all four fingers, with per-finger AA spread."""
    return [(f[0], s, f[1], f[2]) for s in spread]


SPREAD = (-0.25, -0.08, 0.08, 0.30)   # fan the fingers apart (index toward the thumb side, pinky away)
G = {}


def _add(num, name, cls, opp, vf, thumb, posture, active, force, objects, note=""):
    G[num] = dict(id=num, name=name, cls=cls, opposition=opp, vf=vf, thumb_pos=thumb, posture=posture, active=active,
                  force=force, objects=objects, note=note)


P, I, R = "power", "intermediate", "precision"
_add(1, "Large Diameter", P, "palm", "2-5", "abducted", _q((1.0, 0, 0.5, 0, 0.3), *_all4((0.45, 0.55, 0.35))),
     FINGERS, {"thumb": 5, "index": 4, "middle": 4, "ring": 4, "pinky": 3}, "large cylinder, bottle body, thick handle")
_add(2, "Small Diameter", P, "palm", "2-5", "abducted", _q((1.2, 0, 0.9, 0, 0.8), *_all4((1.2, 1.5, 1.0))),
     FINGERS, {"thumb": 5, "index": 4, "middle": 4, "ring": 4, "pinky": 3}, "thin bar, rod, rail")
_add(3, "Medium Wrap", P, "palm", "2-5", "abducted", _q((1.15, 0, 0.7, 0, 0.5), *_all4((0.85, 1.05, 0.7))),
     FINGERS, {"thumb": 5, "index": 4, "middle": 4, "ring": 4, "pinky": 3}, "can, cup, medium handle")
_add(4, "Adducted Thumb", P, "palm", "2-5", "adducted", _q((0.2, 0.35, 0.4, 0, 0.3), *_all4((0.85, 1.05, 0.7))),
     ("index", "middle", "ring", "pinky"), {"index": 4, "middle": 4, "ring": 4, "pinky": 3}, "tool handle held with the thumb along it")
_add(10, "Power Disk", P, "palm", "2-5", "abducted", _q((1.0, -0.15, 0.5, 0, 0.4), *_all4((0.7, 0.7, 0.4), SPREAD)),
     FINGERS, {"thumb": 4, "index": 3, "middle": 3, "ring": 3, "pinky": 3}, "jar lid from above, large knob, disk")
_add(11, "Power Sphere", P, "palm", "2-5", "abducted", _q((1.3, -0.1, 0.7, 0, 0.5), *_all4((0.8, 0.9, 0.6), SPREAD), pinky_cmc=0.26),
     FINGERS, {"thumb": 4, "index": 3, "middle": 3, "ring": 3, "pinky": 3}, "ball, apple, round object in the palm")
_add(15, "Fixed Hook", P, "palm", "2-5", "adducted", _q((0.0, 0.35, 0.0, 0, 0.0), *_all4((0.3, 1.4, 1.0))),
     ("index", "middle", "ring", "pinky"), {"index": 4, "middle": 4, "ring": 4, "pinky": 3},
     "door or drawer handle pulled with curled fingers, bag handle", "thumb stays out of the way")
_add(17, "Index Finger Extension", P, "palm", "3-5", "adducted",
     _q((0.2, 0.35, 0.4, 0, 0.3), (0.3, 0, 0.2, 0.1), *_all4((0.85, 1.05, 0.7))[1:]),
     ("index", "middle", "ring", "pinky"), {"index": 2, "middle": 4, "ring": 4, "pinky": 3},
     "tool handle (knife, screwdriver) with the index finger extended along it")
_add(16, "Lateral", I, "side", "2", "adducted", _q((0.3, 0.35, 0.9, 0, 0.5), (1.2, 0, 1.2, 0.6), *[TUCK] * 3),
     ("thumb", "index"), {"thumb": 2, "index": 1.5}, "key, card, thin flat object pressed between thumb pad and the side of the index")
_add(23, "Adduction Grip", I, "side", "2", "adducted", _q((0.8, 0.2, 0.9, 0, 0.6), (0.2, 0.1, 0.1, 0.0), (0.2, -0.1, 0.1, 0.0), TUCK, TUCK),
     ("index", "middle"), {"index": 1, "middle": 1}, "thin object held between index and middle finger (like a cigarette)")
_add(9, "Palmar Pinch", R, "pad", "2", "abducted", _q((1.4, 0, 0.4, 0, 0.2), (0.9, 0, 0.5, 0.2), *[TUCK] * 3),
     ("thumb", "index"), {"thumb": 1.5, "index": 1.5}, "small object between the thumb pad and the index pad")
_add(24, "Tip Pinch", R, "pad", "2", "abducted", _q((1.5, 0, 0.6, 0, 0.9), (0.8, 0, 1.0, 0.8), *[TUCK] * 3),
     ("thumb", "index"), {"thumb": 1.0, "index": 1.0}, "tiny object, needle, coin edge between the fingertips")
_add(8, "Prismatic 2 Finger", R, "pad", "2-3", "abducted", _q((1.3, 0, 0.2, 0, 0.1), (0.8, 0.05, 0.2, 0.1), (0.8, -0.05, 0.2, 0.1), TUCK, TUCK),
     ("thumb", "index", "middle"), {"thumb": 2, "index": 1.5, "middle": 1.5}, "peg, pen, thin box held by the pads")
_add(6, "Prismatic 4 Finger", R, "pad", "2-5", "abducted", _q((1.2, 0, 0.3, 0, 0.2), *_all4((0.8, 0.3, 0.2))),
     FINGERS, {"thumb": 2.5, "index": 1.5, "middle": 1.5, "ring": 1.5, "pinky": 1}, "box, book, flat-sided object held by the pads")
_add(14, "Tripod", R, "pad", "2-3", "abducted", _q((1.5, 0, 0.5, 0, 0.5), (0.8, 0.1, 0.8, 0.5), (0.8, -0.1, 0.8, 0.5), TUCK, TUCK),
     ("thumb", "index", "middle"), {"thumb": 2, "index": 1.5, "middle": 1.5}, "small ball, cap, small part held by three fingertips")
_add(12, "Precision Disk", R, "pad", "2-5", "abducted", _q((1.2, -0.15, 0.3, 0, 0.2), *_all4((0.7, 0.4, 0.2), SPREAD)),
     FINGERS, {"thumb": 2, "index": 1.5, "middle": 1.5, "ring": 1.5, "pinky": 1}, "bottle cap, jar lid, disk held by the pads from above")
_add(13, "Precision Sphere", R, "pad", "2-5", "abducted", _q((1.4, -0.1, 0.5, 0, 0.5), *_all4((0.7, 0.7, 0.5), SPREAD), pinky_cmc=0.2),
     FINGERS, {"thumb": 2, "index": 1.5, "middle": 1.5, "ring": 1.5, "pinky": 1}, "ball or fruit held by the fingertips, not the palm")
_add(22, "Parallel Extension", R, "pad", "2-5", "adducted", _q((0.6, 0.35, 0.3, 0, 0.0), *_all4((1.0, 0.0, 0.0))),
     FINGERS, {"thumb": 2.5, "index": 1.5, "middle": 1.5, "ring": 1.5, "pinky": 1}, "flat box or book held between straight fingers and thumb")


def mirror(q, side):
    q = np.array(q, dtype=float).copy()
    if side == "left":                  # abduction joints change sign on the mirrored hand (as dexicl.scripted.posture)
        for j in ("thumb_CMC_AA", "thumb_MCP_AA", "index_MCP_AA", "middle_MCP_AA", "ring_MCP_AA", "pinky_MCP_AA"):
            q[IDX[j]] = -q[IDX[j]]
    return q


def table_text():
    """The grasp table shown to the agent: one line per type with the template joint angles and the force targets."""
    lines = []
    for g in G.values():
        q = ", ".join(f"{v:.2f}" for v in g["posture"])
        forces = ", ".join(f"{f} {n:g} N" for f, n in g["force"].items())
        lines.append(f"#{g['id']} {g['name']} ({g['cls']}, {g['opposition']} opposition, virtual fingers {g['vf']}, thumb {g['thumb_pos']}): "
                     f"{g['objects']}. Contact fingers and default force targets: {forces}. Template joints (right hand, "
                     f"{', '.join(A.HAND_JOINTS)} order): [{q}].")
    return "\n".join(lines)
