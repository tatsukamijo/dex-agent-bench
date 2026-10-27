"""Bottle-opening task on the DexJoCo bimanual Panda + Sharpa Wave scene (new task, not part of DexJoCo).

A capped lab bottle (12.4 cm tall, 6.2 cm body diameter, wide 5.3 cm ribbed cap, like a GL45 media bottle) stands loose on the table between the arms. The cap sits on a
hinge about the bottle's axis with joint friction, like a screw cap: it only turns when twisted with more torque than its
friction, it cannot be tightened past closed, and turning it counterclockwise seen from above loosens it. The bottle stands
on a low-friction base, so twisting the cap without holding the bottle mostly spins the whole bottle: one hand has to hold
the bottle while the other turns the cap. Success: the cap has turned at least one full turn (360 degrees) relative to the
bottle and the bottle is upright at the end. Same rig, task frame, executor, cameras and observation text as the other
DexJoCo tasks (dexicl.mw_env.RigEnv); the scene is the Sharpa microwave scene with the microwave and hot dog removed, as in
dexicl.pick_env. See docs/BOTTLE.md.
"""
import math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

from . import actions as A
from .mw_env import (RigEnv, TASK_XML, ROOT, FRAME_ORIGIN, TABLE_DH, IMG, patch_rig, composite,
                     CONTROL_DT, SUBSTEPS, FINGER_PER_STEP, PHYSICS_DT, eef_to_pose, pose_to_eef)   # re-exported like pick_env
from .pick_env import _prune_assets

BOTTLE_XML = ROOT / "data" / "dexjoco" / "bottle_sharpa.xml"
# bottle frame: origin at the centre of the base, +z up the bottle axis
BODY_R, BODY_HALF = 0.031, 0.0425        # main body 0..0.085
SHOULDER_R, SHOULDER_Z, SHOULDER_HALF = 0.027, 0.0905, 0.0055   # 0.085..0.096
NECK_R, NECK_Z, NECK_HALF = 0.0215, 0.101, 0.005                # 0.096..0.106, mostly inside the cap skirt
CAP_R, CAP_Z, CAP_HALF = 0.0265, 0.111, 0.0125  # cap spans 0.0985..0.1235
CAP_FACETS = 16                          # visual ribs of the cap, alternating two blues
BOTTLE_MASS, CAP_MASS = 0.25, 0.015
CAP_FRICTIONLOSS = 0.05                  # N m needed to turn the cap
BASE_FRICTION = 0.12                     # bottle-table sliding friction: a loose bottle spins before the cap turns (checked in sim)
TURN_GOAL = 2 * math.pi                  # one full turn counterclockwise (seen from above)
SPAWN_X = (0.60, 0.70)                   # task frame, between the arms (left base y = +0.40, right base y = -0.32)
SPAWN_Y = (-0.02, 0.10)
INSTRUCTION = ("Open the bottle: unscrew its blue cap by turning it counterclockwise (seen from above) through at least one full "
               "turn, and leave the bottle standing upright. The bottle stands loose on the table and spins if the cap is twisted "
               "without holding it.")
SIDE_LABEL = "bimanual"


def sample_layout(seed):
    rng = np.random.default_rng(int(seed))
    dh = float(rng.uniform(*TABLE_DH))
    x, y = float(rng.uniform(*SPAWN_X)), float(rng.uniform(*SPAWN_Y))
    yaw = float(rng.uniform(-180.0, 180.0))
    return {"table_dh": dh, "bottle_xy": [x, y], "bottle_yaw_deg": yaw}


def _cyl(parent, name, r, z, half, rgba, **kw):
    return ET.SubElement(parent, "geom", {"name": name, "type": "cylinder", "size": f"{r} {half}", "pos": f"0 0 {z}", "rgba": rgba, **kw})


def bottle_xml():
    """Sharpa microwave scene with the rig patches, the microwave and hot dog removed, and the bottle added. Cached under data/."""
    tree = ET.parse(TASK_XML); root = tree.getroot()
    patch_rig(root)
    wb = root.find("worldbody")
    for child in list(wb):
        if child.tag == "body" and ({b.get("name") for b in child.iter("body")} & {"hot_dog", "microwave_object"}):
            wb.remove(child)
    bodies = {b.get("name") for b in root.iter("body")}
    joints = {j.get("name") for j in root.iter("joint")}
    for sec in ("sensor", "equality", "contact"):
        s = root.find(sec)
        if s is None:
            continue
        for el in list(s):
            refs = [el.get(k) for k in ("joint", "joint1", "joint2", "body", "body1", "body2", "objname") if el.get(k)]
            if any(r not in bodies and r not in joints for r in refs):
                s.remove(el)
    glass = "0.88 0.93 0.97 0.55"
    b = ET.SubElement(wb, "body", {"name": "bottle", "pos": "-0.4 0 1.0"})
    ET.SubElement(b, "freejoint", {"name": "bottle_free"})
    ET.SubElement(b, "inertial", {"pos": f"0 0 {BODY_HALF}", "mass": str(BOTTLE_MASS),
                                  "diaginertia": f"{BOTTLE_MASS * (3 * BODY_R**2 + (2 * BODY_HALF)**2) / 12:.6f} "
                                                 f"{BOTTLE_MASS * (3 * BODY_R**2 + (2 * BODY_HALF)**2) / 12:.6f} {BOTTLE_MASS * BODY_R**2 / 2:.6f}"})
    _cyl(b, "bottle_body", BODY_R, BODY_HALF, BODY_HALF, glass, friction=f"{BASE_FRICTION} 0.005 0.0001", priority="1")   # priority: MuJoCo otherwise takes the max friction of the pair (the table's 1.0)
    _cyl(b, "bottle_shoulder", SHOULDER_R, SHOULDER_Z, SHOULDER_HALF, glass, friction="1 0.005 0.0001")
    _cyl(b, "bottle_neck", NECK_R, NECK_Z, NECK_HALF, glass, friction="1 0.005 0.0001")
    for i, z in enumerate((0.03, 0.055)):   # faint graduation bands
        _cyl(b, f"bottle_band{i}", BODY_R + 0.0003, z, 0.0012, "0.65 0.7 0.75 0.7", contype="0", conaffinity="0", mass="0")
    ET.SubElement(b, "geom", {"name": "bottle_mark", "type": "box", "size": "0.004 0.004 0.004", "pos": f"{SHOULDER_R + 0.001} 0 {SHOULDER_Z}",
                              "rgba": "0.1 0.1 0.1 1", "contype": "0", "conaffinity": "0", "mass": "0"})
    c = ET.SubElement(b, "body", {"name": "cap", "pos": f"0 0 {CAP_Z}"})
    ET.SubElement(c, "joint", {"name": "cap_hinge", "type": "hinge", "axis": "0 0 1", "limited": "true", "range": "0 30",
                               "frictionloss": str(CAP_FRICTIONLOSS), "damping": "0.002", "armature": "0.0002"})
    _cyl(c, "cap_geom", CAP_R, 0.0, CAP_HALF, "0.2 0.42 0.95 1", mass=str(CAP_MASS), friction="1.5 0.01 0.0001")
    half_w = CAP_R * math.tan(math.pi / CAP_FACETS)
    for i in range(CAP_FACETS):   # flat ribs just outside the collision cylinder: the striped look of a moulded cap
        a = 2 * math.pi * i / CAP_FACETS
        ET.SubElement(c, "geom", {"name": f"cap_rib{i}", "type": "box", "size": f"0.0015 {half_w:.5f} {CAP_HALF}",
                                  "pos": f"{(CAP_R - 0.001) * math.cos(a):.5f} {(CAP_R - 0.001) * math.sin(a):.5f} 0",
                                  "quat": f"{math.cos(a / 2):.6f} 0 0 {math.sin(a / 2):.6f}",
                                  "rgba": "0.15 0.33 0.9 1" if i % 2 else "0.4 0.62 1 1", "contype": "0", "conaffinity": "0", "mass": "0"})
    ET.SubElement(c, "geom", {"name": "cap_mark", "type": "box", "size": "0.0015 0.0045 0.0095", "pos": f"{CAP_R + 0.0012} 0 0",
                              "rgba": "1 0.45 0.05 1", "contype": "0", "conaffinity": "0", "mass": "0"})
    _prune_assets(root)
    BOTTLE_XML.parent.mkdir(parents=True, exist_ok=True)
    tree.write(BOTTLE_XML)
    return BOTTLE_XML


class BottleEnv(RigEnv):
    SIDE_LABEL = SIDE_LABEL
    INSTRUCTION = INSTRUCTION

    def __init__(self, render=True, img_size=IMG):
        super().__init__(bottle_xml(), render, img_size)
        m = self.model
        self.bottle, self.cap = m.body("bottle").id, m.body("cap").id
        self.bottle_qadr = m.jnt_qposadr[m.joint("bottle_free").id]
        self.cap_qadr = m.jnt_qposadr[m.joint("cap_hinge").id]
        self.turn_max = 0.0
        self.yaw0 = 0.0
        self.z_rest = None

    # ---------------- reset ----------------
    def _place_objects(self, lay):
        d = self.data
        x, y = lay["bottle_xy"]
        yaw = math.radians(lay["bottle_yaw_deg"])
        a = self.bottle_qadr
        d.qpos[a:a + 3] = [FRAME_ORIGIN[0] + x, FRAME_ORIGIN[1] + y, FRAME_ORIGIN[2] + self.table_top_z() + 0.001]
        d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qpos[self.cap_qadr] = 0.0

    def reset(self, seed=0, side=SIDE_LABEL, layout=None):
        self.side = SIDE_LABEL
        lay = layout or sample_layout(seed)
        self.object_init = (lay["bottle_xy"][0], lay["bottle_xy"][1], lay["bottle_yaw_deg"], lay["table_dh"])
        self.turn_max = 0.0
        self.z_rest = None
        self._reset_rig(lay)
        self.yaw0 = self._bottle_yaw()
        self.z_rest = float(self.data.xpos[self.bottle, 2])
        return self.observe()

    # ---------------- state ----------------
    def _bottle_yaw(self):
        R = self.data.xmat[self.bottle].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def cap_turn(self):
        """Cap rotation relative to the bottle (rad, >= 0; positive = counterclockwise seen from above = loosening)."""
        return float(self.data.qpos[self.cap_qadr])

    def bottle_spin(self):
        """Bottle yaw change since the start of the episode (rad, wrapped to [-pi, pi])."""
        return (self._bottle_yaw() - self.yaw0 + math.pi) % (2 * math.pi) - math.pi

    def upright(self):
        return bool(self.data.xmat[self.bottle].reshape(3, 3)[2, 2] > math.cos(math.radians(25)))

    def lift(self):
        return 0.0 if self.z_rest is None else float(self.data.xpos[self.bottle, 2] - self.z_rest)

    def bottle_status(self):
        return {"cap_turn_deg": round(math.degrees(self.cap_turn()), 1), "cap_turn_max_deg": round(math.degrees(self.turn_max), 1),
                "bottle_spin_deg": round(math.degrees(self.bottle_spin()), 1), "upright": self.upright(),
                "bottle_lift_cm": round(100.0 * self.lift(), 1),
                "cap_held_left": self.hand_body_contact(self.cap, sides=("left",)), "cap_held_right": self.hand_body_contact(self.cap, sides=("right",)),
                "bottle_held_left": self.hand_body_contact(self.bottle, sides=("left",)), "bottle_held_right": self.hand_body_contact(self.bottle, sides=("right",)),
                "opened": self.success()}

    # ---------------- scoring ----------------
    def _on_step(self):
        self.turn_max = max(self.turn_max, self.cap_turn())

    def object_pos(self):
        """Centre of the bottle body in the task frame."""
        return self.data.xpos[self.bottle] + self.data.xmat[self.bottle].reshape(3, 3) @ np.array([0, 0, BODY_HALF]) - FRAME_ORIGIN

    def success(self):
        return bool(self.cap_turn() >= TURN_GOAL and self.upright())

    def metrics(self):
        return {"object_pos": self.object_pos().round(4).tolist(), **self.bottle_status(), "success": self.success(), "steps": self.step_count}

    def state_text(self, state=None, approver_msgs=()):
        s = self.bottle_status()
        held = (f"cap touched by left hand={s['cap_held_left']} right hand={s['cap_held_right']}; "
                f"bottle touched by left hand={s['bottle_held_left']} right hand={s['bottle_held_right']}")
        status = "OPENED" if s["opened"] else f"{max(0.0, 360.0 - s['cap_turn_deg']):.0f} degrees still to go"
        return super().state_text(state, approver_msgs) + (
            f"\nstate[bottle]: cap turned {s['cap_turn_deg']:.0f} degrees counterclockwise relative to the bottle (goal 360); "
            f"bottle turned {s['bottle_spin_deg']:.0f} degrees about its axis since the start, "
            f"{'upright' if s['upright'] else 'TIPPED OVER'}, {s['bottle_lift_cm']:.1f} cm above the table; {held}; {status}.")
