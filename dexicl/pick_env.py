"""Pick-up task on the DexJoCo-X bimanual Panda + Sharpa Wave scene with the microwave and hot dog removed.

An upright can (same cylinder as the xArm7 can task: radius 2.6 cm, height 10 cm, 100 g) stands on the bare table in
front of the assigned hand. Success: at the end of the trial the can is held at least LIFT_CLEARANCE above the table top
(bottom face clearance) while touching the assigned hand. Same task frame, executor, cameras and observation text as the
microwave task (dexicl.mw_env.RigEnv); see docs/PICK.md.
"""
import math
import xml.etree.ElementTree as ET
import numpy as np

from . import actions as A
from .mw_env import (RigEnv, TASK_XML, ROOT, FRAME_ORIGIN, TABLE_DH, IMG, patch_rig,
                     CONTROL_DT, SUBSTEPS, FINGER_PER_STEP, PHYSICS_DT, composite, eef_to_pose, pose_to_eef)   # re-exported for modules that look them up on the env's module

PICK_XML = ROOT / "data" / "dexjoco" / "pick_sharpa.xml"
OBJECT_RADIUS = 0.026
OBJECT_HEIGHT = 0.10
OBJECT_HALF_H = OBJECT_HEIGHT / 2
OBJECT_MASS = 0.10
# Spawn region in the task frame: the middle of the table between the two arms (clearly visible in front_cam, within reach
# of both hands: 0.77-0.81 m from either base), random yaw.
SPAWN_X = (0.62, 0.78)
SPAWN_Y = (-0.08, 0.08)
LIFT_CLEARANCE = 0.10     # m between the can's bottom face and the table top at the end of the trial
INSTRUCTION_FMT = ("Pick up the red can standing in the middle of the table with your {side} hand and hold it at least 10 cm "
                   "above the table top. Use your {side} arm and hand only; keep the other arm where it is.")


def sample_layout(seed, side):
    rng = np.random.default_rng(int(seed))
    dh = float(rng.uniform(*TABLE_DH))
    x = float(rng.uniform(*SPAWN_X))
    y = float(rng.uniform(*SPAWN_Y))
    yaw = float(rng.uniform(-180.0, 180.0))
    return {"table_dh": dh, "object_xy": [x, y], "object_yaw_deg": yaw}


def _prune_assets(root):
    """Drop meshes, materials and textures that nothing references any more (the microwave assets are the bulk of the file)."""
    used_mesh = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    used_mat = {g.get("material") for g in root.iter("geom") if g.get("material")}
    asset = root.find("asset")
    for el in list(asset):
        if el.tag == "mesh" and el.get("name") not in used_mesh:
            asset.remove(el)
        elif el.tag == "material" and el.get("name") not in used_mat:
            asset.remove(el)
    used_tex = {m.get("texture") for m in asset.iter("material") if m.get("texture")}
    for el in list(asset):
        if el.tag == "texture" and el.get("name") not in used_tex:
            asset.remove(el)


def pick_xml():
    """DexJoCo microwave scene with the rig patches, the microwave and hot dog removed, and the can added. Cached under data/."""
    tree = ET.parse(TASK_XML); root = tree.getroot()
    patch_rig(root)
    wb = root.find("worldbody")
    for child in list(wb):
        if child.tag != "body":
            continue
        names = {b.get("name") for b in child.iter("body")}
        if "hot_dog" in names or "microwave_object" in names:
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
    obj = ET.SubElement(wb, "body", {"name": "object", "pos": "-0.3 -0.3 1.0"})
    ET.SubElement(obj, "freejoint", {"name": "object_free"})
    ET.SubElement(obj, "geom", {"name": "object_geom", "type": "cylinder", "size": f"{OBJECT_RADIUS} {OBJECT_HALF_H}",
                                "rgba": "0.85 0.12 0.08 1", "mass": str(OBJECT_MASS), "friction": "1.0 0.01 0.0001",
                                "condim": "4", "solref": "0.005 1"})
    ET.SubElement(obj, "geom", {"name": "object_stripe", "type": "cylinder", "size": f"{OBJECT_RADIUS + 0.0003} 0.006",
                                "pos": "0 0 0.03", "rgba": "1 1 1 1", "contype": "0", "conaffinity": "0", "mass": "0"})
    _prune_assets(root)
    PICK_XML.parent.mkdir(parents=True, exist_ok=True)
    tree.write(PICK_XML)
    return PICK_XML


class PickEnv(RigEnv):
    SIDE_LABEL = "right"
    INSTRUCTION = INSTRUCTION_FMT.format(side="right")

    def __init__(self, render=True, img_size=IMG):
        super().__init__(pick_xml(), render, img_size)
        m = self.model
        self.obj_body = m.body("object").id
        self.obj_qadr = m.jnt_qposadr[m.joint("object_free").id]
        self.max_clearance = 0.0

    # ---------------- reset ----------------
    def _place_objects(self, lay):
        d = self.data
        x, y = lay["object_xy"]
        yaw = math.radians(lay["object_yaw_deg"])
        a = self.obj_qadr
        d.qpos[a:a + 3] = [FRAME_ORIGIN[0] + x, FRAME_ORIGIN[1] + y, FRAME_ORIGIN[2] + self.table_top_z() + OBJECT_HALF_H + 0.001]
        d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def reset(self, seed=0, side="right", layout=None):
        assert side in A.SIDES, side
        self.side = side
        self.instruction = INSTRUCTION_FMT.format(side=side)
        self.max_clearance = 0.0
        lay = layout or sample_layout(seed, side)
        self.object_init = (lay["object_xy"][0], lay["object_xy"][1], lay["object_yaw_deg"], lay["table_dh"])
        return self._reset_rig(lay)

    def _on_step(self):
        self.max_clearance = max(self.max_clearance, self.clearance())

    # ---------------- scoring ----------------
    def object_pos(self):
        """Can centre in the task frame."""
        return self.data.xpos[self.obj_body] - FRAME_ORIGIN

    def clearance(self):
        """Height of the can's lowest point above the table top (negative if it fell off the table)."""
        R = self.data.xmat[self.obj_body].reshape(3, 3)
        axis_z = abs(R[2, 2])
        half_extent = OBJECT_HALF_H * axis_z + OBJECT_RADIUS * math.sqrt(max(0.0, 1.0 - axis_z ** 2))
        return float(self.object_pos()[2] - half_extent - self.table_top_z())

    def upright(self):
        return bool(self.data.xmat[self.obj_body].reshape(3, 3)[2, 2] > 0.8)

    def held(self):
        return self.hand_body_contact(self.obj_body, sides=(self.side,))

    def success(self):
        return bool(self.clearance() >= LIFT_CLEARANCE and self.held())

    def metrics(self):
        p = self.object_pos()
        return {"object_pos": p.round(4).tolist(), "object_height": float(p[2]), "clearance": round(self.clearance(), 4),
                "max_clearance": round(self.max_clearance, 4), "upright": self.upright(), "held": self.held(),
                "success": self.success(), "steps": self.step_count}
