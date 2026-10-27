"""Peg-in-tray assembly on the DexJoCo bimanual Panda + Sharpa Wave scene (DexJoCo's `bimanual_assembly`).

DexJoCo's task: "Grasp the tray with the left hand and the peg with the right hand, then insert the peg into the hole."
Objects (IndustReal, from the official DexJoCo repository, github.com/brave-eai/dexjoco): a round 8 mm peg scaled x4.5
(3.6 cm diameter, 22.5 cm long: a 13.5 cm round section and a 9 cm square section) lying on the table in front of the right
arm, and a loose square tray (18 x 18 cm base) with a raised square socket (4 cm opening, 11 cm walls) in front of the left
arm. Success (DexJoCo's rule, ported): the peg's round section touches the socket's bottom plate for INSERT_STEPS consecutive
control steps. The official scene uses Allegro hands; here the objects are added to the Sharpa Wave microwave scene with
the microwave and hot dog removed (the same surgery as dexicl.pick_env), so rig, task frame, executor, cameras and
observation text are those of the other DexJoCo tasks (dexicl.mw_env.RigEnv). DEXICL_ASSEMBLY_RULE selects the instruction:
"free" (default) names no hand, "dexjoco" is DexJoCo's sentence. See docs/ASSEMBLY.md.
"""
import math, os
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

from . import actions as A
from .mw_env import (RigEnv, TASK_XML, ROOT, FRAME_ORIGIN, TABLE_DH, IMG, patch_rig, composite,
                     CONTROL_DT, SUBSTEPS, FINGER_PER_STEP, PHYSICS_DT, eef_to_pose, pose_to_eef)   # re-exported like pick_env
from .pick_env import _prune_assets

ASSET_DIR = ROOT / "data" / "dexjoco" / "industreal"          # peg/tray XMLs + meshes copied from the official DexJoCo repo
ASSEMBLY_XML = ROOT / "data" / "dexjoco" / "assembly_sharpa.xml"
PEG, TRAY = "industreal_round_peg_8mm", "industreal_tray_insert_round_peg_8mm"
RULE = os.environ.get("DEXICL_ASSEMBLY_RULE", "free")
assert RULE in ("free", "dexjoco"), RULE
# DexJoCo samples the peg's world xy in [-0.30, -0.25] x [-0.25, -0.20] and the tray's in [-0.30, -0.20] x [0.15, 0.25]
# (task-frame x 0.75-0.80 and 0.75-0.85). As for the tablet task both are kept 5 cm nearer the rail (task x 0.70-0.80) to
# stay within the reach of the Panda IK; yaw ranges are DexJoCo's. Note that DexJoCo's assembly arena mounts the arm bases
# at world x = -0.80, 25 cm nearer the objects than this Sharpa scene's rail at x = -1.05, so even after the shift the
# objects are 15-25 cm farther from the arms than in DexJoCo: this instance of the task is geometrically harder, not easier.
PEG_XY = (np.array([-0.35, -0.25]), np.array([-0.30, -0.20]))
TRAY_XY = (np.array([-0.35, 0.15]), np.array([-0.25, 0.25]))
PEG_YAW_DEG, TRAY_YAW_DEG = (-10.0, 10.0), (-20.0, 20.0)
INSERT_STEPS = 6                    # consecutive 0.1 s control steps with peg-bottom contact = DexJoCo's 30 steps of 0.02 s
PEG_ROUND_END = np.array([0.0, 0.0, 0.0135])      # peg frame: bottom of the round section (the end that goes into the socket)
PEG_SQUARE_END = np.array([0.0, 0.0, 0.2385])
SOCKET_BOTTOM = np.array([0.0, 0.0, 0.0155])      # tray frame: top face of the bottom plate (centre 0.0145, half-height 0.001)
PEG_CENTRE = np.array([0.0, 0.0, 0.126])          # peg frame: middle of the 0.0135..0.2385 collision extent
SOCKET_TOP_Z, SOCKET_HALF = 0.126, 0.02025        # tray frame: wall top height and half-width of the opening
INSTRUCTION_FREE = ("Insert the peg into the tray's square socket: pick up the peg, bring its round end into the socket's opening "
                    "and push it down until it rests on the bottom. The tray is loose on the table, so steady it with the other "
                    "hand while inserting.")
INSTRUCTION_DEXJOCO = "Grasp the tray with the left hand and the peg with the right hand, then insert the peg into the hole."
SIDE_LABEL = "bimanual"


def sample_layout(seed):
    """Table height, peg and tray poses, drawn like DexJoCo's reset (np.random seeded with the scene seed)."""
    np.random.seed(int(seed))
    dh = float(np.random.uniform(*TABLE_DH))
    peg_xy = np.random.uniform(PEG_XY[0], PEG_XY[1]); peg_yaw = float(np.random.uniform(*PEG_YAW_DEG))
    tray_xy = np.random.uniform(TRAY_XY[0], TRAY_XY[1]); tray_yaw = float(np.random.uniform(*TRAY_YAW_DEG))
    return {"table_dh": dh, "peg_xy": [float(peg_xy[0]), float(peg_xy[1])], "peg_yaw_deg": peg_yaw,
            "tray_xy": [float(tray_xy[0]), float(tray_xy[1])], "tray_yaw_deg": tray_yaw}


def assembly_xml():
    """Sharpa microwave scene with the rig patches, the microwave and hot dog removed, and DexJoCo's peg and tray added
    (assets with absolute mesh paths; DexJoCo's noslip solver settings for the tight insertion). Cached under data/."""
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
    asset = root.find("asset")
    for name in (PEG, TRAY):
        obj = ET.parse(ASSET_DIR / f"{name}.xml").getroot()
        for el in obj.find("asset"):
            if el.tag == "mesh":
                el.set("file", str(ASSET_DIR / "industreal_pegs" / os.path.basename(el.get("file"))))
            asset.append(el)
        for b in obj.find("worldbody"):
            wb.append(b)
    opt = root.find("option")
    opt.set("noslip_iterations", "5"); opt.set("noslip_tolerance", "0")
    _prune_assets(root)
    ASSEMBLY_XML.parent.mkdir(parents=True, exist_ok=True)
    tree.write(ASSEMBLY_XML)
    return ASSEMBLY_XML


def _yaw_quat(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)])


class AssemblyEnv(RigEnv):
    SIDE_LABEL = SIDE_LABEL
    INSTRUCTION = INSTRUCTION_DEXJOCO if RULE == "dexjoco" else INSTRUCTION_FREE

    def __init__(self, render=True, img_size=IMG):
        super().__init__(assembly_xml(), render, img_size)
        m = self.model
        self.peg, self.tray = m.body(PEG).id, m.body(TRAY).id
        self.peg_qadr = m.jnt_qposadr[m.joint(f"{PEG}_joint").id]
        self.tray_qadr = m.jnt_qposadr[m.joint(f"{TRAY}_joint").id]
        self.peg_pos0, self.peg_quat0 = m.body_pos[self.peg].copy(), m.body_quat[self.peg].copy()
        self.tray_pos0, self.tray_quat0 = m.body_pos[self.tray].copy(), m.body_quat[self.tray].copy()
        self.peg_geom = m.geom(f"{PEG}_collision").id
        self.bottom_geom = m.geom(f"{TRAY}_bottom_contact").id
        self.insert_count = 0
        self.insert_max = 0
        self.tray_z_rest = None

    # ---------------- reset ----------------
    def _place_objects(self, lay):
        m, d = self.model, self.data
        dh = lay["table_dh"]
        q = np.zeros(4)
        a = self.peg_qadr
        d.qpos[a:a + 3] = [lay["peg_xy"][0], lay["peg_xy"][1], self.peg_pos0[2] + dh]
        mujoco.mju_mulQuat(q, _yaw_quat(lay["peg_yaw_deg"]), self.peg_quat0); d.qpos[a + 3:a + 7] = q
        a = self.tray_qadr
        d.qpos[a:a + 3] = [lay["tray_xy"][0], lay["tray_xy"][1], self.tray_pos0[2] + dh]
        mujoco.mju_mulQuat(q, _yaw_quat(lay["tray_yaw_deg"]), self.tray_quat0); d.qpos[a + 3:a + 7] = q

    def reset(self, seed=0, side=SIDE_LABEL, layout=None):
        self.side = SIDE_LABEL
        lay = layout or sample_layout(seed)
        self.object_init = (lay["peg_xy"][0], lay["peg_xy"][1], lay["peg_yaw_deg"], lay["tray_xy"][0], lay["tray_xy"][1], lay["tray_yaw_deg"], lay["table_dh"])
        self.insert_count = 0
        self.insert_max = 0
        self.tray_z_rest = None
        obs = self._reset_rig(lay)
        self.tray_z_rest = float(self.data.xpos[self.tray, 2])
        return self.observe()

    # ---------------- geometry ----------------
    def _peg_point(self, local):
        return self.data.xpos[self.peg] + self.data.xmat[self.peg].reshape(3, 3) @ local

    def peg_end_in_tray_frame(self):
        """Peg round end expressed in the tray's frame (socket axis = +z, opening centred at x = y = 0)."""
        R = self.data.xmat[self.tray].reshape(3, 3)
        return R.T @ (self._peg_point(PEG_ROUND_END) - self.data.xpos[self.tray])

    def peg_end_to_socket_bottom(self):
        return float(np.linalg.norm(self.peg_end_in_tray_frame() - SOCKET_BOTTOM))

    def peg_in_socket(self):
        p = self.peg_end_in_tray_frame()
        return bool(abs(p[0]) <= SOCKET_HALF and abs(p[1]) <= SOCKET_HALF and SOCKET_BOTTOM[2] - 0.005 <= p[2] <= SOCKET_TOP_Z)

    def peg_upright(self):
        """Cosine between the peg's axis (round end -> square end) and the tray's socket axis."""
        axis = self._peg_point(PEG_SQUARE_END) - self._peg_point(PEG_ROUND_END)
        return float(np.dot(axis / np.linalg.norm(axis), self.data.xmat[self.tray].reshape(3, 3)[:, 2]))

    def bottom_contact(self):
        d = self.data
        return any(((c.geom1 == self.peg_geom and c.geom2 == self.bottom_geom) or (c.geom2 == self.peg_geom and c.geom1 == self.bottom_geom))
                   for c in d.contact[:d.ncon])

    def tray_lift(self):
        return 0.0 if self.tray_z_rest is None else float(self.data.xpos[self.tray, 2] - self.tray_z_rest)

    # ---------------- scoring ----------------
    def _on_step(self):
        self.insert_count = self.insert_count + 1 if self.bottom_contact() else 0
        self.insert_max = max(self.insert_max, self.insert_count)

    def object_pos(self):
        """Peg centre in the task frame (the body origin is the round end; the geometry is centred 12.6 cm along the axis)."""
        return self._peg_point(PEG_CENTRE) - FRAME_ORIGIN

    def assembly_status(self):
        return {"peg_end_to_socket_bottom_cm": round(100.0 * self.peg_end_to_socket_bottom(), 1), "peg_in_socket": self.peg_in_socket(),
                "peg_axis_cos": round(self.peg_upright(), 3), "bottomed": self.bottom_contact(),
                "peg_held_left": self.hand_body_contact(self.peg, sides=("left",)), "peg_held_right": self.hand_body_contact(self.peg, sides=("right",)),
                "tray_held_left": self.hand_body_contact(self.tray, sides=("left",)), "tray_held_right": self.hand_body_contact(self.tray, sides=("right",)),
                "tray_lift_cm": round(100.0 * self.tray_lift(), 1), "inserted": self.success()}

    def success(self):
        return bool(self.insert_count >= INSERT_STEPS)

    def metrics(self):
        return {"object_pos": self.object_pos().round(4).tolist(), "tray_pos": (self.data.xpos[self.tray] - FRAME_ORIGIN).round(4).tolist(),
                **self.assembly_status(), "insert_max_steps": int(self.insert_max), "success": self.success(), "steps": self.step_count, "rule": RULE}

    def state_text(self, state=None, approver_msgs=()):
        s = self.assembly_status()
        held = (f"peg touched by left hand={s['peg_held_left']} right hand={s['peg_held_right']}; "
                f"tray touched by left hand={s['tray_held_left']} right hand={s['tray_held_right']}, tray {s['tray_lift_cm']:.1f} cm above its rest height")
        where = (f"peg round end {s['peg_end_to_socket_bottom_cm']:.1f} cm from the socket bottom, "
                 + ("INSIDE the socket" if s["peg_in_socket"] else "outside the socket") + f", peg axis vs socket axis cos={s['peg_axis_cos']:.2f}")
        status = "INSERTED (resting on the socket bottom)" if s["inserted"] else ("touching the socket bottom" if s["bottomed"] else "not inserted")
        return super().state_text(state, approver_msgs) + f"\nstate[assembly]: {where}; {held}; {status}."
