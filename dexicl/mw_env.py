"""Tasks on the DexJoCo-X bimanual scene: two Franka Panda arms with Sharpa Wave hands on a table.

`RigEnv` holds everything that is common to the tasks built on this scene (model loading, Cartesian grasp-point targets
through mink IK onto stiff joint-position actuators, finger joint targets, the speed-limited executor, cameras and the
observation text), exactly like dexicl.env for the can task. `MicrowaveEnv` adds the RoboCasa microwave and hot dog of
benchmark7_v3_bimanual_microwave_cook (see docs/MICROWAVE.md); `dexicl.pick_env.PickEnv` adds an upright can on the
bare table (see docs/PICK.md). Human teleop episodes replay to success through this executor.
"""
import json, math, os, random
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import mink
from PIL import Image, ImageDraw

from . import actions as A
from .env import rotz, roty, rotx, _fmt

ROOT = Path(__file__).resolve().parents[1]
DEXJOCO = ROOT / "third_party" / "DexJoCo-X-public"
XML_DIR = DEXJOCO / "simulator" / "dexjoco" / "sim" / "envs" / "xmls"
TASK_XML = XML_DIR / "benchmark7_v3_bimanual_microwave_cook_sharpa_wave.xml"
TASK_JSON = TASK_XML.with_suffix(".json")
EPISODES = ROOT / "data" / "dexjoco" / "bimanual_microwave_cook" / "sharpa_wave"
PATCHED_XML = ROOT / "data" / "dexjoco" / "mw_sharpa_patched.xml"

# Shared task frame for both hands: x forward from the arm rail, y left, z up with 0 at arm-base height
# (the table top then sits at z = 0.00..0.05 depending on the per-trial table height).
FRAME_ORIGIN = np.array([-1.05, 0.0, 0.924])
BASE_Y = {"left": 0.40, "right": -0.32}            # arm base y in the task frame (the DexJoCo rail is asymmetric)
# Hand orientation at the Panda home pose: palm down, fingers forward. Columns = world images of hand x, y, z.
R0 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
GRASP_SITE_LOCAL = np.array([0.05, 0.0, 0.09])     # same grasp point as the can task (hand_C_MC frame)
# In-hand camera (hand_C_MC frame): 9 cm out from the palm, 5 cm behind the wrist, looking along the fingers at the grasp region.
HAND_CAM = {"pos": [0.09, 0.0, -0.05], "look_at": [0.035, 0.0, 0.12], "up": [1.0, 0.0, 0.0], "fovy": 95}


def camera_xyaxes(pos, look_at, up):
    """MuJoCo camera xyaxes (image right, image up) for a camera at `pos` looking at `look_at`."""
    pos, look_at, up = (np.asarray(v, float) for v in (pos, look_at, up))
    d = look_at - pos; d /= np.linalg.norm(d)
    z = -d
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.r_[x, y].tolist()
PANDA_HOME = np.array((0, -0.785, 0, -2.35, 0, 1.57, math.pi / 4))
KP = (18000, 18000, 18000, 18000, 14000, 14000, 14000)   # 4x menagerie Panda stiffness, half damping: 4 mm tracking at 0.3 m/s
KV = (225, 225, 225, 225, 175, 175, 175)
FORCE = (87, 87, 87, 87, 12, 12, 12)
FEEDFWD = 0.03            # s of velocity lead on the joint targets
HOT_DOG_XY = (np.array([-0.35, -0.3]), np.array([-0.25, -0.4]))   # DexJoCo _SAMPLING_BOUNDS (low, high)
HOT_DOG_YAW_DEG = (-20.0, 20.0)
TABLE_DH = (0.0, 0.05)

CONTROL_DT = 0.1
IK_DT = 0.05
PHYSICS_DT = 0.002
SUB_IK = int(round(CONTROL_DT / IK_DT))
SUBSTEPS = int(round(IK_DT / PHYSICS_DT))
MAX_POS_DELTA = 0.25
MAX_ROT_DELTA = 1.0
POS_PER_STEP = 0.02       # m per 0.1 s step (0.2 m/s), close to the human teleop speed
ROT_PER_STEP = 0.15
FINGER_PER_STEP = 0.4
MIN_STEPS, MAX_STEPS_PER_CALL = 2, 30
SETTLE_STEPS = 2
MAX_STEPS = 1500
CAMERAS = ("front_cam", "left_cam", "right_cam")
CAM_NAMES = {"front_cam": "back", "left_cam": "handcam_rgb_left", "right_cam": "handcam_rgb_right"}
IMG = 256
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
INSTRUCTION = "Put the hot dog in the microwave, close the door, and press the START button."
MW_GOAL = os.environ.get("DEXICL_MW_GOAL", "full")          # "full" (DexJoCo task) or "open" (just open the door)
OPEN_ANGLE = math.radians(60.0)                               # door joint range is [-1.6, 0]; open = swung >= 60 deg toward the robot
if MW_GOAL == "open":
    INSTRUCTION = "Open the microwave door fully: pull it open by its handle until it has swung at least 60 degrees toward you."
SIDE_LABEL = "bimanual"


def sample_layout(seed):
    """DexJoCo's reset randomisation, draw for draw (np.random seeded with the scene seed)."""
    np.random.seed(int(seed)); random.seed(int(seed))
    dh = float(np.random.uniform(*TABLE_DH))
    yaw = float(np.random.uniform(*HOT_DOG_YAW_DEG))
    xy = np.random.uniform(HOT_DOG_XY[0], HOT_DOG_XY[1])
    return {"table_dh": dh, "hot_dog_yaw_deg": yaw, "hot_dog_xy": [float(xy[0]), float(xy[1])]}


def patch_rig(root):
    """Rig patches shared by every task on this scene: (a) Panda torque actuators replaced by stiff position actuators,
    (b) a grasp site per hand, (c) absolute asset dirs, (d) implicitfast integration. Modifies the tree in place."""
    act = root.find("actuator")
    for a in list(act):
        n = a.get("name") or ""
        if n.startswith("actuator") and a.get("joint", "").startswith("joint"):
            i = int(n[len("actuator")]) - 1
            act.remove(a)
            act.append(ET.Element("position", {"name": n, "joint": a.get("joint"), "kp": str(KP[i]), "kv": str(KV[i]),
                                               "forcerange": f"-{FORCE[i]} {FORCE[i]}"}))
    # in-hand camera: in the hand_C_MC frame (+x palm normal, +z fingers, +y thumb side for the right hand), placed in front of
    # the palm and behind the wrist, looking along the fingers at the grasp region so the fingertips and a held object are in view.
    # DEXICL_HAND_CAM=original keeps the DexJoCo wrist cameras (the setup of the first microwave experiments).
    inhand = os.environ.get("DEXICL_HAND_CAM", "inhand") != "original"
    if inhand:
        for body in root.iter("body"):
            for cam in list(body.findall("camera")):
                if (cam.get("name") or "").startswith("handcam_rgb_"):
                    body.remove(cam)
    for body in root.iter("body"):
        n = body.get("name") or ""
        for s in A.SIDES:
            if n == f"benchhand_{s}_native_{s}_hand_C_MC":
                body.append(ET.Element("site", {"name": f"grasp_site_{s}", "pos": " ".join(map(str, GRASP_SITE_LOCAL)),
                                                "size": "0.006", "rgba": "1 1 0 0", "group": "5"}))
                if not inhand:
                    continue
                mirror = np.array([1.0, -1.0, 1.0]) if s == "left" else np.array([1.0, 1.0, 1.0])
                pos = np.array(HAND_CAM["pos"]) * mirror
                body.append(ET.Element("camera", {"name": f"handcam_rgb_{s}", "pos": " ".join(f"{v:.4f}" for v in pos),
                                                  "xyaxes": " ".join(f"{v:.5f}" for v in camera_xyaxes(pos, np.array(HAND_CAM["look_at"]) * mirror, np.array(HAND_CAM["up"]) * mirror)),
                                                  "fovy": str(HAND_CAM["fovy"])}))
    comp = root.find("compiler"); comp.set("meshdir", str(XML_DIR)); comp.set("texturedir", str(XML_DIR))
    root.find("option").set("integrator", "implicitfast")   # explicit Euler chatters on the stiff wrist actuators


def patched_xml():
    """DexJoCo microwave task XML with the rig patches and a visible pad on the START button. Cached next to the episode data."""
    tree = ET.parse(TASK_XML); root = tree.getroot()
    patch_rig(root)
    for body in root.iter("body"):
        if (body.get("name") or "") == "microwave_object":
            for g in body.findall("geom"):
                if g.get("name") == "start_button":
                    pad = ET.Element("geom", {"name": "start_button_pad", "type": "box", "size": "0.002 0.028 0.022",
                                              "pos": "0.267 -0.228 -0.072", "rgba": "0.1 0.85 0.1 1", "contype": "0",
                                              "conaffinity": "0", "group": "1"})
                    body.append(pad)
    PATCHED_XML.parent.mkdir(parents=True, exist_ok=True)
    tree.write(PATCHED_XML)
    return PATCHED_XML


_DIR_NAMES = ((0, 1, "forward (+x)"), (0, -1, "back (-x)"), (1, 1, "left (+y)"), (1, -1, "right (-y)"), (2, 1, "up (+z)"),
              (2, -1, "down (-z)"))


def _dir_words(v):
    """A unit vector as task-frame words: the dominant direction, plus the second one when it is substantial."""
    ranked = sorted(_DIR_NAMES, key=lambda n: -n[1] * v[n[0]])
    (a0, s0, w0), (a1, s1, w1) = ranked[0], ranked[1]
    second = s1 * v[a1]
    if second > 0.6:
        return f"between {w0} and {w1}"
    return w0 + (f" tilted {w1.split()[0]}" if second > 0.3 else "")


def eef_to_pose(eef):
    x, y, z, yaw, pitch, roll = eef
    return FRAME_ORIGIN + np.array([x, y, z]), rotz(yaw) @ roty(pitch) @ rotx(-roll) @ R0


def pose_to_eef(p, R):
    rel = p - FRAME_ORIGIN
    Rr = R @ R0.T
    yaw = math.atan2(Rr[1, 0], Rr[0, 0])
    pitch = math.asin(max(-1.0, min(1.0, -Rr[2, 0])))
    rollx = math.atan2(Rr[2, 1], Rr[2, 2])
    return np.array([rel[0], rel[1], rel[2], yaw, pitch, -rollx])


class RigEnv:
    """Bimanual Panda + Sharpa Wave rig on the DexJoCo table. Subclasses define the objects, layout and scoring."""
    SIDE_LABEL = SIDE_LABEL
    INSTRUCTION = INSTRUCTION

    def __init__(self, xml_path, render=True, img_size=IMG):
        self.model = m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = d = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, img_size, img_size) if render else None
        self.img_size = img_size
        c = json.loads(TASK_JSON.read_text())
        self.arm_jnt = {s: [m.joint(f"joint{i+1}_{s}").id for i in range(7)] for s in A.SIDES}
        self.arm_qadr = {s: [m.jnt_qposadr[j] for j in self.arm_jnt[s]] for s in A.SIDES}
        self.arm_dofs = {s: [m.jnt_dofadr[j] for j in self.arm_jnt[s]] for s in A.SIDES}
        self.arm_act = {s: [m.actuator(f"actuator{i+1}_{s}").id for i in range(7)] for s in A.SIDES}
        self.hand_jnt = {s: [m.joint(n).id for n in c["sides"][s]["joint_names"]] for s in A.SIDES}
        self.hand_qadr = {s: [m.jnt_qposadr[j] for j in self.hand_jnt[s]] for s in A.SIDES}
        self.hand_act = {s: [m.actuator(n).id for n in c["sides"][s]["actuator_names"]] for s in A.SIDES}
        assert all(m.joint(j).name.endswith(n) for s in A.SIDES for j, n in zip(self.hand_jnt[s], A.HAND_JOINTS))
        self.grasp_site = {s: m.site(f"grasp_site_{s}").id for s in A.SIDES}
        self.flange_site = {s: m.site(f"attachment_site_{s}").id for s in A.SIDES}
        self.hand_body = {s: m.body(f"benchhand_{s}_native_{s}_hand_C_MC").id for s in A.SIDES}
        self.fingertip_geoms = {s: {f: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"benchhand_{s}_native_{s}_{f}_DP").id
                                        and (m.geom_contype[g] or m.geom_conaffinity[g])] for f in FINGERS} for s in A.SIDES}
        self.hand_geoms = {s: {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(f"benchhand_{s}_")} for s in A.SIDES}
        self.table = m.body("table").id
        self.z0 = {"table": float(m.body_pos[self.table, 2])}
        self.geom_pos0, self.geom_size0 = m.geom_pos.copy(), m.geom_size.copy()
        # IK over the arm joints only
        self.ik = mink.Configuration(m)
        self.frame_tasks = {s: mink.FrameTask(f"grasp_site_{s}", "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-3) for s in A.SIDES}
        cost = np.zeros(m.nv)
        for s in A.SIDES:
            cost[self.arm_dofs[s]] = 1e-3
        self.posture = mink.PostureTask(m, cost=cost)
        all_arm = set(self.arm_dofs["left"] + self.arm_dofs["right"])
        self.freeze = mink.DofFreezingTask(m, [i for i in range(m.nv) if i not in all_arm])
        self.limits = [mink.ConfigurationLimit(m)]
        self.cmd = None
        self.q_cmd = {s: PANDA_HOME.copy() for s in A.SIDES}
        self.step_count = 0
        self.side = self.SIDE_LABEL
        self.instruction = self.INSTRUCTION
        self.layout = None
        self.object_init = None
        self.frames_log = []

    # ---------------- reset ----------------
    def _set_table_height(self, dh):
        m = self.model
        m.body_pos[self.table, 2] = self.z0["table"] + dh
        for ln in ("table_leg_1", "table_leg_2", "table_leg_3", "table_leg_4"):
            g = m.geom(ln).id
            m.geom_pos[g, 2] = self.geom_pos0[g, 2] - 0.5 * dh
            m.geom_size[g, 1] = self.geom_size0[g, 1] + 0.5 * dh

    def table_top_z(self):
        """Height of the table surface in the task frame."""
        m = self.model
        g = m.geom("table_collision").id
        return float(m.body_pos[self.table, 2] + m.geom_pos[g, 2] + m.geom_size[g, 2] - FRAME_ORIGIN[2])

    def _place_objects(self, lay):
        """Subclass hook: write the objects' free-joint qpos for layout `lay` (called after mj_resetData)."""

    def _reset_rig(self, lay):
        """Reset the arms to the home pose with the objects placed by `_place_objects`, settle, and command the start pose."""
        m, d = self.model, self.data
        self.step_count = 0
        self.frames_log = []
        self.layout = lay
        self._set_table_height(lay["table_dh"])
        mujoco.mj_resetData(m, d)
        self._place_objects(lay)
        for s in A.SIDES:
            d.qpos[self.arm_qadr[s]] = PANDA_HOME
            d.ctrl[self.arm_act[s]] = PANDA_HOME
            d.ctrl[self.hand_act[s]] = 0.0
            self.q_cmd[s] = PANDA_HOME.copy()
        mujoco.mj_forward(m, d)
        for _ in range(SUBSTEPS * 10):   # settle 0.5 s
            mujoco.mj_step(m, d)
        self.ik.update(d.qpos.copy())
        self.posture.set_target(d.qpos.copy())
        cmd = np.zeros(A.N_DIMS)
        for s in A.SIDES:
            i0 = A.DIM_INDEX[f"{s}_x"]
            cmd[i0:i0 + 6] = self.eef_state(s)
            cmd[i0 + 3:i0 + 6] = 0.0          # start orientation defines yaw = pitch = roll = 0
        self.cmd = cmd
        return self.observe()

    def reset(self, seed=0, side=None, layout=None):
        raise NotImplementedError

    # ---------------- control ----------------
    def _solve_ik(self, eef_targets, iters=3):
        for s, eef in eef_targets.items():
            p, R = eef_to_pose(eef)
            self.frame_tasks[s].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
        tasks = list(self.frame_tasks.values()) + [self.posture]
        for _ in range(iters):
            v = mink.solve_ik(self.ik, tasks, IK_DT, solver="daqp", damping=1e-6, limits=self.limits, constraints=[self.freeze])
            self.ik.integrate_inplace(v, IK_DT)

    def _on_substep(self):
        """Subclass hook called after every physics step (e.g. latching a button press)."""

    def _apply_subframe(self, vec):
        """One 0.05 s IK sub-frame: solve IK for `vec`, ramp the arm joint targets over the physics substeps."""
        m, d = self.model, self.data
        parts = A.split_vec(vec)
        self._solve_ik({s: parts[s][0] for s in A.SIDES})
        q_new = {s: self.ik.q[self.arm_qadr[s]].copy() for s in A.SIDES}
        lo = {s: A.BOUNDS_LO[A.DIM_INDEX[f"{s}_thumb_CMC_FE"]:A.DIM_INDEX[f"{s}_thumb_CMC_FE"] + 22] for s in A.SIDES}
        hi = {s: A.BOUNDS_HI[A.DIM_INDEX[f"{s}_thumb_CMC_FE"]:A.DIM_INDEX[f"{s}_thumb_CMC_FE"] + 22] for s in A.SIDES}
        for i in range(SUBSTEPS):
            a = (i + 1) / SUBSTEPS
            for s in A.SIDES:
                d.ctrl[self.arm_act[s]] = (1 - a) * self.q_cmd[s] + a * q_new[s] + FEEDFWD * (q_new[s] - self.q_cmd[s]) / IK_DT
                d.ctrl[self.hand_act[s]] = np.clip(parts[s][1], lo[s], hi[s])
            mujoco.mj_step(m, d)
            self._on_substep()
        for s in A.SIDES:
            self.q_cmd[s] = q_new[s]

    def _step(self, start, target, k, n):
        for j in range(1, SUB_IK + 1):
            frac = (k - 1 + j / SUB_IK) / n
            self._apply_subframe(start + (target - start) * frac)
        self.step_count += 1
        self._on_step()

    def _on_step(self):
        """Subclass hook called after every 0.1 s control step (e.g. tracking the best height reached)."""

    def approve(self, target):
        msgs = []
        t = np.array(target, dtype=float).copy()
        if np.any(np.isnan(t)):
            raise ValueError("target contains NaN / missing dims")
        clipped = np.clip(t, A.BOUNDS_LO, A.BOUNDS_HI)
        n_oob = int(np.sum(np.abs(clipped - t) > 1e-9))
        if n_oob:
            msgs.append(f"{n_oob} dim(s) clamped to bounds")
        t = clipped
        for s in A.SIDES:
            i0 = A.DIM_INDEX[f"{s}_x"]
            dp = t[i0:i0 + 3] - self.cmd[i0:i0 + 3]
            n = np.linalg.norm(dp)
            if n > MAX_POS_DELTA:
                t[i0:i0 + 3] = self.cmd[i0:i0 + 3] + dp * (MAX_POS_DELTA / n)
                msgs.append(f"{s} position step clamped to {MAX_POS_DELTA:.2f} m (delta_clamped)")
            for k in range(3, 6):
                dr = t[i0 + k] - self.cmd[i0 + k]
                if abs(dr) > MAX_ROT_DELTA:
                    t[i0 + k] = self.cmd[i0 + k] + math.copysign(MAX_ROT_DELTA, dr)
                    msgs.append(f"{s} {A.EEF_DIMS[k]} step clamped to {MAX_ROT_DELTA:.1f} rad (delta_clamped)")
        return t, msgs

    def n_steps_for(self, target):
        n = MIN_STEPS
        for s in A.SIDES:
            i0 = A.DIM_INDEX[f"{s}_x"]
            n = max(n, math.ceil(np.linalg.norm(target[i0:i0 + 3] - self.cmd[i0:i0 + 3]) / POS_PER_STEP))
            n = max(n, math.ceil(np.max(np.abs(target[i0 + 3:i0 + 6] - self.cmd[i0 + 3:i0 + 6])) / ROT_PER_STEP))
            n = max(n, math.ceil(np.max(np.abs(target[i0 + 6:i0 + 28] - self.cmd[i0 + 6:i0 + 28])) / FINGER_PER_STEP))
        return int(min(n, MAX_STEPS_PER_CALL))

    def execute(self, target, record_frames=False, frame_cb=None):
        target, msgs = self.approve(target)
        n = self.n_steps_for(target)
        start = self.cmd.copy()
        for k in range(1, n + 1):
            self._step(start, target, k, n)
            if record_frames:
                self.frames_log.append(self.render("front_cam"))
            if frame_cb:
                frame_cb(self)
        for _ in range(SETTLE_STEPS):
            self._step(target, target, 1, 1)
            if record_frames:
                self.frames_log.append(self.render("front_cam"))
            if frame_cb:
                frame_cb(self)
        self.cmd = target
        return {"n_steps": n + SETTLE_STEPS, "approver": msgs, "step": self.step_count, "seconds": (n + SETTLE_STEPS) * CONTROL_DT}

    def settle(self, seconds=1.0):
        for _ in range(int(round(seconds / CONTROL_DT))):
            self._step(self.cmd, self.cmd, 1, 1)

    # ---------------- observation ----------------
    def render(self, cam):
        self.renderer.update_scene(self.data, camera=CAM_NAMES[cam])
        return self.renderer.render().copy()

    def eef_state(self, side):
        sid = self.grasp_site[side]
        return pose_to_eef(self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy())

    def hand_pose_words(self, side):
        """Where the palm, fingers and thumb point, in task-frame words, and the hand's distance from its commanded pose."""
        sid = self.grasp_site[side]
        R = self.data.site_xmat[sid].reshape(3, 3)
        thumb = R[:, 1] if side == "right" else -R[:, 1]       # hand frame: +x out of the palm, +z along the fingers
        txt = f"{side}: palm faces {_dir_words(R[:, 0])}, fingers point {_dir_words(R[:, 2])}, thumb points {_dir_words(thumb)}"
        if self.cmd is not None:
            i0 = A.DIM_INDEX[f"{side}_x"]
            pc, Rc = eef_to_pose(self.cmd[i0:i0 + 6])
            dp = float(np.linalg.norm(pc - self.data.site_xpos[sid])) * 100
            da = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rc.T @ R) - 1) / 2))))
            txt += (f"; {dp:.1f} cm and {da:.0f} deg from its commanded pose" + (" (NOT reached)" if dp > 3 or da > 15 else ""))
        return txt + ";"

    def fingertip_forces(self, side):
        m, d = self.model, self.data
        out = {f: 0.0 for f in FINGERS}
        f6 = np.zeros(6)
        own = self.hand_geoms[side]
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in own and c.geom2 in own:      # finger-on-finger contact is not "touching something"
                continue
            for f in FINGERS:
                gs = self.fingertip_geoms[side][f]
                if c.geom1 in gs or c.geom2 in gs:
                    mujoco.mj_contactForce(m, d, i, f6)
                    out[f] += abs(float(f6[0]))
        return out

    def state_dict(self):
        d = self.data
        st = {}
        for s in A.SIDES:
            st[f"{s}_arm_joint_pos"] = d.qpos[self.arm_qadr[s]].round(4).tolist()
            st[f"{s}_eef"] = self.eef_state(s).round(4).tolist()
            st[f"{s}_hand_joint_pos"] = d.qpos[self.hand_qadr[s]].round(3).tolist()
            st[f"{s}_arm_joint_eff"] = d.actuator_force[self.arm_act[s]].round(2).tolist()
            st[f"{s}_fingertip_force"] = {k: round(v, 2) for k, v in self.fingertip_forces(s).items()}
        st["step"] = self.step_count
        return st

    def state_text(self, state=None, approver_msgs=()):
        st = state or self.state_dict()
        lines = ["Current observation.", f"Instruction: {self.instruction}"]
        lines.append("state[arm_joint_pos]: left=" + _fmt(st["left_arm_joint_pos"]) + " right=" + _fmt(st["right_arm_joint_pos"]))
        eef = []
        for s in A.SIDES:
            eef += [f"{s}_{n}={v:.4f}" for n, v in zip(A.EEF_DIMS, st[f"{s}_eef"])]
        lines.append("state[eef_state]: " + " ".join(eef))
        if A.POSE_WORDS:
            lines.append("state[hand_pose]: " + " ".join(self.hand_pose_words(s) for s in A.SIDES))
        if A.FINGER_SPACE != "tips":               # fingertip mode reports fingertip positions instead (dexicl.fingertips.tips_text)
            for s in A.SIDES:
                lines.append(f"state[{s}_hand_joint_pos]: " + _fmt(st[f"{s}_hand_joint_pos"], 3))
        lines.append("state[arm_joint_eff]: left=" + _fmt(st["left_arm_joint_eff"], 2) + " right=" + _fmt(st["right_arm_joint_eff"], 2))
        for s in A.SIDES:
            lines.append(f"state[{s}_fingertip_force_N]: " + " ".join(f"{k}={v:.2f}" for k, v in st[f"{s}_fingertip_force"].items()))
        for msg in approver_msgs:
            lines.append(f"approver: {msg}.")
        return "\n".join(lines)

    def observe(self, approver_msgs=()):
        state = self.state_dict()
        images = {c: self.render(c) for c in CAMERAS} if self.renderer is not None else {}
        comp = composite(images, self.step_count) if images else None
        return {"state": state, "text": self.state_text(state, approver_msgs), "images": images, "composite": comp,
                "step": self.step_count, "object_pos": self.object_pos().round(4).tolist()}

    # ---------------- scoring ----------------
    def hand_body_contact(self, body_id, sides=A.SIDES):
        d = self.data
        bg = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == body_id}
        hand = set().union(*(self.hand_geoms[s] for s in sides))
        return any(((c.geom1 in bg and c.geom2 in hand) or (c.geom2 in bg and c.geom1 in hand)) for c in d.contact[:d.ncon])

    def object_pos(self):
        raise NotImplementedError

    def success(self):
        raise NotImplementedError

    def metrics(self):
        raise NotImplementedError


class MicrowaveEnv(RigEnv):
    def __init__(self, render=True, img_size=IMG):
        super().__init__(patched_xml(), render, img_size)
        m = self.model
        self.hot_dog = m.body("hot_dog").id
        self.hot_dog_qadr = m.jnt_qposadr[m.joint("hot_dog_free").id]
        self.microwave = m.body("microwave_object").id
        self.door_qadr = m.jnt_qposadr[m.joint("microjoint").id]
        self.start_geom = m.geom("start_button").id
        self.interior = {k: m.site(f"int_{k}").pos.copy() for k in ("p0", "px", "py", "pz")}
        self.z0.update({"hot_dog": float(m.body_pos[self.hot_dog, 2]), "microwave": float(m.body_pos[self.microwave, 2])})
        self.pressed = False

    # ---------------- reset ----------------
    def _place_objects(self, lay):
        m, d = self.model, self.data
        dh = lay["table_dh"]
        q0 = m.body("hot_dog").quat
        yaw = math.radians(lay["hot_dog_yaw_deg"])
        qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        q = np.zeros(4); mujoco.mju_mulQuat(q, qz, q0)
        a = self.hot_dog_qadr
        d.qpos[a:a + 3] = [lay["hot_dog_xy"][0], lay["hot_dog_xy"][1], self.z0["hot_dog"] + dh]
        d.qpos[a + 3:a + 7] = q

    def reset(self, seed=0, side=SIDE_LABEL, layout=None):
        self.side = SIDE_LABEL
        self.pressed = False
        self.door_max = 0.0
        lay = layout or sample_layout(seed)
        self.object_init = (lay["hot_dog_xy"][0], lay["hot_dog_xy"][1], lay["hot_dog_yaw_deg"], lay["table_dh"])
        self.model.body_pos[self.microwave, 2] = self.z0["microwave"] + lay["table_dh"]
        return self._reset_rig(lay)

    # ---------------- control ----------------
    def _check_press(self):
        """Latch the START press once it happens with the door closed and the hot dog inside (DexJoCo success rule)."""
        if self.pressed:
            return
        d = self.data
        if abs(self.door_angle()) < 1e-2 and self.hot_dog_inside() and any(
                (c.geom1 == self.start_geom or c.geom2 == self.start_geom) for c in d.contact[:d.ncon]):
            self.pressed = True

    def _on_substep(self):
        self._check_press()

    # ---------------- scoring ----------------
    def door_angle(self):
        return float(self.data.qpos[self.door_qadr])

    def hot_dog_inside(self, margin=0.01):
        d = self.data
        pl = d.xmat[self.microwave].reshape(3, 3).T @ (d.xpos[self.hot_dog] - d.xpos[self.microwave])
        p0, px, py, pz = (self.interior[k] for k in ("p0", "px", "py", "pz"))
        return bool((p0[0] - margin <= pl[0] <= px[0] + margin) and (p0[1] - margin <= pl[1] <= py[1] + margin)
                    and (p0[2] - margin <= pl[2] <= pz[2] + margin))

    def hand_hot_dog_contact(self):
        return self.hand_body_contact(self.hot_dog)

    def object_pos(self):
        return self.data.xpos[self.hot_dog].copy()

    def _on_step(self):
        self.door_max = max(getattr(self, "door_max", 0.0), -self.door_angle())

    def success(self):
        if MW_GOAL == "open":
            return bool(-self.door_angle() >= OPEN_ANGLE)
        return bool(self.pressed and abs(self.door_angle()) < 1e-2 and self.hot_dog_inside())

    def metrics(self):
        return {"object_pos": self.object_pos().round(4).tolist(), "door_angle": round(self.door_angle(), 4),
                "door_opened_max": round(float(getattr(self, "door_max", 0.0)), 4), "hot_dog_inside": self.hot_dog_inside(), "start_pressed": bool(self.pressed),
                "released": not self.hand_hot_dog_contact(), "success": self.success(), "steps": self.step_count, "goal": MW_GOAL}


LABEL_H = 14


def composite(images, step):
    tiles = []
    for cam in CAMERAS:
        arr = images[cam]
        h, w = arr.shape[:2]
        im = Image.new("RGB", (w, h + LABEL_H), (20, 20, 20))
        im.paste(Image.fromarray(arr), (0, LABEL_H))
        ImageDraw.Draw(im).text((3, 1), f"{cam} (step {step})", fill=(255, 255, 255))
        tiles.append(np.array(im))
    return np.concatenate(tiles, axis=1)
