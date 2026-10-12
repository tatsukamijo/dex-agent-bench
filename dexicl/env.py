"""Bimanual Panda + Sharpa Wave environment with Cartesian (IK) arm control and joint-position finger control."""
import math
import numpy as np
import mujoco
import mink
from PIL import Image, ImageDraw

from . import actions as A
from . import scene as SC
from .scene import (build_model, ARM_BASE, R0, TARGET_POS, TARGET_RADIUS, OBJECT_SPAWN, OBJECT_HALF_H, IMG)

CONTROL_DT = 0.1          # one "step" of the protocol
PHYSICS_DT = 0.002
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))
MAX_STEPS = 900
# Approver limits (per move_to call)
MAX_POS_DELTA = 0.25      # m, vector norm
MAX_ROT_DELTA = 1.0       # rad, per angle
# Interpolation speed: per 0.1 s step
POS_PER_STEP = 0.04
ROT_PER_STEP = 0.25
FINGER_PER_STEP = 0.5
MIN_STEPS, MAX_STEPS_PER_CALL = 2, 8
SETTLE_STEPS = 2
START_EEF = {"left": np.array([0.40, 0.0, 0.20, 0, 0, 0]), "right": np.array([0.40, 0.0, 0.20, 0, 0, 0])}
CAMERAS = ("top_cam", "left_cam", "right_cam")
MIRROR_MAP = {"xarm7": [-1, 1, -1, 1, -1, 1, -1], "panda": [-1, 1, -1, 1, -1, 1, -1]}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def eef_to_pose(side, eef):
    """(x,y,z,yaw,pitch,roll) in the arm base frame -> (p_world, R_world)."""
    x, y, z, yaw, pitch, roll = eef
    p = ARM_BASE[side] + np.array([x, y, z])
    R = rotz(yaw) @ roty(pitch) @ rotx(-roll) @ R0[side]
    return p, R


def pose_to_eef(side, p, R):
    rel = p - ARM_BASE[side]
    Rr = R @ R0[side].T
    yaw = math.atan2(Rr[1, 0], Rr[0, 0])
    pitch = math.asin(max(-1.0, min(1.0, -Rr[2, 0])))
    rollx = math.atan2(Rr[2, 1], Rr[2, 2])
    return np.array([rel[0], rel[1], rel[2], yaw, pitch, -rollx])


class SharpaBimanualEnv:
    def __init__(self, render=True, img_size=IMG, arm=None, base_z=None):
        if base_z is not None:
            SC.set_base_height(base_z)
        self.model, self.spec, self.arm_info = build_model(arm)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.renderer = mujoco.Renderer(m, img_size, img_size) if render else None
        self.img_size = img_size
        self.home_q = self.arm_info["home_q"]
        self.n_arm = len(self.arm_info["joints"])
        # ids
        self.arm_jnt = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_arm/{j}") for j in self.arm_info["joints"]] for s in A.SIDES}
        self.arm_act = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_arm/{a}") for a in self.arm_info["actuators"]] for s in A.SIDES}
        self.hand_act = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_hand/{s}_{j}") for j in A.HAND_JOINTS] for s in A.SIDES}
        self.hand_jnt = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_hand/{s}_{j}") for j in A.HAND_JOINTS] for s in A.SIDES}
        self.grasp_site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_hand/grasp_site") for s in A.SIDES}
        self.fingertip_geoms = {s: {f: [g for g in range(m.ngeom) if (n := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)) and n.startswith(f"{s}_hand/") and f in n and "fingertip" in n] for f in FINGERS} for s in A.SIDES}
        self.obj_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.obj_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
        self.obj_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_joint")]
        self.obj_vadr = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_joint")]
        self.arm_dofs = {s: [m.jnt_dofadr[j] for j in self.arm_jnt[s]] for s in A.SIDES}
        self.arm_qadr = {s: [m.jnt_qposadr[j] for j in self.arm_jnt[s]] for s in A.SIDES}
        all_arm_dofs = set(self.arm_dofs["left"] + self.arm_dofs["right"])
        self.frozen_dofs = [i for i in range(m.nv) if i not in all_arm_dofs]
        # IK
        self.ik = mink.Configuration(m)
        self.frame_tasks = {s: mink.FrameTask(f"{s}_hand/grasp_site", "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-3) for s in A.SIDES}
        cost = np.zeros(m.nv)
        for s in A.SIDES:
            cost[self.arm_dofs[s]] = 1e-3
        self.posture = mink.PostureTask(m, cost=cost)
        self.freeze = mink.DofFreezingTask(m, self.frozen_dofs)
        self.limits = [mink.ConfigurationLimit(m)]
        self.cmd = None
        self.step_count = 0
        self.rng = np.random.default_rng(0)
        self.side = "right"
        self.instruction = ""
        self.frames_log = []

    # ---------------- reset ----------------
    def reset(self, seed=0, side="right", object_pose=None):
        m, d = self.model, self.data
        self.rng = np.random.default_rng(seed)
        self.side = side
        self.step_count = 0
        self.frames_log = []
        mujoco.mj_resetData(m, d)
        for s in A.SIDES:
            d.qpos[self.arm_qadr[s]] = self.home_q
            d.ctrl[self.arm_act[s]] = self.home_q
            d.ctrl[self.hand_act[s]] = 0.0
        # object pose
        if object_pose is None:
            sgn = 1.0 if side == "left" else -1.0
            for _ in range(100):
                x = self.rng.uniform(*OBJECT_SPAWN["x"])
                y = sgn * self.rng.uniform(*OBJECT_SPAWN["y_abs"])
                yaw = math.radians(self.rng.uniform(*OBJECT_SPAWN["yaw_deg"]))
                if np.linalg.norm(np.array([x, y]) - TARGET_POS[side][:2]) > 0.16:
                    break
            object_pose = (x, y, yaw)
        self.object_init = tuple(float(v) for v in object_pose)
        x, y, yaw = object_pose
        q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        d.qpos[self.obj_qadr:self.obj_qadr + 7] = [x, y, OBJECT_HALF_H + 0.001, *q]
        d.qvel[self.obj_vadr:self.obj_vadr + 6] = 0
        mujoco.mj_forward(m, d)
        # IK config from current qpos, drive arms to the start Cartesian pose (multi-seed restarts, keep the best)
        start = np.zeros(A.N_DIMS)
        for s in A.SIDES:
            start[A.DIM_INDEX[f"{s}_x"]:A.DIM_INDEX[f"{s}_x"] + 6] = START_EEF[s]
        self._global_ik({s: START_EEF[s] for s in A.SIDES})
        for s in A.SIDES:
            d.qpos[self.arm_qadr[s]] = self.ik.q[self.arm_qadr[s]]
            d.ctrl[self.arm_act[s]] = self.ik.q[self.arm_qadr[s]]
        mujoco.mj_forward(m, d)
        for _ in range(SUBSTEPS * 5):  # settle 0.5 s
            mujoco.mj_step(m, d)
        self.cmd = start.copy()
        self.instruction = (f"Pick up the red can and place it upright on the blue square target pad. "
                            f"Use your {side} arm and hand only; keep the other arm where it is.")
        return self.observe()

    # ---------------- control ----------------
    def _collisions(self, q):
        """Number of contacts between arm/hand geoms and the table / other arm / object at configuration q."""
        m, d = self.model, self.data
        saved = d.qpos.copy()
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        n = 0
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or ""
            r1, r2 = b1.split("/")[0], b2.split("/")[0]
            if r1 != r2 or not r1.endswith(("_arm", "_hand")):   # ignore self-contacts within one limb
                if ("_arm" in r1 or "_arm" in r2 or "_hand" in r1 or "_hand" in r2):
                    n += 1
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return n

    def _global_ik(self, eef_targets, n_seeds=16):
        """Random-restart IK for the right arm (left mirrored), scored by residual, limit margins, elbow height and collisions."""
        m = self.model
        rng = np.random.default_rng(1234)
        base_q = self.data.qpos.copy()
        lo = np.array([max(m.jnt_range[j][0], -3.0) if m.jnt_range[j][1] > m.jnt_range[j][0] else -3.0 for j in self.arm_jnt["right"]])
        hi = np.array([min(m.jnt_range[j][1], 3.0) if m.jnt_range[j][1] > m.jnt_range[j][0] else 3.0 for j in self.arm_jnt["right"]])
        mirror = np.array(MIRROR_MAP.get(self.arm_info["arm"], [1] * len(self.home_q)))
        link_bodies = {s: [b for b in range(m.nbody) if (n := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)) and n.startswith(f"{s}_arm/")] for s in A.SIDES}
        best = None
        for k in range(n_seeds):
            q = base_q.copy()
            qr = self.home_q if k == 0 else np.clip(self.home_q + rng.normal(0, 0.9, len(self.home_q)), lo, hi)
            q[self.arm_qadr["right"]] = qr
            q[self.arm_qadr["left"]] = np.clip(qr * mirror, lo, hi)
            self.ik.update(q)
            self.posture.set_target(q.copy())
            self._solve_ik(eef_targets, iters=150)
            err = sum(np.linalg.norm(self.frame_tasks[s].compute_error(self.ik)[:3]) + 0.1 * np.linalg.norm(self.frame_tasks[s].compute_error(self.ik)[3:]) for s in eef_targets)
            pen = 0.0
            self.data.qpos[:] = self.ik.q
            mujoco.mj_kinematics(m, self.data)
            for s in A.SIDES:
                qa = self.ik.q[self.arm_qadr[s]]
                margin = np.minimum(qa - lo, hi - qa)
                pen += 0.02 * np.sum(np.clip(0.3 - margin, 0, None) / 0.3) + 0.002 * np.linalg.norm(qa - self.home_q)
                # geometry: lowest point of any arm collision geom (centre minus bounding radius) should stay high
                zs = [self.data.geom_xpos[g][2] - m.geom_rbound[g] for g in range(m.ngeom) if m.geom_bodyid[g] in link_bodies[s] and (m.geom_contype[g] or m.geom_conaffinity[g])]
                pen += 1.0 * max(0.0, 0.05 - (min(zs) - SC.BASE_Z)) if zs else 0.0
            self.data.qpos[:] = base_q
            mujoco.mj_kinematics(m, self.data)
            pen += 0.1 * self._collisions(self.ik.q)
            score = err + pen
            if best is None or score < best[0]:
                best = (score, self.ik.q.copy(), err)
        self.ik.update(best[1])
        self.posture.set_target(best[1].copy())
        return best[2]

    def _solve_ik(self, eef_targets, iters=3, dt=0.05):
        for s, eef in eef_targets.items():
            p, R = eef_to_pose(s, eef)
            self.frame_tasks[s].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
        tasks = list(self.frame_tasks.values()) + [self.posture]
        for _ in range(iters):
            v = mink.solve_ik(self.ik, tasks, dt, solver="daqp", damping=1e-6, limits=self.limits, constraints=[self.freeze])
            self.ik.integrate_inplace(v, dt)

    def _apply(self, vec):
        d = self.data
        parts = A.split_vec(vec)
        self._solve_ik({s: parts[s][0] for s in A.SIDES}, iters=3)
        for s in A.SIDES:
            d.ctrl[self.arm_act[s]] = self.ik.q[self.arm_qadr[s]]
            d.ctrl[self.hand_act[s]] = np.clip(parts[s][1], A.BOUNDS_LO[A.DIM_INDEX[f"{s}_thumb_CMC_FE"]:A.DIM_INDEX[f"{s}_thumb_CMC_FE"] + 22],
                                               A.BOUNDS_HI[A.DIM_INDEX[f"{s}_thumb_CMC_FE"]:A.DIM_INDEX[f"{s}_thumb_CMC_FE"] + 22])

    def approve(self, target):
        """Clamp a full 56-vector target to bounds and per-call deltas. Returns (clamped, messages)."""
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
        """Execute a move_to to a full 56-dim target. Returns dict(n_steps, approver, steps_total).
        frame_cb(env) is called after every 0.1 s control step (used for video rendering)."""
        target, msgs = self.approve(target)
        n = self.n_steps_for(target)
        start = self.cmd.copy()
        for k in range(1, n + 1):
            interp = start + (target - start) * (k / n)
            self._apply(interp)
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
            self.step_count += 1
            if record_frames:
                self.frames_log.append(self.render("top_cam"))
            if frame_cb:
                frame_cb(self)
        for _ in range(SETTLE_STEPS):
            self._apply(target)
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
            self.step_count += 1
            if record_frames:
                self.frames_log.append(self.render("top_cam"))
            if frame_cb:
                frame_cb(self)
        self.cmd = target
        return {"n_steps": n + SETTLE_STEPS, "approver": msgs, "step": self.step_count, "seconds": (n + SETTLE_STEPS) * CONTROL_DT}

    def settle(self, seconds=1.0):
        """Let physics run with the current command held (used before scoring)."""
        n = int(round(seconds / CONTROL_DT))
        for _ in range(n):
            self._apply(self.cmd)
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.model, self.data)

    # ---------------- observation ----------------
    def render(self, cam):
        self.renderer.update_scene(self.data, camera=cam)
        return self.renderer.render().copy()

    def eef_state(self, side):
        sid = self.grasp_site[side]
        p = self.data.site_xpos[sid].copy()
        R = self.data.site_xmat[sid].reshape(3, 3).copy()
        return pose_to_eef(side, p, R)

    def fingertip_forces(self, side):
        m, d = self.model, self.data
        out = {f: 0.0 for f in FINGERS}
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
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
            st[f"{s}_hand_joint_pos"] = d.qpos[[self.model.jnt_qposadr[j] for j in self.hand_jnt[s]]].round(3).tolist()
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
                "step": self.step_count, "object_pos": self.data.xpos[self.obj_body].round(4).tolist()}

    def hand_object_contact(self):
        """True if any geom of either hand touches the object."""
        m, d = self.model, self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if self.obj_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.obj_geom else c.geom1
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other]) or ""
                if "_hand/" in bname:
                    return True
        return False

    # ---------------- scoring ----------------
    def object_pos(self):
        return self.data.xpos[self.obj_body].copy()

    def success(self):
        p = self.object_pos()
        tgt = TARGET_POS[self.side]
        in_zone = np.linalg.norm(p[:2] - tgt[:2]) <= TARGET_RADIUS
        resting = p[2] < OBJECT_HALF_H + 0.03
        slow = np.linalg.norm(self.data.qvel[self.obj_vadr:self.obj_vadr + 3]) < 0.05
        upright = self.data.xmat[self.obj_body].reshape(3, 3)[2, 2] > 0.8
        released = not self.hand_object_contact()
        return bool(in_zone and resting and slow and upright and released)

    def metrics(self):
        p = self.object_pos()
        tgt = TARGET_POS[self.side]
        return {"object_pos": p.round(4).tolist(), "dist_to_target": float(np.linalg.norm(p[:2] - tgt[:2])),
                "object_height": float(p[2]), "upright": bool(self.data.xmat[self.obj_body].reshape(3, 3)[2, 2] > 0.8),
                "released": not self.hand_object_contact(), "success": self.success(), "steps": self.step_count}


LABEL_H = 14


def composite(images, step):
    """Tile the three camera views side by side with a label bar: [top_cam | left_cam | right_cam]."""
    tiles = []
    for cam in CAMERAS:
        arr = images[cam]
        h, w = arr.shape[:2]
        im = Image.new("RGB", (w, h + LABEL_H), (20, 20, 20))
        im.paste(Image.fromarray(arr), (0, LABEL_H))
        ImageDraw.Draw(im).text((3, 1), f"{cam} (step {step})", fill=(255, 255, 255))
        tiles.append(np.array(im))
    return np.concatenate(tiles, axis=1)


def _fmt(vals, nd=4):
    return "[" + ", ".join(f"{v:.{nd}f}" for v in vals) + "]"
