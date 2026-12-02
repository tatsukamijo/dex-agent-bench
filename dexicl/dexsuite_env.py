"""DexSuite (Genesis) tasks behind the dexicl env interface: one floating right Sharpa Wave hand.

DEXICL_TASK=ds_<task> (ds_open_safe, ds_make_coffee) selects the DexSuite task. The agent's action is the same as on the
MuJoCo rig, for one hand: right_x/y/z = grasp-point position (5 cm out of the palm, 6 cm along the fingers from the wrist)
in DexSuite's world frame, right_yaw/pitch/roll = rotation relative to the episode's start orientation (yaw, then pitch,
then roll, as on the rig), and the 22 finger joint angles in radians in dexicl.actions.HAND_JOINTS order.

How the pieces map onto DexSuite:
- The floating wrist is a 6-joint gantry (x, y, z slides, then X, Y, Z hinges). It is driven with DexSuite's
  joint_position controller in absolute, unnormalized, clipped mode, so a target is reached without an IK solve.
  The map from a hand pose to gantry joints is calibrated at reset (hinge order X-Y-Z, constant mount rotation).
- The fingers use joint_position in radians (clipped to the joint limits), reordered to DexSuite's DoF order.
- DexSuite renders every camera on every control step and resets itself on success or at its horizon. Both are
  switched off on the instance: cameras render only when an observation is built, success is scored by this wrapper.
- One harness step is 0.1 s = 2 DexSuite control steps (20 Hz).
"""
import math
import numpy as np

from . import actions as A

CONTROL_DT = 0.1
POS_PER_STEP = 0.04       # m per 0.1 s step (0.4 m/s)
ROT_PER_STEP = 0.25       # rad per step
FINGER_PER_STEP = 0.5     # rad per step
MIN_STEPS, MAX_STEPS_PER_CALL = 2, 12
MAX_POS_DELTA, MAX_ROT_DELTA = 0.25, 1.0
SETTLE_STEPS = 2
GRASP_OFFSET = np.array([0.05, 0.0, 0.06])      # grasp point in the hand frame (x out of the palm, z along the fingers)
TCP_OFFSET = np.array([0.0, 0.0, 0.16])         # DexSuite's tcp in the same hand frame (sharpa.py tcp_pose)
CAMERAS = ("front", "overhead", "wrist")
VIEWER_CAM, VIEWER_RES = "viewer", (640, 360)
LABEL_H = 14

TASKS = {
    "ds_open_safe": dict(
        task="open_safe",
        instruction="Open the safe: turn its handle a quarter turn to unlock the door, then swing the door open."),
    "ds_make_coffee": dict(
        task="make_coffee",
        instruction="Place the mug on the tray of the coffee machine."),
}


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat_wxyz_to_R(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gantry_R(a, b, c):
    """Gantry hinge chain: X hinge, then Y, then Z."""
    return rotx(a) @ roty(b) @ rotz(c)


def gantry_angles(R, prev):
    """Inverse of gantry_R, choosing the branch and 2*pi wraps nearest the previous hinge angles."""
    b = math.asin(max(-1.0, min(1.0, R[0, 2])))
    if abs(math.cos(b)) < 1e-3:                       # pitch at +-90 deg: only a +- c is defined; keep a
        a = prev[0]
        c = math.atan2(R[1, 0], R[1, 1]) - (a if b > 0 else -a)
        cands = [(a, b, c)]
    else:
        a = math.atan2(-R[1, 2], R[2, 2])
        c = math.atan2(-R[0, 1], R[0, 0])
        cands = [(a, b, c), (a + math.pi, math.pi - b, c + math.pi)]
    best = None
    for cand in cands:
        q = [v + 2 * math.pi * round((p - v) / (2 * math.pi)) for v, p in zip(cand, prev)]
        q = [min(math.pi, max(-math.pi, v)) for v in q]
        err = sum(abs(v - p) for v, p in zip(q, prev))
        if best is None or err < best[0]:
            best = (err, q)
    return np.array(best[1])


def rig_R(yaw, pitch, roll, R_start):
    """Hand orientation from the rig's convention (dexicl.env.eef_to_pose): yaw, then pitch, then roll about the start pose."""
    return rotz(yaw) @ roty(pitch) @ rotx(-roll) @ R_start


def rig_angles(R, R_start):
    Rr = R @ R_start.T
    yaw = math.atan2(Rr[1, 0], Rr[0, 0])
    pitch = math.asin(max(-1.0, min(1.0, -Rr[2, 0])))
    rollx = math.atan2(Rr[2, 1], Rr[2, 2])
    return yaw, pitch, -rollx


_DIR_NAMES = ((0, 1, "forward (+x)"), (0, -1, "back (-x)"), (1, 1, "left (+y)"), (1, -1, "right (-y)"),
              (2, 1, "up (+z)"), (2, -1, "down (-z)"))


def dir_words(v):
    ranked = sorted(_DIR_NAMES, key=lambda n: -n[1] * v[n[0]])
    (a0, s0, w0), (a1, s1, w1) = ranked[0], ranked[1]
    second = s1 * v[a1]
    if second > 0.6:
        return f"between {w0} and {w1}"
    return w0 + (f" tilted {w1.split()[0]}" if second > 0.3 else "")


def composite(images, step):
    from PIL import Image, ImageDraw
    tiles = []
    for cam in CAMERAS:
        arr = images[cam]
        h, w = arr.shape[:2]
        im = Image.new("RGB", (w, h + LABEL_H), (20, 20, 20))
        im.paste(Image.fromarray(arr), (0, LABEL_H))
        ImageDraw.Draw(im).text((3, 1), f"{cam} (step {step})", fill=(255, 255, 255))
        tiles.append(np.array(im))
    return np.concatenate(tiles, axis=1)


def _np(x):
    try:
        x = x.detach().cpu().numpy()
    except AttributeError:
        x = np.asarray(x)
    return np.asarray(x, dtype=float)


class _NoRenderer:
    def close(self):
        pass


class DexSuiteEnv:
    """One DexSuite task with a floating right Sharpa hand, behind the dexicl env interface."""

    def __init__(self, render=True, img_size=224, task=None, viewer=False):
        import torch
        import dexsuite as ds
        from dexsuite.options import ArmOptions, ControllerOptions, RobotOptions
        from dexsuite.options.direct import controller_options_from_name
        from dexsuite.models.grippers.sharpa.sharpa import SharpaRight, genesis_dof_joint_names

        self.torch = torch
        self.task_key = task or A.TASK
        spec = TASKS[self.task_key]
        self.ds_task = spec["task"]
        self.instruction = spec["instruction"]

        def ctrl(name, **over):
            base = controller_options_from_name(name)
            return ControllerOptions(name=name, config={**base.config, **over})

        robot = RobotOptions(type_of_robot="single", single=ArmOptions(
            manipulator="floating", gripper="sharpa",
            manipulator_controller=ctrl("joint_position", normalized=False, clip=True),
            gripper_controller=ctrl("joint_position", normalized=False, clip=True)))
        if viewer:     # extra third-person camera for result videos only (trial_viewer); the agent never sees it
            from dexsuite.options.camera import CamerasOptions, StaticCamOptions
            cams = CamerasOptions(static={"front": "front", "overhead": "overhead",
                                          VIEWER_CAM: StaticCamOptions(pos=(1.35, -0.95, 0.85), lookat=(0.4, 0.0, 0.2), fov=50.0, res=VIEWER_RES)},
                                  dynamic={"wrist": "wrist_cam"})
            self.env = ds.make(self.ds_task, robot=robot, cameras=cams)
        else:
            self.env = ds.make(self.ds_task, robot=robot, cameras=list(CAMERAS))
        e = self.env
        # Render only on request; never let DexSuite reset the scene by itself.
        self._render_all = e.camera_sys.render_all
        e.camera_sys.render_all = lambda: {}
        self._task_success = e._is_success
        e._is_success = lambda obs: torch.zeros_like(self._task_success(obs), dtype=torch.bool)
        _fail = e._is_failure
        e._is_failure = lambda obs: torch.zeros_like(_fail(obs), dtype=torch.bool)
        e.horizon = None
        self.n_ctrl_per_step = max(1, round(CONTROL_DT / e.control_dt))
        assert int(np.prod(e.action_space.shape)) == 28, e.action_space.shape

        ds_names = [n.removeprefix("right_") for n in genesis_dof_joint_names(SharpaRight.model_path)]
        assert sorted(ds_names) == sorted(A.HAND_JOINTS), ds_names
        self.ds_from_harness = np.array([A.HAND_JOINTS.index(n) for n in ds_names])   # ds[i] = harness[ds_from_harness[i]]
        self.harness_from_ds = np.array([ds_names.index(n) for n in A.HAND_JOINTS])

        self.render_enabled = render
        self.renderer = _NoRenderer() if render else None
        self.model = self.data = None            # MuJoCo-only tools (viewer, fingertip mode) are not available here
        self.img_size = img_size
        self.cmd = None
        self.step_count = 0
        self.object_init = None
        self.obs = None
        self._images = None
        self.side = "right"

    # ---------------------------------------------------------------- DexSuite I/O
    def _gantry_q(self):
        return _np(self.obs["state"]["manipulator"]["qpos"]).reshape(-1)[:6]

    def _hand_pose(self):
        """Hand root position and rotation (hand frame: x out of the palm, y thumb side, z along the fingers)."""
        g = self.obs["state"]["gripper"]
        R = quat_wxyz_to_R(_np(g["tcp_quat"]).reshape(-1)[:4])
        p = _np(g["tcp_pos"]).reshape(-1)[:3] - R @ TCP_OFFSET
        return p, R

    def _finger_q(self):
        return _np(self.obs["state"]["gripper"]["qpos"]).reshape(-1)[:22][self.harness_from_ds]

    def _other(self, key):
        return _np(self.obs["state"]["other"][key]).reshape(-1)

    def _ds_step(self, action):
        a = self.torch.as_tensor(action, dtype=self.torch.float32, device=self.env.device)
        self.obs, _, _, _, self.info = self.env.step(a)

    # ---------------------------------------------------------------- pose maps
    def _calibrate(self):
        q = self._gantry_q()
        p, R = self._hand_pose()
        self.mount = gantry_R(*q[3:]).T @ R                   # R_hand = gantry_R(hinges) @ mount
        self.slide_offset = p - q[:3]                          # hand root = slides + offset (checked in tools/dexsuite_check.py)
        self.R_start = R.copy()

    def eef_to_gantry(self, eef, prev):
        x, y, z, yaw, pitch, roll = eef
        R = rig_R(yaw, pitch, roll, self.R_start)
        hinges = gantry_angles(R @ self.mount.T, prev[3:])
        root = np.array([x, y, z]) - R @ GRASP_OFFSET
        return np.concatenate([root - self.slide_offset, hinges])

    def eef_state(self, side="right"):
        p, R = self._hand_pose()
        return np.array([*(p + R @ GRASP_OFFSET), *rig_angles(R, self.R_start)])

    # ---------------------------------------------------------------- episode
    def reset(self, seed=0, side="right", layout=None):
        self.side = "right"
        self.obs, self.info = self.env.reset(seed=int(seed))
        self.step_count = 0
        self._calibrate()
        self._gantry_cmd = self._gantry_q()
        self.cmd = np.clip(np.concatenate([self.eef_state(), self._finger_q()]), A.BOUNDS_LO, A.BOUNDS_HI)   # measured noise can sit just outside a joint limit
        self.object_init = self.object_pos().round(4).tolist()
        self._extra_reset()
        return self.observe()

    def _extra_reset(self):
        self.peak = {}

    def _apply(self, vec):
        gantry = self.eef_to_gantry(vec[:6], self._gantry_cmd)
        self._gantry_cmd = gantry
        fingers = np.asarray(vec[6:28])[self.ds_from_harness]
        action = np.concatenate([gantry, fingers])
        for _ in range(self.n_ctrl_per_step):
            self._ds_step(action)
        self.step_count += 1
        self._on_step()

    def _on_step(self):
        for k, v in self.task_numbers().items():          # best value so far: smallest distance, largest angle
            best = min if k.endswith("_cm") else max
            self.peak[k] = best(self.peak.get(k, v), v)

    def approve(self, target):
        t = np.array(target, dtype=float)
        if not np.all(np.isfinite(t)):
            raise ValueError("non-finite target")
        msgs = []
        lo, hi = A.BOUNDS_LO, A.BOUNDS_HI
        clipped = np.clip(t, lo, hi)
        for i in np.where(np.abs(clipped - t) > 1e-9)[0]:
            msgs.append(f"{A.DIM_NAMES[i]} clipped from {t[i]:.3f} to {clipped[i]:.3f}")
        t = clipped
        dp = t[:3] - self.cmd[:3]
        n = float(np.linalg.norm(dp))
        if n > MAX_POS_DELTA:
            t[:3] = self.cmd[:3] + dp * (MAX_POS_DELTA / n)
            msgs.append(f"position step limited from {n:.3f} m to {MAX_POS_DELTA} m")
        for i in range(3, 6):
            d = t[i] - self.cmd[i]
            if abs(d) > MAX_ROT_DELTA:
                t[i] = self.cmd[i] + math.copysign(MAX_ROT_DELTA, d)
                msgs.append(f"{A.DIM_NAMES[i]} step limited to {MAX_ROT_DELTA} rad")
        return t, msgs

    def n_steps_for(self, target):
        d = np.abs(target - self.cmd)
        need = max(np.linalg.norm(target[:3] - self.cmd[:3]) / POS_PER_STEP, d[3:6].max() / ROT_PER_STEP,
                   d[6:28].max() / FINGER_PER_STEP)
        return int(min(MAX_STEPS_PER_CALL, max(MIN_STEPS, math.ceil(need))))

    def execute(self, target, record_frames=False, frame_cb=None):
        t, msgs = self.approve(target)
        n = self.n_steps_for(t)
        start = self.cmd.copy()
        for k in range(1, n + 1):
            self._apply(start + (t - start) * k / n)
            if frame_cb is not None:
                frame_cb(self)
        for _ in range(SETTLE_STEPS):
            self._apply(t)
            if frame_cb is not None:
                frame_cb(self)
        self.cmd = t
        return {"n_steps": n + SETTLE_STEPS, "approver": msgs, "step": self.step_count,
                "seconds": (n + SETTLE_STEPS) * CONTROL_DT}

    def settle(self, seconds=1.0):
        for _ in range(int(round(seconds / CONTROL_DT))):
            self._apply(self.cmd)

    # ---------------------------------------------------------------- scoring and state
    def success(self):
        return bool(self._task_success(self.obs).reshape(-1)[0])

    def metrics(self):
        return {"success": self.success(), **{k: round(v, 4) for k, v in self.task_numbers().items()},
                **{f"best_{k}": round(v, 4) for k, v in self.peak.items()}}

    def task_numbers(self):
        if self.ds_task == "open_safe":
            return {"handle_turn_deg": math.degrees(abs(float(self._other("handle_q")[0]))),
                    "door_deg": math.degrees(float(self._other("door_q")[0]))}
        mug, tgt = self._other("mug_pos")[:3], self._other("mug_target_pos")[:3]
        return {"mug_to_tray_cm": float(np.linalg.norm(mug - tgt)) * 100, "mug_turn_deg": self._mug_turn_deg()}

    def _mug_turn_deg(self):
        def yaw(q):
            R = quat_wxyz_to_R(q)
            return math.atan2(R[1, 0], R[0, 0])
        d = yaw(self._other("mug_quat")[:4]) - yaw(self._other("mug_target_quat")[:4])
        return abs(math.degrees(math.atan2(math.sin(d), math.cos(d))))

    def task_status(self):
        n = self.task_numbers()
        if self.ds_task == "open_safe":
            unlocked = bool(self._other("unlocked")[0] > 0.5)
            return {**{k: round(v, 1) for k, v in n.items()}, "unlocked": unlocked}
        return {**{k: round(v, 1) for k, v in n.items()}, "mug_pos": self._other("mug_pos")[:3].round(3).tolist()}

    def status_line(self):
        n = self.task_numbers()
        if self.ds_task == "open_safe":
            unlocked = "unlocked" if self._other("unlocked")[0] > 0.5 else "still locked"
            h = self._other("handle_pos")[:3]
            return (f"state[safe]: handle turned {n['handle_turn_deg']:.0f} deg (90 unlocks), door {unlocked}, door opened "
                    f"{n['door_deg']:.0f} deg; handle centre at x={h[0]:.3f} y={h[1]:.3f} z={h[2]:.3f}")
        mug, tgt = self._other("mug_pos")[:3], self._other("mug_target_pos")[:3]
        return (f"state[coffee]: mug at x={mug[0]:.3f} y={mug[1]:.3f} z={mug[2]:.3f}; tray spot at x={tgt[0]:.3f} "
                f"y={tgt[1]:.3f} z={tgt[2]:.3f}; mug {n['mug_to_tray_cm']:.1f} cm from the tray spot, turned "
                f"{n['mug_turn_deg']:.0f} deg from the tray's reference direction")

    def object_pos(self):
        if self.ds_task == "open_safe":
            return self._other("handle_pos")[:3]
        return self._other("mug_pos")[:3]

    def hand_pose_words(self, side="right"):
        p, R = self._hand_pose()
        txt = f"right: palm faces {dir_words(R[:, 0])}, fingers point {dir_words(R[:, 2])}, thumb points {dir_words(R[:, 1])}"
        if self.cmd is not None:
            cur = self.eef_state()
            dp = float(np.linalg.norm(cur[:3] - self.cmd[:3])) * 100
            Rc = rig_R(*self.cmd[3:6], self.R_start)
            da = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rc.T @ R) - 1) / 2))))
            txt += (f"; {dp:.1f} cm and {da:.0f} deg from its commanded pose" + (" (NOT reached)" if dp > 3 or da > 15 else ""))
        return txt + ";"

    def finger_torques(self):
        return _np(self.obs["state"]["gripper"]["qtorque"]).reshape(-1)[:22][self.harness_from_ds]

    def state_dict(self):
        return {"right_eef": self.eef_state().round(4).tolist(), "right_hand_joint_pos": self._finger_q().round(3).tolist(),
                "right_finger_torque": self.finger_torques().round(2).tolist(),
                "task": self.task_status(), "step": self.step_count}

    def state_text(self, state=None, approver_msgs=()):
        st = state or self.state_dict()
        lines = ["Current observation.", f"Instruction: {self.instruction}",
                 "state[eef_state]: " + " ".join(f"right_{n}={v:.4f}" for n, v in zip(A.EEF_DIMS, st["right_eef"])),
                 "state[hand_pose]: " + self.hand_pose_words(),
                 "state[right_hand_joint_pos]: [" + ", ".join(f"{v:.3f}" for v in st["right_hand_joint_pos"]) + "]",
                 "state[right_finger_torque_Nm]: [" + ", ".join(f"{v:.2f}" for v in st["right_finger_torque"]) + "]",
                 self.status_line()]
        lines += [f"approver: {m}." for m in approver_msgs]
        return "\n".join(lines)

    def render(self, cam):
        if self._images is None:
            self._images = {k: _np(v["rgb"]).reshape(v["rgb"].shape[-3:]).astype(np.uint8) for k, v in self._render_all().items()}
        return self._images[cam]

    def third_person(self):
        """Fresh render of every camera; returns the viewer camera image (needs viewer=True)."""
        self._images = None
        return self.render(VIEWER_CAM)

    def observe(self, approver_msgs=()):
        self._images = None
        state = self.state_dict()
        images = {c: self.render(c) for c in CAMERAS} if self.render_enabled else {}
        comp = composite(images, self.step_count) if images else None
        return {"state": state, "text": self.state_text(state, approver_msgs), "images": images, "composite": comp,
                "step": self.step_count, "object_pos": self.object_pos().round(4).tolist()}
