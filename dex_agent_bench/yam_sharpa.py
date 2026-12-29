"""Sharpa Wave hands on the YAM arms of the Robocurve benchmark's Isaac Lab-Arena adapter (used by yam_server.py).

The adapter (`yam_arena`) is left as installed. With DEXBENCH_YAM_HAND=sharpa the server calls install() before the
simulator starts, which changes, in this process only:

- the arm description: each arm is spawned from data/yam_sharpa/usd_<side> (tools/yam_sharpa_urdf.py and
  tools/yam_sharpa_convert.py): the YAM arm up to joint6 with a left or right Sharpa Wave hand bolted on in place of
  the gripper. Arm actuators are the adapter's own; the hand's are Sharpa's published Isaac Lab position-mode values
  (stiffness, damping, armature, joint friction and effort limits of `<side>_sharpa_wave_with_flange.usda`, per radian);
- the gripper action term: the adapter's 14-number action keeps its layout (so its step(), reset() and the task
  folders' patches of them are untouched), its two gripper numbers are ignored, and the 22 finger joints of each hand
  take their position targets from HAND_TARGET, which the server sets before every control tick;
- the tool point used by `yam_arena.ik`: TOOL_OFFSET, in front of the palm, instead of the point between the jaws.

Imports nothing from Isaac at module level.
"""
import json, os, sys
from pathlib import Path

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND_JOINTS = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
               "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
               "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
               "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
               "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"]
N_HAND = len(HAND_JOINTS)
FINGER_IDS = {f: [i for i, n in enumerate(HAND_JOINTS) if n.startswith(f + "_")] for f in FINGERS}
SIDES = ("left", "right")
# The tool point in the frame of the link that joint6 turns (`gripper`: +z along the fingers, +y out of the palm):
# 5 cm in front of the palm, 12.2 cm from the wrist flange, about level with the knuckles' base.
TOOL_OFFSET = (0.0, 0.05, 0.122)
# Bodies whose simulated pose is compared with the description's kinematics in the self-test.
CHECK_BODIES = ("link3", "gripper", "thumb_DP", "index_DP", "middle_DP", "ring_DP", "pinky_DP")

HAND_TARGET = {s: np.zeros(N_HAND) for s in SIDES}       # rad; read by the hand action term every physics substep
_VERSION = [0]

# Sharpa's Isaac Lab values for position mode, by joint class (regular expressions over the joint names).
J = {"thumb_cmc_fe": "thumb_CMC_FE", "thumb_cmc_aa": "thumb_CMC_AA", "mcp_fe": ".*_MCP_FE", "mcp_aa": ".*_MCP_AA",
     "pip": "(.*_PIP|thumb_IP)", "dip": ".*_DIP", "pinky_cmc": "pinky_CMC"}
HAND_ACT = {
    "effort": {"thumb_cmc_fe": 3.3, "thumb_cmc_aa": 3.3, "mcp_fe": 1.864, "mcp_aa": 1.864, "pip": 0.638, "dip": 0.189369, "pinky_cmc": 0.5285},
    "velocity": {"thumb_cmc_fe": 11.84, "thumb_cmc_aa": 11.84, "mcp_fe": 16.08, "mcp_aa": 16.08, "pip": 11.62, "dip": 14.67, "pinky_cmc": 35.07},
    "stiffness": {"thumb_cmc_fe": 6.955, "thumb_cmc_aa": 13.20, "mcp_fe": 4.760, "mcp_aa": 6.622, "pip": 0.9076, "dip": 0.9041, "pinky_cmc": 1.380},
    "damping": {"thumb_cmc_fe": 0.2410, "thumb_cmc_aa": 0.4516, "mcp_fe": 0.1830, "mcp_aa": 0.2080, "pip": 0.0400, "dip": 0.0315, "pinky_cmc": 0.0392},
    "armature": {"thumb_cmc_fe": 0.0032, "thumb_cmc_aa": 0.0032, "mcp_fe": 0.00265, "mcp_aa": 0.00265, "pip": 0.00061, "dip": 0.00042, "pinky_cmc": 0.00012},
    "friction": {"thumb_cmc_fe": 0.132, "thumb_cmc_aa": 0.132, "mcp_fe": 0.104, "mcp_aa": 0.104, "pip": 0.02476, "dip": 0.000418, "pinky_cmc": 0.013},
}


def asset_dir():
    return Path(os.environ.get("DEXBENCH_YAM_SHARPA_DIR") or Path(__file__).resolve().parent.parent / "data" / "yam_sharpa")


def urdf(side):
    return str(asset_dir() / f"yam_sharpa_{side}.urdf")


def assets():
    return json.loads((asset_dir() / "assets.json").read_text())


def set_targets(left, right):
    HAND_TARGET["left"] = np.asarray(left, float).copy(); HAND_TARGET["right"] = np.asarray(right, float).copy()
    _VERSION[0] += 1


def limits(side="left"):
    """(lower, upper) of the 22 hand joints, from the description."""
    from yam_arena.urdf import parse_joints
    j = parse_joints(urdf(side))
    return np.array([j[n].lower for n in HAND_JOINTS]), np.array([j[n].upper for n in HAND_JOINTS])


# ---- kinematics on the description (numpy) ----
def tips_wrist(side, hand_q):
    """Fingertip points (5 x 3: thumb, index, middle, ring, pinky) in the `gripper` link frame."""
    from yam_arena.urdf import forward_kinematics
    P = forward_kinematics(urdf(side), {n: float(v) for n, v in zip(HAND_JOINTS, hand_q)}, root="gripper")
    return np.array([P[f + "_fingertip"][:3, 3] for f in FINGERS])


def tips_tool(side, hand_q):
    """Fingertip points in the tool frame (the `gripper` link's axes, origin at the tool point)."""
    return tips_wrist(side, hand_q) - np.asarray(TOOL_OFFSET)


def solve_tips(side, tips, q0, iters=80, damping=0.02):
    """Hand joints whose fingertips best match `tips` (5 x 3, tool frame; a row of NaN leaves that finger at q0), each
    finger solved on its own by damped least squares from q0, inside the joint limits."""
    lo, hi = limits(side)
    q = np.clip(np.asarray(q0, float).copy(), lo, hi)
    tips = np.asarray(tips, float).reshape(5, 3)
    for fi, f in enumerate(FINGERS):
        if not np.all(np.isfinite(tips[fi])):
            continue
        ids = FINGER_IDS[f]
        for _ in range(iters):
            p = tips_tool(side, q)[fi]
            err = tips[fi] - p
            if np.linalg.norm(err) < 2e-4:
                break
            jac = np.zeros((3, len(ids)))
            for k, i in enumerate(ids):
                dq = q.copy(); dq[i] += 1e-5
                jac[:, k] = (tips_tool(side, dq)[fi] - p) / 1e-5
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping ** 2 * np.eye(3), err)
            q[ids] = np.clip(q[ids] + np.clip(step, -0.3, 0.3), lo[ids], hi[ids])
    return q


def link_positions(side, arm_q, hand_q, base_pos):
    """World position of each CHECK_BODIES link origin, from the description."""
    from yam_arena.urdf import forward_kinematics
    q = {f"joint{i + 1}": float(v) for i, v in enumerate(arm_q)}
    q.update({n: float(v) for n, v in zip(HAND_JOINTS, hand_q)})
    P = forward_kinematics(urdf(side), q)
    return {b: P[b][:3, 3] + np.asarray(base_pos, float) for b in CHECK_BODIES}


# ---- touch: fingertip contact forces, and the fingertip force loop (dex_agent_bench/yam_force.py) ----
TIP_BODIES = [f + "_DP" for f in FINGERS]     # the last segment of each finger; its soft pad is merged into it
ACC = {}                                       # side -> {"sum": (5, 3), "n": int, "peak": (5,)}: filled every physics step
TRACKERS = {}                                  # side -> yam_force.Tracker
TAU_FF = {s: np.zeros(N_HAND) for s in SIDES}  # feedforward joint torque, refreshed once per control tick
_JAC = {}


def tactile_mode():
    """None: no touch sensing. `obs`: the fingertip forces are measured and reported. `force`: also the force loop."""
    v = os.environ.get("DEXBENCH_YAM_TACTILE") or None
    assert v in (None, "obs", "force"), v
    return v


def _clear(side):
    ACC[side] = {"sum": np.zeros((5, 3)), "n": 0, "peak": np.zeros(5)}


def add_sample(side, force_w):
    """One physics step: the contact force on each fingertip body (5 x 3, world frame, N), friction left out."""
    a = ACC.get(side) or (_clear(side) or ACC[side])
    a["sum"] += force_w; a["n"] += 1
    a["peak"] = np.maximum(a["peak"], np.linalg.norm(force_w, axis=1))


def take_tactile():
    """Since the last call (one control tick): {side: {"force": mean force vector per fingertip (5 x 3, world, N),
    "peak": largest magnitude in a physics step (5,)}}."""
    out = {}
    for s in SIDES:
        a = ACC.get(s) or {"sum": np.zeros((5, 3)), "n": 0, "peak": np.zeros(5)}
        out[s] = {"force": a["sum"] / max(1, a["n"]), "peak": a["peak"].copy()}
        _clear(s)
    return out


def tracker(side):
    if side not in TRACKERS:
        try:
            from dex_agent_bench import yam_force
        except ImportError:                        # the server is started as a script from this folder
            sys.path.insert(0, str(Path(__file__).resolve().parent)); import yam_force
        lo, hi = limits(side)
        TRACKERS[side] = yam_force.Tracker(lo, hi, json.loads(os.environ.get("DEXBENCH_YAM_FORCE_PARAMS") or "{}"))
    return TRACKERS[side]


def reset_force():
    for s in SIDES:
        tracker(s).reset(); TAU_FF[s] = np.zeros(N_HAND)


def tip_jacobians(side, hand_q, fingers):
    """{finger: (3, 22)}: how each fingertip point moves with the hand joints, in the `gripper` link frame (finite
    differences on the description's kinematics; kept until the joints have moved by more than 0.02 rad)."""
    q = np.asarray(hand_q, float)
    c = _JAC.get(side)
    if c is None or np.max(np.abs(c["q"] - q)) > 0.02:
        c = _JAC[side] = {"q": q.copy(), "p": tips_wrist(side, q), "col": {}}
    out = {}
    for f in fingers:
        J = np.zeros((3, N_HAND)); fi = FINGERS.index(f)
        for j in FINGER_IDS[f]:
            if j not in c["col"]:
                dq = c["q"].copy(); dq[j] += 1e-4
                c["col"][j] = (tips_wrist(side, dq) - c["p"]) / 1e-4          # (5, 3): every fingertip for this joint
            J[:, j] = c["col"][j][fi]
        out[f] = J
    return out


def update_feedforward(side, hand_q, R_wrist, force_w):
    """Once per control tick: the feedforward torques of the force loop, from the last measured forces. R_wrist: the
    `gripper` link's rotation in the world. The force wanted on the object acts along the measured contact force."""
    tr = tracker(side)
    into, mag = {}, np.linalg.norm(force_w, axis=1)
    for i, f in enumerate(FINGERS):
        if tr.in_contact(f) and mag[i] > 1e-6:
            into[f] = np.asarray(R_wrist, float).T @ (-force_w[i] / mag[i])    # the object pushes back along +force
    TAU_FF[side] = tr.feedforward(tip_jacobians(side, hand_q, list(into)), into) if into else np.zeros(N_HAND)


# ---- the wrist cameras ----
# In the `gripper` link's frame (+z along the fingers, +y out of the palm). The camera stands off the wrist on the palm
# side and looks along the fingers, tilted towards the palm: the palm is at the top of its image (so that with the palm
# facing down the picture is upright), the open fingers run out from it, and whatever is held is in front of it. It is a camera only: nothing collides with it.
PALM_CAM_POS = (0.0, 0.085, -0.080)        # 8.5 cm off the palm side, 8 cm behind the flange: all five fingertips in view, open or closed, and no
                                           # lower under a palm-down hand than the first in-hand mount (0, 0.085, 0.015), which lost the fingertips when they bent
PALM_CAM_LOOK_AT = (0.0, 0.040, 0.140)


def wrist_camera_mode():
    """`palm` (default): the in-hand view above. `back`: the benchmark's own mount, behind the back of the hand."""
    return os.environ.get("DEXBENCH_YAM_SHARPA_CAM", "palm")


def palm_camera(cam):
    """The benchmark's wrist camera (same lens) moved to the in-hand mount."""
    import dataclasses
    d = np.subtract(PALM_CAM_LOOK_AT, PALM_CAM_POS); d = d / np.linalg.norm(d)      # optical axis
    down = np.array([0.0, 1.0, 0.0]); down = down - (down @ d) * d; down /= np.linalg.norm(down)    # image down: away from the palm
    R = np.column_stack([np.cross(down, d), down, d])                               # columns: image right, down, axis
    assert abs(np.linalg.det(R) - 1) < 1e-9
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3.0
    q = tuple(float(v) for v in np.linalg.eigh(K)[1][:, -1])                        # x, y, z, w (any rotation, also by 180 deg)
    return dataclasses.replace(cam, pos=tuple(PALM_CAM_POS), rot_xyzw=q, convention="ros")


def move_wrist_cameras(emb):
    """Replace the adapter's rig (before the simulator is built) by one with the in-hand wrist cameras."""
    import dataclasses
    if wrist_camera_mode() != "palm":
        return False
    emb.rig = dataclasses.replace(emb.rig, wrist_cams={s: palm_camera(c) for s, c in emb.rig.wrist_cams.items()})
    return True


# ---- changes to the adapter, in this process ----
def install(patch_on_import):
    import yam_arena.ik as ik
    import yam_arena.inspect_embodiment as ie
    ie.FINGER_JOINTS = list(HAND_JOINTS)                 # the adapter looks its finger joints up by these names
    ik.TCP_OFFSET = TOOL_OFFSET
    patch_on_import("yam_arena.robot", _patch_robot)     # these two modules need the Kit app, which starts at the first reset
    patch_on_import("yam_arena.actions", _patch_actions)
    if tactile_mode():
        patch_on_import("yam_arena.embodiment", _patch_contacts)


def _patch_contacts(module):
    """The benchmark's embodiment can put one contact sensor on each arm (all its links); its adapter leaves that off."""
    cls = module.BimanualYamEmbodiment
    orig = cls.__init__

    def init(self, *a, **k):
        k["contact_sensors"] = True
        orig(self, *a, **k)
    cls.__init__ = init


def _patch_robot(module):
    A = assets()
    selfcol = os.environ.get("DEXBENCH_YAM_SHARPA_SELFCOL", "1") == "1"

    def yam_arm_cfg(prim_path, base_pos, base_rot_xyzw=(0.0, 0.0, 0.0, 1.0), contact_offset=None, dream_look=False):
        side = "left" if "Left" in prim_path else "right"
        S, W = module.SHOULDER, module.WRIST
        hand = {k: {J[c]: v for c, v in HAND_ACT[k].items()} for k in HAND_ACT}
        return module.ArticulationCfg(
            prim_path=prim_path,
            spawn=module.sim_utils.UsdFileCfg(
                usd_path=A[side]["usd"], activate_contact_sensors=True,
                rigid_props=module.PhysxRigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
                articulation_props=module.PhysxArticulationRootPropertiesCfg(
                    enabled_self_collisions=selfcol, solver_position_iteration_count=32, solver_velocity_iteration_count=4)),
            init_state=module.ArticulationCfg.InitialStateCfg(
                pos=tuple(base_pos), rot=tuple(base_rot_xyzw),
                joint_pos={**{f"joint{i + 1}": q for i, q in enumerate(module.READY)}, **{n: 0.0 for n in HAND_JOINTS}},
                joint_vel={".*": 0.0}),
            actuators={
                "shoulder": module.ImplicitActuatorCfg(joint_names_expr=["joint[1-3]"], joint_effort_limit=S["effort"], joint_velocity_limit=S["velocity"],
                                                       stiffness=S["stiffness"], damping=S["damping"], friction=S["friction"]),
                "wrist": module.ImplicitActuatorCfg(joint_names_expr=["joint[4-6]"], joint_effort_limit=W["effort"], joint_velocity_limit=W["velocity"],
                                                    stiffness=W["stiffness"], damping=W["damping"], friction=W["friction"]),
                "hand": module.ImplicitActuatorCfg(joint_names_expr=list(J.values()), joint_effort_limit=hand["effort"], joint_velocity_limit=hand["velocity"],
                                                   stiffness=hand["stiffness"], damping=hand["damping"], armature=hand["armature"], friction=hand["friction"]),
            })

    module.yam_arm_cfg = yam_arm_cfg
    module.asset_link_paths = lambda: {name: b["path"] for name, b in A["left"]["bodies"].items()}
    print(f"[yam_sharpa] arms spawn from {A['left']['usd']} and {A['right']['usd']} (self-collision {'on' if selfcol else 'off'})", flush=True)


def _patch_actions(module):
    import torch
    from isaaclab.managers import ActionTerm
    from isaaclab.utils import configclass

    class HandAction(ActionTerm):
        """Takes the adapter's one gripper number and ignores it; the 22 finger joints track HAND_TARGET[side]."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            ids, names = self._asset.find_joints(list(HAND_JOINTS), preserve_order=True)
            assert list(names) == list(HAND_JOINTS), f"{cfg.asset_name}: expected {HAND_JOINTS}, got {names}"
            self._ids = list(ids)
            self._side = "left" if cfg.asset_name.startswith("left") else "right"
            lim = self._asset.data.joint_pos_limits.torch[:, self._ids]
            self._low, self._high = lim[..., 0].clone(), lim[..., 1].clone()
            self._raw = torch.zeros(self.num_envs, 1, device=self.device)
            self._target, self._seen = None, -1
            self._mode, self._effort_on = tactile_mode(), False
            if self._mode:
                self._sensor = env.scene[f"{self._side}_contacts"]
                names = list(self._sensor.body_names)
                self._tips = [names.index(b) for b in TIP_BODIES]
                self._dt = float(env.physics_dt)
                print(f"[yam_sharpa] {self._side}: touch on {TIP_BODIES} (sensor bodies {len(names)}), physics dt {self._dt:.5f} s, mode {self._mode}", flush=True)

        @property
        def action_dim(self):
            return 1

        @property
        def raw_actions(self):
            return self._raw

        @property
        def processed_actions(self):
            return self._raw

        def process_actions(self, actions):
            self._raw[:] = actions

        def apply_actions(self):
            off = None
            if self._mode:                                # every physics step: read the fingertips, run the force loop
                f = self._sensor.data.net_normal_forces_w.torch[0, self._tips].detach().cpu().numpy().astype(float)
                add_sample(self._side, f)
                if self._mode == "force" and tracker(self._side).active():
                    off = tracker(self._side).update(self._dt, np.linalg.norm(f, axis=1))
            if off is not None:
                t = torch.tensor(HAND_TARGET[self._side] + off, dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.num_envs, -1)
                self._target, self._seen = torch.clamp(t, self._low, self._high).contiguous(), -1
                tau = torch.tensor(TAU_FF[self._side], dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.num_envs, -1).contiguous()
                self._asset.actuators.target_command.set_effort_index(value=tau, joint_ids=self._ids); self._effort_on = True
            elif self._effort_on:                         # the loop was switched off: take the feedforward torque away
                self._asset.actuators.target_command.set_effort_index(value=torch.zeros_like(self._low), joint_ids=self._ids); self._effort_on = False
            if off is None and (self._seen != _VERSION[0] or self._target is None):
                t = torch.tensor(HAND_TARGET[self._side], dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.num_envs, -1)
                self._target, self._seen = torch.clamp(t, self._low, self._high).contiguous(), _VERSION[0]
            self._asset.actuators.target_command.set_position_index(value=self._target, joint_ids=self._ids)

        def reset(self, env_ids=None):
            pass

    @configclass
    class HandActionCfg(module.YamGripperActionCfg):
        class_type: type = HandAction

    def arm_state_7(env, asset_cfg=None):
        """The adapter's per-arm state [j1..j6, gripper]; there is no gripper, so the last number is a constant 1."""
        robot = env.scene[asset_cfg.name]
        q = robot.data.joint_pos.torch
        ids = robot.find_joints(list(module.ARM_JOINTS), preserve_order=True)[0]
        return torch.cat([q[:, ids], torch.ones(q.shape[0], 1, device=q.device, dtype=q.dtype)], dim=1)

    module.YamGripperActionCfg, module.arm_state_7 = HandActionCfg, arm_state_7


def alias_titration_pads():
    """The burette-titration kit looks up the gripper's `tip_left` / `tip_right` bodies to report where the finger pads
    are (its RigState.pads; nothing in the task's score reads it). With a hand those bodies do not exist, so the lookup
    is pointed at the thumb's and the index finger's last segments."""
    kit = sys.modules.get("titrkit")
    if kit is None or getattr(kit, "_bench_pads", False) or not hasattr(kit, "_Runtime"):
        return False
    alias = {"tip_left": "thumb_DP", "tip_right": "index_DP"}
    init = kit._Runtime.__init__

    def __init__(self, base, spec):
        for arm in kit.ARMS:
            art = base.scene[arm]
            if not getattr(art, "_bench_pads", False):
                find = art.find_bodies
                art.find_bodies = lambda names, *a, _find=find, **k: _find(alias.get(names, names) if isinstance(names, str) else names, *a, **k)
                art._bench_pads = True
        init(self, base, spec)
    kit._Runtime.__init__, kit._bench_pads = __init__, True
    return True
