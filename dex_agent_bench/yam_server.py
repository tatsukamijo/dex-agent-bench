"""Robot server for the Robocurve benchmark tasks: two I2RT YAM arms with parallel grippers in Isaac Lab-Arena.

The agent's client talks to it over a socket (one scene, no reset, the agent works until it calls
done or give_up or the task's step limit is used up). Run as a script with the Python of the
Isaac Lab-Arena environment that has `yam_arena` installed (github.com/kairosiann/yam-isaac-lab-arena); it imports
nothing else from this repository:

    DEXBENCH_YAM_TASK=<task.py> DEXBENCH_TRIAL_DIR=<dir> DEXBENCH_AGENT_TOKEN=<token> python dex_agent_bench/yam_server.py --port 0

Every control tick goes through yam_arena's own YamArenaEmbodiment.step(), so a task is scored by its task file exactly
as `inspect-robots run --scorer task_score` scores it: the episode ends with 1.0 at the first tick where the file's
success() has held for its SUCCESS_HOLD_S, and otherwise the result is the file's score() (at the end, or the best
reached if the file says SCORE_OVER = "best").

Environment: DEXBENCH_YAM_TASK (task file), DEXBENCH_INSTRUCTION, DEXBENCH_SEED, DEXBENCH_EPISODE_SIM_TIME (s, the task's step
limit / 20), DEXBENCH_YAM_JITTER (m, default: the adapter's 0.03), DEXBENCH_YAM_DEPTH (1: also render depth), DEXBENCH_RUNNER_KEY
(for finalize, demo and selftest), DEXBENCH_YAM_STUB (1: no simulator, kinematics only; for tools/yam_server_check.py),
DEXBENCH_YAM_HAND (sharpa: each arm carries a Sharpa Wave hand instead of its gripper, see yam_sharpa.py next to this file).
Prints "ROBOT ready on 127.0.0.1:<port>" once the simulator has started and the scene is reset.
"""
import argparse, io, json, os, sys, time, traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

CONTROL_HZ = 20.0
DT = 1.0 / CONTROL_HZ
MAX_COMMAND_S = 10.0
DONE_HOLD_S = 3.0                 # before a done / give_up is scored the pose is held this long (within the step limit),
                                  # or 1 s longer than the task file's SUCCESS_HOLD_S if that is more
RENDER_H, RENDER_W = (int(v) for v in os.environ.get("DEXBENCH_YAM_RENDER_HW", "360x640").split("x"))     # the adapter's own camera resolution (override: scene renders for scripts/genvid_*)
CAMERAS = ("top_cam", "left_cam", "right_cam")
SIDES = ("left", "right")
READY = [0.0, 1.0, 1.0, -0.6, 0.0, 0.0]
ROBOT_GRIPPER = "two I2RT YAM 6-joint arms, each with a parallel-jaw gripper"
ROBOT_HAND = "two I2RT YAM 6-joint arms, each with a 22-joint five-fingered hand (Sharpa Wave)"


def _np(x):
    x = x.torch if hasattr(x, "torch") else x
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def quat_to_R(q, order="xyzw"):
    x, y, z, w = (q[0], q[1], q[2], q[3]) if order == "xyzw" else (q[1], q[2], q[3], q[0])
    n = (x * x + y * y + z * z + w * w) ** 0.5
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def png_bytes(arr):
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(b, format="PNG", compress_level=1)
    return b.getvalue()


def composite(images):
    """The three cameras in one picture: top camera above, left and right wrist cameras below."""
    from PIL import Image, ImageDraw
    top = Image.fromarray(images["top_cam"])
    w, h = top.size
    out = Image.new("RGB", (w, h + h // 2), (0, 0, 0))
    out.paste(top, (0, 0))
    for i, c in enumerate(("left_cam", "right_cam")):
        out.paste(Image.fromarray(images[c]).resize((w // 2, h // 2)), (i * (w // 2), h))
    d = ImageDraw.Draw(out)
    for xy, s in (((6, 4), "top_cam"), ((6, h + 4), "left_cam"), ((w // 2 + 6, h + 4), "right_cam")):
        d.text(xy, s, fill=(255, 255, 0))
    return np.array(out)


class IsaacSim:
    """The benchmark's own embodiment (yam_arena.inspect_embodiment.YamArenaEmbodiment), stepped one control tick at a time."""

    def __init__(self, task, instruction, jitter, depth, hand=None):
        import yam_arena.constants as C
        C.CAM_RENDER_HEIGHT, C.CAM_RENDER_WIDTH = RENDER_H, RENDER_W          # before the modules that copy them are imported
        self.H = _hand_module(hand)
        if self.H:
            self.H.install(_patch_on_import)
        self.hd = os.environ.get("DEXBENCH_YAM_HD_VIDEO") == "1"
        if self.hd:
            _patch_on_import("yam_arena.embodiment", _add_record_cam)
        if depth:
            _patch_on_import("yam_arena.embodiment", _add_depth)        # that module needs the Kit app, which starts at the first reset
        from inspect_robots import Scene
        from inspect_robots.types import Action
        from yam_arena.inspect_embodiment import YamArenaEmbodiment
        kw = {} if jitter is None else {"object_jitter": float(jitter)}
        self.emb = YamArenaEmbodiment(task=task, control_hz=CONTROL_HZ, cam_width=RENDER_W, cam_height=RENDER_H, **kw)
        _tolerant_asset_fix()
        self.Action, self.scene = Action, Scene(id="dex_agent_bench", instruction=instruction)
        self.palm_cams = bool(self.H) and self.H.move_wrist_cameras(self.emb)     # before the simulator is built (first reset)
        self.task, self.rig, self.depth_on = self.emb.task, self.emb.rig, depth
        self.low, self.high = np.asarray(self.emb._low, float), np.asarray(self.emb._high, float)
        self.W = 7                                                            # numbers per arm: 6 joints + what it carries
        if self.H:
            lo, hi = self.H.limits()
            self.low, self.high = np.r_[self.low[:6], lo, self.low[7:13], lo], np.r_[self.high[:6], hi, self.high[7:13], hi]
            self.W = 6 + self.H.N_HAND
            self.pads_aliased = self.H.alias_titration_pads()
            self._hand_ids = None
        self.tac = self.H.tactile_mode() if self.H else None                # None, "obs" or "force"
        self.touch = None                                                     # the last control tick's fingertip forces
        self.bases = {s: tuple(float(v) for v in self.rig.bases[s]) for s in SIDES}
        self.q = None

    def reset(self, seed):
        if self.H:
            self.H.set_targets(np.zeros(self.H.N_HAND), np.zeros(self.H.N_HAND))
            if self.tac == "force":
                self.H.reset_force()
        out = self._pack(self.emb.reset(self.scene, seed=seed), {}, False)
        if self.tac:
            self.touch = self.H.take_tactile()
        return out

    def step(self, target):
        target = np.asarray(target, dtype=np.float64)
        if self.H:                                                            # the adapter's own 14 numbers; the fingers go beside them
            W = self.W
            self.H.set_targets(target[6:W], target[W + 6:2 * W])
            target = np.r_[target[:6], 1.0, target[W:W + 6], 1.0]
            if self.tac == "force" and self.touch is not None:               # the force loop's feedforward torque, once per tick
                from yam_arena import ik
                for k, s in enumerate(SIDES):
                    if self.H.tracker(s).active():
                        R = np.asarray(ik.tcp_pose(self.q[k * W:k * W + 6], self.bases[s])[1], float)
                        self.H.update_feedforward(s, self.q[k * W + 6:(k + 1) * W], R, self.touch[s]["force"])
        r = self.emb.step(self.Action(data=target))
        if self.tac:
            self.touch = self.H.take_tactile()
        out = self._pack(r.observation, dict(r.info or {}), bool(r.terminated and r.termination_reason == "success"))
        if (r.terminated or getattr(r, "truncated", False)) and not out["success"]:      # a task file ended the episode itself
            out["terminated"] = str(r.termination_reason or getattr(r, "truncation_reason", None) or "terminated")
        return out

    def _cam(self, name):
        return self.emb._base.scene[name]

    def _art(self, side):
        return self.emb._base.scene[f"{side}_robot"]

    def _hand_q(self, side):
        if self._hand_ids is None:
            self._hand_ids = {s: list(self._art(s).find_joints(list(self.H.HAND_JOINTS), preserve_order=True)[0]) for s in SIDES}
        return _np(self._art(side).data.joint_pos)[0][self._hand_ids[side]].astype(float)

    def body_check(self, q):
        """Self-test: how far the simulated link origins are from where the description's kinematics put them (m)."""
        origin, W, out = _np(self.emb._base.scene.env_origins)[0], self.W, {}
        for k, s in enumerate(SIDES):
            art = self._art(s)
            names = list(art.body_names)
            pose = _np(art.data.body_link_pose_w)[0]
            want = self.H.link_positions(s, q[k * W:k * W + 6], q[k * W + 6:(k + 1) * W], self.bases[s])
            out[s] = {b: round(float(np.linalg.norm(pose[names.index(b), :3] - origin - p)), 5) if b in names else None for b, p in want.items()}
        return out

    def efforts(self):
        """Self-test: the largest applied joint torque per arm (N m), if the simulator reports it."""
        out = {}
        for s in SIDES:
            try:
                art = self._art(s)
                tau = np.abs(_np(art.data.applied_torque)[0])
                out[s] = {n: round(float(t), 3) for n, t in zip(art.joint_names, tau) if n.startswith("joint")}
            except Exception as e:
                out[s] = f"{type(e).__name__}: {e}"
        return out

    def _pack(self, obs, info, success):
        q = np.asarray(obs.state["joint_pos"], float)
        if self.H:
            q = np.r_[q[:6], self._hand_q("left"), q[7:13], self._hand_q("right")]
        self.q = q
        out = {"q": q, "images": {c: np.asarray(obs.images[c]) for c in CAMERAS}, "info": info, "success": success}
        if self.hd:
            out["record"] = np.ascontiguousarray(_np(self._cam("overview_cam").data.output["rgb"])[0][..., :3], dtype=np.uint8)
        if self.depth_on:
            out["depth"] = {}
            for c in CAMERAS:
                d = _np(self._cam(c).data.output["distance_to_image_plane"])[0]
                out["depth"][c] = np.nan_to_num(d.reshape(d.shape[0], d.shape[1]), nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def camera_poses(self):
        """Camera position and rotation (columns: image right, image down, optical axis) in the world frame, from the
        adapter's own rig definition: the top camera is fixed in the world, each wrist camera in its `gripper` link."""
        from yam_arena import ik
        from yam_arena.urdf import quat_xyzw_to_matrix
        TCP_OFFSET = ik.TCP_OFFSET
        out = {"top_cam": _ros_pose(np.asarray(self.rig.top_cam.pos, float), quat_xyzw_to_matrix(np.asarray(self.rig.top_cam.rot_xyzw, float)), self.rig.top_cam.convention)}
        for s, i in (("left", 0), ("right", self.W)):
            cam = self.rig.wrist_cams[s]
            tcp, Rg = ik.tcp_pose(self.q[i:i + 6], self.bases[s])
            origin = np.asarray(tcp) - np.asarray(Rg) @ np.asarray(TCP_OFFSET)          # the gripper link's origin
            out[f"{s}_cam"] = _ros_pose(origin + np.asarray(Rg) @ np.asarray(cam.pos, float), np.asarray(Rg) @ quat_xyzw_to_matrix(np.asarray(cam.rot_xyzw, float)), cam.convention)
        return out

    def camera_intrinsics(self):
        out = {}
        for c, cam in (("top_cam", self.rig.top_cam), ("left_cam", self.rig.wrist_cams["left"]), ("right_cam", self.rig.wrist_cams["right"])):
            L = cam.lens.resized(RENDER_W, RENDER_H)
            out[c] = {"fx": float(L.fx), "fy": float(L.fy), "cx": float(L.cx), "cy": float(L.cy), "width": RENDER_W, "height": RENDER_H}
        return out

    def simulator_cameras(self):
        """What Isaac itself reports for the cameras (for the run's server_info.json; nothing depends on it)."""
        out = {}
        try:
            origin = _np(self.emb._base.scene.env_origins)[0]
            for c in CAMERAS:
                d = self._cam(c).data
                out[c] = {"pos_w": (_np(d.pos_w)[0] - origin).tolist(), "quat_w_ros_raw": _np(d.quat_w_ros)[0].tolist(), "K": _np(d.intrinsic_matrices)[0].tolist()}
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
        return out

    def calibrate_quat_order(self, obs):
        """Check of the camera calibration given to the agent: the share of the top camera's depth pixels that,
        unprojected with it, land within 1 cm of the table top."""
        if not self.depth_on:
            return None
        K, pose, z = self.camera_intrinsics()["top_cam"], self.camera_poses()["top_cam"], obs["depth"]["top_cam"]
        v, u = np.mgrid[0:RENDER_H:8, 0:RENDER_W:8]
        zz = z[v, u]
        P = np.stack([(u - K["cx"]) / K["fx"] * zz, (v - K["cy"]) / K["fy"] * zz, zz], axis=-1)[zz > 0]
        world = P @ np.asarray(pose["R"]).T + np.asarray(pose["pos"])
        return {"pixels_with_depth": int(len(world)), "share_on_table_top": float(np.mean(np.abs(world[:, 2] - self.task.table_top) < 0.01)) if len(world) else 0.0,
                "median_z": float(np.median(world[:, 2])) if len(world) else None, "table_top_z": float(self.task.table_top)}


def _hand_module(hand):
    if not hand:
        return None
    if hand != "sharpa":
        raise ValueError(f"DEXBENCH_YAM_HAND={hand!r}: only 'sharpa' is known")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import yam_sharpa
    return yam_sharpa


def _ros_pose(pos, R, convention):
    """A camera pose given in Isaac Lab's `convention` as {"pos", "R"} with R's columns image right, image down, optical axis."""
    to_ros = {"ros": np.eye(3), "opengl": np.diag([1.0, -1.0, -1.0]), "world": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])}[convention]
    return {"pos": np.asarray(pos, float).tolist(), "R": (np.asarray(R, float) @ to_ros).tolist()}


def _tolerant_asset_fix():
    """Many task folders ship `arena_assets_fix`, which rewrites the download path of every asset in Arena's library and
    reads each asset's `usd_path` to do so. For the library's Lightwheel assets that read is a call to Lightwheel's web
    service, and when the service is down (HTTP 504 on 2026-12-02) the whole scene import fails, although the task uses
    none of those assets. Here an asset whose path cannot be read is left as it is."""
    fix = sys.modules.get("arena_assets_fix")
    if fix is None or getattr(fix, "_bench_tolerant", False):
        return

    def patch_registry(registry_cls):
        changed, skipped = 0, []
        for name, asset in registry_cls()._components.items():
            try:
                old = getattr(asset, "usd_path", None)
            except Exception as e:
                skipped.append(f"{name} ({type(e).__name__})"); continue
            new = fix._to_production(old)
            if new is not old:
                asset.usd_path = new; changed += 1
        if skipped:
            print(f"[yam_server] arena_assets_fix: {len(skipped)} library assets left untouched, their path could not be read: {skipped[:8]}", flush=True)
        return changed
    fix.patch_registry, fix._bench_tolerant = patch_registry, True


REC_W, REC_H = 1920, 1080                       # the recording-only camera of DEXBENCH_YAM_HD_VIDEO=1 (the agent never gets it)
REC_EYE, REC_LOOKAT = (1.25, -0.75, 1.35), (0.18, 0.0, 0.8)      # yam_arena's window view: in front of the table, to the right of the arms


def _add_record_cam(module):
    """The adapter's optional overview camera, made a 1920x1080 camera at the window view."""
    orig = module.BimanualYamEmbodiment._camera_cfg
    f = np.subtract(REC_LOOKAT, REC_EYE); f = f / np.linalg.norm(f)
    left = np.cross([0.0, 0.0, 1.0], f); left /= np.linalg.norm(left)
    R = np.column_stack([f, left, np.cross(f, left)])                  # "world" convention: forward +x, up +z
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3.0
    quat = tuple(float(v) for v in np.linalg.eigh(K)[1][:, -1])       # x, y, z, w

    def with_record(self_, height, width, overview):
        cfg = orig(self_, height, width, True)
        c = cfg.overview_cam
        c.height, c.width = REC_H, REC_W
        c.offset = module.CameraCfg.OffsetCfg(pos=REC_EYE, rot=quat, convention="world")
        return cfg
    module.BimanualYamEmbodiment._camera_cfg = with_record


def _add_depth(module):
    orig = module.BimanualYamEmbodiment._camera_cfg

    def with_depth(self_, height, width, overview):
        cfg = orig(self_, height, width, overview)
        for c in CAMERAS:
            getattr(cfg, c).data_types = ["rgb", "distance_to_image_plane"]
        return cfg
    module.BimanualYamEmbodiment._camera_cfg = with_depth


def _patch_on_import(name, patch):
    """Run patch(module) right after `name` is first imported."""
    import importlib.abc, importlib.util

    class Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module); patch(module)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Hook())


class StubSim:
    """No simulator: joints jump to their targets and the cameras are grey. For testing the server without a GPU."""

    def __init__(self, task, instruction, jitter, depth, hand=None):
        from yam_arena import ik, task_file
        self.task = task_file.load(task) if task else None
        self.rig = None
        self.H = _hand_module(hand)
        self.low, self.high, self.W = np.r_[ik.LOWER, 0.0, ik.LOWER, 0.0], np.r_[ik.UPPER, 1.0, ik.UPPER, 1.0], 7
        self.q0 = np.r_[READY, 1.0, READY, 1.0]
        if self.H:
            ik.TCP_OFFSET = self.H.TOOL_OFFSET
            lo, hi = self.H.limits()
            self.low, self.high, self.W = np.r_[ik.LOWER, lo, ik.LOWER, lo], np.r_[ik.UPPER, hi, ik.UPPER, hi], 6 + self.H.N_HAND
            self.q0 = np.r_[READY, np.zeros(self.H.N_HAND), READY, np.zeros(self.H.N_HAND)]
            self.pads_aliased = False
        self.tac = self.H.tactile_mode() if self.H else None
        self.touch = {s: {"force": np.zeros((5, 3)), "peak": np.zeros(5)} for s in SIDES} if self.tac else None
        if self.tac == "force":
            self.H.reset_force()
        self.bases = {"left": (0.0, 0.305, 0.75), "right": (0.0, -0.305, 0.75)}
        self.depth_on, self.n = depth, 0
        self.q = self.q0.copy()

    def body_check(self, q):
        return {s: {} for s in SIDES}

    def efforts(self):
        return {}

    def _pack(self):
        img = {c: np.full((RENDER_H, RENDER_W, 3), 90 + 40 * i, np.uint8) for i, c in enumerate(CAMERAS)}
        out = {"q": self.q.copy(), "images": img, "info": {"score": min(1.0, self.n / 200.0)}, "success": False}
        if self.depth_on:
            out["depth"] = {c: np.full((RENDER_H, RENDER_W), 0.5, np.float32) for c in CAMERAS}
        return out

    def reset(self, seed):
        self.q = self.q0.copy(); self.n = 0
        if self.H and self.tac == "force":
            self.H.reset_force()
        return self._pack()

    def step(self, target14):
        self.q = np.asarray(target14, float).copy(); self.n += 1
        if self.tac == "force":                                               # nothing to touch here: a finger with a force target closes
            W = self.W
            for k, s in enumerate(SIDES):
                tr, off = self.H.tracker(s), np.zeros(self.H.N_HAND)
                for _ in range(12):
                    off = tr.update(DT / 12, np.zeros(5))
                self.q[k * W + 6:(k + 1) * W] = np.clip(self.q[k * W + 6:(k + 1) * W] + off, self.low[6:W], self.high[6:W])
        return self._pack()

    def camera_poses(self):
        h = 0.5 ** 0.5
        return {c: {"pos": [-0.2, 0.0, 1.2], "R": [[0, h, h], [-1, 0, 0], [0, -h, h]]} for c in CAMERAS}

    def camera_intrinsics(self):
        return {c: {"fx": 465.0, "fy": 465.0, "cx": RENDER_W / 2, "cy": RENDER_H / 2, "width": RENDER_W, "height": RENDER_H} for c in CAMERAS}

    def calibrate_quat_order(self, obs):
        return None

    def simulator_cameras(self):
        return {}


class Server:
    def __init__(self):
        e = os.environ
        self.dir = Path(e["DEXBENCH_TRIAL_DIR"]); self.dir.mkdir(parents=True, exist_ok=True)
        self.instruction = e.get("DEXBENCH_INSTRUCTION", "")
        self.seed = int(e.get("DEXBENCH_SEED", "1"))
        self.limit = float(e.get("DEXBENCH_EPISODE_SIM_TIME", "45"))
        self.key = e.get("DEXBENCH_RUNNER_KEY", "")
        self.allow_demo = e.get("DEXBENCH_YAM_ALLOW_DEMO") == "1"
        depth = e.get("DEXBENCH_YAM_DEPTH", "0") == "1"
        jitter = e.get("DEXBENCH_YAM_JITTER")
        cls = StubSim if e.get("DEXBENCH_YAM_STUB") == "1" else IsaacSim
        self.hand = e.get("DEXBENCH_YAM_HAND") or None
        self.sim = cls(e.get("DEXBENCH_YAM_TASK"), self.instruction, jitter, depth, self.hand)
        from yam_arena import ik
        self.ik, self.H, self.W = ik, self.sim.H, self.sim.W
        self.tac = getattr(self.sim, "tac", None)
        self.peak = {s: np.zeros(5) for s in SIDES}              # largest fingertip force since the last motion command began
        self.trace = []
        self.off = {"left": 0, "right": self.W}                 # where each arm's numbers start in a target or state vector
        self.end = "hand" if self.H else "gripper"
        self.robot = ROBOT_HAND if self.H else ROBOT_GRIPPER
        hold = getattr(self.sim.task, "success_hold_s", 1.0) if self.sim.task is not None else 1.0
        self.done_hold = max(DONE_HOLD_S, float(hold) + 1.0)     # long enough for the task file's success to register
        self.terminated = None
        self.n_ep = max(1, int(e.get("DEXBENCH_YAM_EPISODES", "1")))      # episodes of one session, each from the same starting scene
        self.ep, self.ep_results, self.ep_wall0 = 1, [], None
        self.obs = self.sim.reset(self.seed)
        self.calibration = self.sim.calibrate_quat_order(self.obs)
        self.target = np.clip(self.obs["q"], self.sim.low, self.sim.high)        # per arm: 6 joints, then the gripper (1) or the hand (22)
        self.t, self.ticks, self.calls = 0.0, 0, 0
        self.ended, self.result, self.t_first, self.note_text = None, None, None, ""
        self.score, self.success = float(self.obs["info"].get("score", 0.0)), False
        self.t0 = time.time()
        self.log = open(self.dir / "steps.jsonl", "a")
        self.video, self.video_hd, self.frames = None, None, 0
        self._frame()
        self.rec = None
        if e.get("DEXBENCH_YAM_PCP_RECORD") == "1":             # the run as a Pixel Code Policy demonstration (yam_pcp.py): pcp_record.npz
            import yam_pcp
            self.rec = yam_pcp.Recorder(self)
        from PIL import Image
        Image.fromarray(composite(self.obs["images"])).save(self.dir / "server_obs_0000.png")
        (self.dir / "server_obs_0000.txt").write_text("Instruction: " + self.instruction + "\n" + self.state_text())
        (self.dir / "server_info.json").write_text(json.dumps({"camera_check": self.calibration, "depth": self.sim.depth_on,
                                                                "camera_intrinsics": self.sim.camera_intrinsics(), "camera_poses": self.sim.camera_poses(),
                                                                "simulator_cameras": self.sim.simulator_cameras(), "bases": self.sim.bases,
                                                                "done_hold_s": self.done_hold, "robot": self.robot, "hand": self.hand,
                                                                **({"tool_offset_in_wrist_frame": list(self.H.TOOL_OFFSET), "titration_pads_aliased": self.sim.pads_aliased, "tactile": self.tac,
                                                                    **({"force_control": dict(self.H.tracker("left").p)} if self.tac == "force" else {}), "wrist_cameras": "palm side, in-hand view" if getattr(self.sim, "palm_cams", False) else "benchmark mount, behind the back of the hand",
                                                                    **({"wrist_camera_mount": {"pos_in_wrist_frame": list(self.H.PALM_CAM_POS), "look_at": list(self.H.PALM_CAM_LOOK_AT)}} if getattr(self.sim, "palm_cams", False) else {}),
                                                                    "body_check_at_reset_m": self.sim.body_check(self.obs["q"])} if self.H else {})}, indent=1))

    # ---- recording ----
    def _frame(self):
        """One video frame per control tick (20 fps), so a second of video is a second of simulated time."""
        from PIL import Image, ImageDraw
        img = Image.fromarray(composite(self.obs["images"]))
        bar = Image.new("RGB", (img.width, img.height + 36), (14, 14, 18)); bar.paste(img, (0, 0))
        d = ImageDraw.Draw(bar)
        head = (f"episode {self.ep}/{self.n_ep}   " if self.n_ep > 1 else "") + f"t {self.t:6.2f} s / {self.limit:.0f} s   score {self.score:.2f}" + ("   SUCCESS" if self.success else "") + (f"   [{self.ended}]" if self.ended else "")
        d.text((8, img.height + 4), head, fill=(235, 238, 245)); d.text((8, img.height + 19), self.note_text[:100], fill=(150, 158, 172))
        if self.video is None:
            import imageio
            self.video = imageio.get_writer(str(self.dir / "rollout.mp4"), fps=int(CONTROL_HZ), codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                            output_params=["-crf", "28", "-preset", "veryfast", "-movflags", "+faststart"])
        self.video.append_data(np.array(bar)); self.frames += 1
        rec = self.obs.get("record")
        if rec is not None:                                    # rollout_hd.mp4: the recording camera above, the agent's three views below
            from PIL import ImageFont
            H, W = rec.shape[:2]
            hd = Image.new("RGB", (W, H + W * 9 // 48 + 56), (14, 14, 18)); hd.paste(Image.fromarray(rec), (0, 0))
            for k, c in enumerate(CAMERAS):
                hd.paste(Image.fromarray(self.obs["images"][c]).resize((W // 3, W * 9 // 48), Image.LANCZOS), (k * (W // 3), H))
            try:
                font = ImageFont.load_default(size=22)
            except TypeError:
                font = ImageFont.load_default()
            d = ImageDraw.Draw(hd)
            for k, c in enumerate(CAMERAS):
                d.text((k * (W // 3) + 10, H + 6), c, fill=(255, 255, 0), font=font)
            d.text((12, H + W * 9 // 48 + 2), head, fill=(235, 238, 245), font=font); d.text((12, H + W * 9 // 48 + 28), self.note_text[:140], fill=(150, 158, 172), font=font)
            if self.video_hd is None:
                import imageio
                self.video_hd = imageio.get_writer(str(self.dir / "rollout_hd.mp4"), fps=int(CONTROL_HZ), codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                                                   output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"])
            self.video_hd.append_data(np.array(hd))

    def _log(self, entry):
        self.log.write(json.dumps({"episode": self.ep, "phase": "test", "t": round(self.t, 3), "wall": round(time.time() - (self.t_first or time.time()), 1),
                                   "ts": round(time.time(), 2), "step": self.ticks, "call": self.calls, **entry}) + "\n"); self.log.flush()

    # ---- stepping ----
    def _left(self):
        return max(0.0, self.limit - self.t)

    def _tick(self, target):
        self.obs = self.sim.step(target)
        self.t += DT; self.ticks += 1
        if self.ticks == 1 or self.ticks % 200 == 0:
            print(f"[yam_server] tick {self.ticks}  sim {self.t:.1f} s  wall {time.time() - self.t0:.0f} s since ready", flush=True)
        info = self.obs["info"]
        if "score" in info:
            self.score = float(info["score"])
        if self.obs["success"]:
            self.success, self.score = True, 1.0
        if self.obs.get("terminated"):
            self.terminated = self.obs["terminated"]
        if self.tac:
            tch = self.sim.touch
            for s in SIDES:
                self.peak[s] = np.maximum(self.peak[s], tch[s]["peak"])
            self.trace.append([round(float(v), 2) for s in SIDES for v in np.linalg.norm(tch[s]["force"], axis=1)])
        if self.rec is not None:
            self.rec.tick(target)
        if getattr(self, "_diag", None):                    # replay(): a diagnostic hook, called after every tick
            self._diag(self)
        self._frame()

    def _run(self, goals, note, extra=None):
        """Step through a list of targets, one per tick; ends the episode on success or when the time is used up."""
        v0, t0, n = self.frames / CONTROL_HZ, self.t, 0
        planned = len(goals) if hasattr(goals, "__len__") else None
        if note:
            self.note_text = note
        self.peak, self.trace = {s: np.zeros(5) for s in SIDES}, []
        for g in goals:
            if self.ended or self._left() < DT - 1e-9:
                break
            self.target = np.clip(g, self.sim.low, self.sim.high)
            self._tick(self.target); n += 1
            if self.success or self.terminated:
                break
        self._log({"cmd": [float(x) for x in self.target], "ticks": n, "duration": round(self.t - t0, 3), "note": note, "score": round(self.score, 4),
                   "v0": round(v0, 3), "v1": round(self.frames / CONTROL_HZ, 3), **(extra or {}), **self._touch_log()})
        out = {"completed": n == planned if planned is not None else True, "ticks": n}
        if self.success:
            out.update(self._end("success"))
        elif self.terminated:
            out.update(self._end("terminated: " + self.terminated))
        elif self._left() < DT - 1e-9:
            out.update(self._end("time_budget_exhausted"))
        return out

    def _touch_log(self):
        """For steps.jsonl: the fingertip forces of the command just run (per tick: left thumb..pinky, right thumb..pinky, N)."""
        if not self.tac:
            return {}
        out = {"touch": {"peak_N": {s: np.round(self.peak[s], 2).tolist() for s in SIDES}, "per_tick_N": self.trace}}
        if self.tac == "force":
            out["force_targets"] = {s: dict(self.H.tracker(s).target) for s in SIDES if self.H.tracker(s).active()}
            out["force_status"] = {s: self.H.tracker(s).status() for s in SIDES if self.H.tracker(s).active()}
        return out

    def _end(self, reason, extra=None):
        if self.ended:
            return {"episode_over": True, "ended": True, "message": self._message()}
        if reason in ("done", "give_up"):                      # hold the pose so a success that needs to persist can register
            for _ in range(int(round(min(self.done_hold, self._left()) / DT))):
                self._tick(self.target)
                if self.success or self.terminated:
                    break
        self.ended = reason
        if self.rec is not None:
            self.rec.save()
        self.result = {"reason": reason, "episode": self.ep, "success": bool(self.success), "score": round(float(self.score), 4), "sim_time": round(self.t, 2), "steps": self.ticks,
                       "commands": self.calls, "wall_s": round(time.time() - (self.ep_wall0 or self.t_first or time.time()), 1), "seed": self.seed,
                       "instruction": self.instruction, "side": "bimanual", "robot": self.robot, **({"tactile": self.tac} if self.tac else {}), **(extra or {})}
        self.ep_results.append(self.result)
        self._frame()
        for _ in range(int(CONTROL_HZ)):                      # 1 s on the verdict
            self._frame()
        self._log({"episode_end": reason, "success": bool(self.success), "score": self.result["score"], "seed": self.seed})
        (self.dir / f"result_e{self.ep:02d}.json").write_text(json.dumps(self.result, indent=1))
        R = self.ep_results                                   # result.json: the last episode's fields, and every episode's in lists
        (self.dir / "result.json").write_text(json.dumps({**self.result, "score": round(sum(r["score"] for r in R) / self.n_ep, 4),
                                                           "success": len(R) == self.n_ep and all(r["success"] for r in R),
                                                           "protocol_version": 2, "n_episodes": self.n_ep, "episodes_run": len(R), "episode_seeds": [self.seed] * len(R),
                                                           "episode_success": [r["success"] for r in R], "episode_score": [r["score"] for r in R],
                                                           "episode_reason": [r["reason"] for r in R], "episode_sim_time": [r["sim_time"] for r in R],
                                                           "episode_wall_s": [r["wall_s"] for r in R], "test_seeds": [self.seed] * len(R),
                                                           "test_success": [r["success"] for r in R], "practice_sim_time": 0.0, "episode_phase": ["test"] * len(R)}, indent=1))
        if self.ep >= self.n_ep or reason == "session_ended":
            self.video.close()
            if self.video_hd is not None:
                self.video_hd.close()
            return {"episode_over": True, "ended": True, "message": self._message()}
        return self._next_episode()

    def _next_episode(self):
        """The same scene again from its starting state, in the same session (and the same video)."""
        r = self.result
        head = f"Episode {self.ep} of {self.n_ep} is over ({r['reason']}): score {r['score']:.2f}" + (", success." if r["success"] else ".")
        self.ep += 1
        self.obs = self.sim.reset(self.seed)
        self.target = np.clip(self.obs["q"], self.sim.low, self.sim.high)
        self.t, self.terminated, self.ended, self.success, self.note_text = 0.0, None, None, False, ""
        self.score = float(self.obs["info"].get("score", 0.0))
        self.peak, self.trace, self.ep_wall0 = {s: np.zeros(5) for s in SIDES}, [], time.time()
        self._frame()
        head += (f"\nEpisode {self.ep} of {self.n_ep} starts now: the scene and the robot are back in their starting state, with {self.limit:.0f} s of simulated time."
                 + (" Fingertip force targets are off." if self.tac == "force" else ""))
        obs = self.observe(True)
        return {**obs, **self.budget(), "message": head, "text": head + "\n\n" + obs["text"], "episode_over": True, "ended": False}

    def _message(self):
        r = self.result
        if self.n_ep > 1:
            return (f"Episode {r['episode']} of {self.n_ep} is over ({r['reason']}): score {r['score']:.2f}" + (", success." if r["success"] else ".") +
                    " The session's episodes are finished: scores " + ", ".join(f"{x['score']:.2f}" for x in self.ep_results) + ". No further motion is possible.")
        return f"The episode is over ({r['reason']}): score {r['score']:.2f}" + (", success." if r["success"] else ".") + " No further motion is possible."

    def finalize(self, key):
        if not self.key or key != self.key:
            return {"error": "not permitted"}
        if not self.ended:
            self._end("session_ended")
        return {"ok": True, "result": self.result}

    def demo(self, key):
        """Runner only, and only in a server started for it: play the task file's own scripted demo through this server
        (checks the whole path without an agent). As yam_arena.scripted does, the plan is asked for one action per tick."""
        if not self.allow_demo or not self.key or key != self.key:
            return {"error": "not permitted"}
        if self.H:
            return {"error": "the task files' demos are written for the parallel gripper; use selftest"}
        from yam_arena.demo import ArmPlan
        task = self.sim.task
        if task is None or task.demo is None:
            return {"error": "the task file has no demo()"}
        self.t_first = self.t_first or time.time()
        plans = {arm: ArmPlan(list(w), self.sim.bases[arm]) for arm, w in dict(task.demo()).items()}
        end = max((p.duration for p in plans.values()), default=0.0) + self.done_hold

        def goals():
            t = 0.0
            while t < end:
                t += DT
                yield np.concatenate([plans[a].action7(t)[0] if a in plans else np.r_[READY, 1.0] for a in SIDES])
        self.calls += 1
        out = self._run(goals(), "scripted demo of the task file")
        if not self.ended:
            out.update(self._end("done"))
        return {**out, "result": self.result}

    def replay(self, key, path, diag=None):
        """Runner only (as demo): play the joint targets logged in another run's steps.jsonl through this server, one logged
        command after another with its tick count, and its fingertip force targets, to see how the task's scorer judges
        that motion. Joint-target commands are reproduced exactly; a Cartesian move is replayed as a straight line in
        joint space to its logged end pose (the log has no waypoints), so it is close, not identical. `diag`: a Python
        file run once with `server` in scope; if it defines tick(server), that is called after every tick."""
        if not self.allow_demo or not self.key or key != self.key:
            return {"error": "not permitted"}
        entries = [json.loads(l) for l in open(path) if l.strip()]
        if diag:
            ns = {"server": self}
            exec(compile(open(diag).read(), diag, "exec"), ns)
            self._diag = ns.get("tick")
        self.t_first = self.t_first or time.time()
        n_cmd = 0
        for e in entries:
            if self.ended or e.get("episode", 1) != 1:
                break
            if "set_fingertip_force" in e and self.tac == "force":
                for side, tg in e["set_fingertip_force"].items():
                    self.H.tracker(side).set_targets(tg)
                self._log({"set_fingertip_force": e["set_fingertip_force"], "v0": round(self.frames / CONTROL_HZ, 3), "v1": round(self.frames / CONTROL_HZ, 3)})
            elif "cmd" in e and e.get("ticks"):
                goal, n, start = np.asarray(e["cmd"], float), int(e["ticks"]), self.target.copy()
                if goal.shape != start.shape:
                    return {"error": f"the log has {goal.size} joint targets per command, this robot takes {start.size}"}
                goal = np.where(np.isnan(goal), start, goal)        # NaN: leave that joint where it is (converted demos use it for the idle arm)
                self.calls += 1; n_cmd += 1
                self._run([start + (i + 1) / n * (goal - start) for i in range(n)], e.get("note") or "", {"replay_of_call": e.get("call"), **({"cartesian": e["cartesian"]} if e.get("cartesian") else {})})
        out = {"replayed_commands": n_cmd}
        if not self.ended:
            out.update(self._end("done"))
        return {**out, "result": self.result}

    def policy(self, key, bundle, config, runtime):
        """Runner only (as demo): run a written Pixel Code Policy (a folder with policy.py, manifest.json and fitted
        parameters) to the end of the episode with no agent: yam_pcp.run_policy. `config`: the task_config.json of the
        method's generic runtime; `runtime`: the folder holding that runtime (pcp_runtime.py and pixel_policy/)."""
        if not self.allow_demo or not self.key or key != self.key:
            return {"error": "not permitted"}
        if not self.H:
            return {"error": "the policy runner is written for the hand layout (YAM58)"}
        import yam_pcp
        self.t_first = self.t_first or time.time()
        st = yam_pcp.run_policy(self, bundle, config, runtime)
        (self.dir / "policy_run.json").write_text(json.dumps(st, indent=1))
        if not self.ended:
            if st["error"]:
                self._end("give_up", {"give_up_reason": "policy error: " + st["error"]})
            else:
                self._end("done", {"summary": "the policy " + ("declared the episode finished" if st["terminal"] else "used its step budget")})
        return {"policy": st, "result": self.result}

    # ---- what the agent sees ----
    def _tcp(self, side, q=None):
        i = self.off[side]
        q = self.obs["q"][i:i + 6] if q is None else np.asarray(q, float)
        p, R = self.ik.tcp_pose(q, self.sim.bases[side])
        return np.asarray(p, float), np.asarray(R, float)

    def state(self):
        q, st, W = self.obs["q"], {}, self.W
        for s in SIDES:
            i = self.off[s]
            p, R = self._tcp(s)
            st[f"{s}_arm"] = [round(float(x), 5) for x in q[i:i + 6]]
            st[f"{s}_arm_target"] = [round(float(x), 5) for x in self.target[i:i + 6]]
            if self.H:
                st[f"{s}_hand"] = [round(float(x), 4) for x in q[i + 6:i + W]]
                st[f"{s}_hand_target"] = [round(float(x), 4) for x in self.target[i + 6:i + W]]
                st[f"{s}_fingertips"] = np.round(p + self.H.tips_tool(s, q[i + 6:i + W]) @ R.T, 5).tolist()
                if self.tac:
                    tch = self.sim.touch[s]
                    st[f"{s}_fingertip_force_N"] = {f: round(float(np.linalg.norm(v)), 2) for f, v in zip(self.H.FINGERS, tch["force"])}
                    st[f"{s}_fingertip_force_vec"] = {f: np.round(v, 2).tolist() for f, v in zip(self.H.FINGERS, tch["force"])}
                    st[f"{s}_fingertip_force_peak_N"] = {f: round(float(v), 2) for f, v in zip(self.H.FINGERS, self.peak[s])}
                if self.tac == "force" and self.H.tracker(s).active():
                    st[f"{s}_force_control"] = self.H.tracker(s).status()
            else:
                st[f"{s}_gripper"] = round(float(q[i + 6]), 4); st[f"{s}_gripper_target"] = round(float(self.target[i + 6]), 4)
            st[f"{s}_tcp"] = {"pos": [round(float(x), 5) for x in p], "R": np.round(R, 5).tolist()}
        st["camera_poses"] = self.sim.camera_poses()
        return st

    def state_text(self):
        st = self.state()
        lines = []
        for s in SIDES:
            if self.H:
                tips = ", ".join(f"{f} {np.round(t, 3).tolist()}" for f, t in zip(self.H.FINGERS, st[f"{s}_fingertips"]))
                lines.append(f"{s}: tool point at {np.round(st[f'{s}_tcp']['pos'], 3).tolist()} m, arm joints {np.round(st[f'{s}_arm'], 3).tolist()}\n"
                             f"  hand joints {np.round(st[f'{s}_hand'], 2).tolist()}\n  hand targets {np.round(st[f'{s}_hand_target'], 2).tolist()}\n  fingertips (world, m): {tips}")
                if self.tac:
                    lines.append("  fingertip force (N): " + ", ".join(f"{f} {v:.2f}" for f, v in st[f"{s}_fingertip_force_N"].items())
                                 + "; peak during the last motion: " + ", ".join(f"{f} {v:.2f}" for f, v in st[f"{s}_fingertip_force_peak_N"].items()))
                if f"{s}_force_control" in st:
                    lines.append(f"  fingertip force control: {st[f'{s}_force_control']}")
                continue
            lines.append(f"{s}: tcp at {np.round(st[f'{s}_tcp']['pos'], 3).tolist()} m, gripper opening {st[f'{s}_gripper']:.2f} (target {st[f'{s}_gripper_target']:.2f}), "
                         f"joints {np.round(st[f'{s}_arm'], 3).tolist()}")
        return "\n".join(lines)

    def budget(self):
        return {"phase": "test", "episode": self.ep, "ended": bool(self.ended), "sim_time_used": round(self.t, 2), "sim_time_left": round(self._left(), 2),
                "sim_time_per_episode": self.limit, "test_episode": self.ep, "n_test_episodes": self.n_ep}

    def observe(self, images=True, depth=False):
        out = {"text": self.state_text(), "state": self.state(), "step": self.ticks, "instruction": self.instruction, "ended": bool(self.ended)}
        if self.ended:
            out["message"] = self._message()
        if images:
            out["images"] = {c: png_bytes(self.obs["images"][c]) for c in CAMERAS}
            out["composite"] = png_bytes(composite(self.obs["images"]))
        if depth:
            if not self.sim.depth_on:
                return {"error": "this run has no depth images (spec()['depth'] is False)"}
            out["depth"] = {c: np.clip(self.obs["depth"][c] * 1000.0, 0, 65535).astype(np.uint16).tobytes() for c in CAMERAS}
            out["depth_shape"] = [RENDER_H, RENDER_W]
        return out

    def spec(self):
        if self.H:
            W = self.W
            end = {"hand_joint_names": list(self.H.HAND_JOINTS), "hand_joint_lower": self.sim.low[6:W].tolist(), "hand_joint_upper": self.sim.high[6:W].tolist(),
                   "fingers": list(self.H.FINGERS), "tool_point_in_wrist_frame": list(self.H.TOOL_OFFSET),
                   "open_hand_fingertips": {s: np.round(self.H.tips_tool(s, np.zeros(self.H.N_HAND)), 4).tolist() for s in SIDES}}
            if self.tac:
                end["fingertip_force_sensing"] = True
            if self.tac == "force":
                end["fingertip_force_max_N"] = float(self.H.tracker("left").p["force_max"])
        else:
            end = {"gripper_range": [0.0, 1.0], "gripper_open_width_m": 0.094}
        return {"instruction": self.instruction, "robot": self.robot, "control_dt": DT,
                "max_command_s": MAX_COMMAND_S, "sim_time_per_episode": self.limit, "arm_joint_lower": self.sim.low[:6].tolist(),
                "arm_joint_upper": self.sim.high[:6].tolist(), **end,
                "arm_base_pos": {s: list(self.sim.bases[s]) for s in SIDES}, "table_top_z": float(self.sim.task.table_top) if self.sim.task is not None else None, "ready_joints": READY, "cameras": list(CAMERAS),
                "camera_intrinsics": self.sim.camera_intrinsics(), "image_size": [RENDER_W, RENDER_H], "depth": bool(self.sim.depth_on),
                "done_hold_s": self.done_hold, **self.budget()}

    # ---- motion ----
    def _blocked(self):
        return {"episode_over": True, "ended": True, "message": self._message(), "completed": False} if self.ended else None

    def _goal(self, targets):
        g = self.target.copy()
        for k, v in (targets or {}).items():
            v = np.asarray(v, float).reshape(-1)
            side, _, part = k.partition("_")
            if side not in SIDES or part not in ("arm", self.end):
                raise ValueError(f"unknown target {k!r}: use left_arm, right_arm, left_{self.end}, right_{self.end}")
            i = self.off[side]
            if part == "arm":
                if v.shape != (6,):
                    raise ValueError(f"{k} takes 6 joint angles, got {v.size}")
                g[i:i + 6] = v
            elif self.H:
                if v.shape != (self.H.N_HAND,):
                    raise ValueError(f"{k} takes {self.H.N_HAND} joint angles (spec()['hand_joint_names']), got {v.size}")
                g[i + 6:i + self.W] = v
            else:
                if v.shape != (1,):
                    raise ValueError(f"{k} takes one number from 0 (closed) to 1 (open)")
                g[i + 6] = v[0]
        if not np.all(np.isfinite(g)):
            raise ValueError("targets must be finite numbers")
        return np.clip(g, self.sim.low, self.sim.high)

    def _n(self, duration):
        d = float(duration)
        if not (0 < d <= MAX_COMMAND_S):
            raise ValueError(f"duration must be between {DT} and {MAX_COMMAND_S} s")
        return max(1, int(round(d / DT)))

    def command(self, targets, duration, note=""):
        if self._blocked():
            return self._blocked()
        goal, n = self._goal(targets), self._n(duration)
        start = self.target.copy()
        self.calls += 1
        out = self._run([start + (i + 1) / n * (goal - start) for i in range(n)], note)
        return {**out, "report": self.state_text(), **self.budget()}

    def move_cartesian(self, side, pos, rot, duration, gripper=None, note="", hand=None):
        if self._blocked():
            return self._blocked()
        if side not in SIDES:
            raise ValueError("side is 'left' or 'right'")
        if (hand is not None and not self.H) or (gripper is not None and self.H):
            raise ValueError(f"this robot has a {self.end} on each arm")
        n, i, W = self._n(duration), self.off[side], self.W
        q = self.target[i:i + 6].copy()
        p0, R0 = self._tcp(side, q)
        p1 = np.asarray(pos, float).reshape(3)
        R1 = R0 if rot is None else np.asarray(rot, float).reshape(3, 3)
        g0 = self.target[i + 6:i + W].copy()
        g1 = g0 if (gripper is None and hand is None) else np.asarray(gripper if hand is None else hand, float).reshape(-1)
        if g1.shape != g0.shape:
            raise ValueError(f"{self.end} takes {g0.size} number(s), got {g1.size}")
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(R1)) and np.all(np.isfinite(g1))):
            raise ValueError(f"pos, rot and {self.end} must be finite numbers")
        if abs(np.linalg.det(R1) - 1.0) > 1e-2 or not np.allclose(R1 @ R1.T, np.eye(3), atol=1e-2):
            raise ValueError("rot must be a 3x3 rotation matrix")
        goals, stopped = [], None
        for k in range(1, n + 1):
            s = k / n
            R = self.ik.slerp_matrix(R0, R1, s)
            q_new, pe, re = self.ik.solve(p0 + s * (p1 - p0), self.ik.matrix_to_quat_xyzw(R), q_init=q, base_pos=self.sim.bases[side], iters=60)
            if not (pe <= 0.01 and re <= 0.15) or not np.all(np.isfinite(q_new)):
                stopped = f"the line is not reachable beyond {100 * (k - 1) / n:.0f}% of the way (position error {pe * 100:.1f} cm, rotation error {re:.2f} rad)"
                break
            q = q_new
            g = self.target.copy(); g[i:i + 6] = q; g[i + 6:i + W] = g0 + s * (g1 - g0)
            goals.append(g)
        self.calls += 1
        out = self._run(goals, note, {"cartesian": {"side": side, "pos": p1.tolist()}}) if goals else {"completed": False, "ticks": 0}
        if stopped:
            out["completed"] = False; out["stopped"] = stopped
        return {**out, "report": self.state_text(), **self.budget()}

    def ik_op(self, side, pos, rot=None, q0=None):
        if side not in SIDES:
            raise ValueError("side is 'left' or 'right'")
        i = self.off[side]
        seeds = [np.asarray(q0, float)] if q0 is not None else [self.target[i:i + 6], np.asarray(READY)]
        if side not in SIDES:
            raise ValueError("side is 'left' or 'right'")
        if not np.all(np.isfinite(np.asarray(pos, float))) or (rot is not None and not np.all(np.isfinite(np.asarray(rot, float)))):
            raise ValueError("pos and rot must be finite numbers")
        quat = None if rot is None else self.ik.matrix_to_quat_xyzw(np.asarray(rot, float).reshape(3, 3))
        best = None
        for s in seeds:
            q, pe, re = self.ik.solve(np.asarray(pos, float), quat, q_init=s, base_pos=self.sim.bases[side])
            if best is None or pe + 0.1 * re < best[1] + 0.1 * best[2]:
                best = (q, pe, re)
            if pe < 0.002 and re < 0.03:
                break
        q, pe, re = best
        return {"arm_q": [float(x) for x in q], "position_error_m": float(pe), "orientation_error_rad": float(re), "reachable": bool(pe < 0.002 and re < 0.03),
                "limit_margin_rad": float(np.min(np.minimum(q - self.ik.LOWER, self.ik.UPPER - q))),
                "joint_travel_rad": float(np.max(np.abs(q - self.target[i:i + 6])))}

    def fk_op(self, side, arm_q):
        if side not in SIDES or np.asarray(arm_q, float).shape != (6,):
            raise ValueError("fk takes side 'left' or 'right' and 6 joint angles")
        p, R = self._tcp(side, arm_q)
        return {"pos": p.tolist(), "R": R.tolist()}

    def _hand_side(self, side):
        if not self.H:
            raise ValueError("this robot has grippers, not hands")
        if side not in SIDES:
            raise ValueError("side is 'left' or 'right'")
        return self.off[side]

    def joints_to_tips(self, side, hand_q):
        self._hand_side(side)
        q = np.asarray(hand_q, float).reshape(-1)
        if q.shape != (self.H.N_HAND,) or not np.all(np.isfinite(q)):
            raise ValueError(f"hand_q is {self.H.N_HAND} finite joint angles")
        return {"fingertips_m": self.H.tips_tool(side, np.clip(q, self.sim.low[6:self.W], self.sim.high[6:self.W])).tolist()}

    def tips_to_joints(self, side, tips, q0=None):
        i = self._hand_side(side)
        tips = np.asarray([[np.nan] * 3 if t is None else t for t in tips], float)
        if tips.shape != (5, 3):
            raise ValueError("tips is 5 points [x, y, z] (thumb, index, middle, ring, pinky); None leaves a finger as it is")
        q = self.H.solve_tips(side, tips, self.target[i + 6:i + self.W] if q0 is None else np.asarray(q0, float).reshape(-1))
        got = self.H.tips_tool(side, q)
        err = [None if not np.all(np.isfinite(t)) else float(np.linalg.norm(g - t)) for g, t in zip(got, tips)]
        return {"hand_q": q.tolist(), "fingertips_m": got.tolist(), "error_m": err}

    def set_fingertip_force(self, side, forces):
        """Force targets (N) for the fingertips of one hand: {finger: newtons}; None, {} or 0 for a finger releases it.
        The loop then runs during every later motion until changed (dex_agent_bench/yam_force.py)."""
        if self.tac != "force":
            return {"error": "unknown op 'set_fingertip_force'"}
        if self._blocked():
            return self._blocked()
        self._hand_side(side)
        forces = forces or {}
        if not isinstance(forces, dict) or set(forces) - set(self.H.FINGERS):
            raise ValueError(f"forces is a dict keyed by {', '.join(self.H.FINGERS)}")
        vals = {f: float(v or 0) for f, v in forces.items()}
        if any(not np.isfinite(v) or v < 0 for v in vals.values()):
            raise ValueError("force targets must be finite and >= 0 (newtons)")
        tr = self.H.tracker(side)
        tr.set_targets(vals)
        self._log({"set_fingertip_force": {side: dict(tr.target)}, "v0": round(self.frames / CONTROL_HZ, 3), "v1": round(self.frames / CONTROL_HZ, 3)})
        return {"ok": True, "side": side, "targets_N": dict(tr.target), "max_N": tr.p["force_max"]}

    def forcetest(self, key):
        """Runner only, hands with touch sensing: no forces in free air (also during a fast arm motion); an index
        finger pressed on the table reads a force that points up, and how that force grows with the commanded joint
        angle; with the force loop, steps of force on the table (for each integral gain in DEXBENCH_YAM_FORCE_SWEEP),
        release, and a five-finger force close in free air followed by a release. Ends the episode."""
        if not self.allow_demo or not self.key or key != self.key:
            return {"error": "not permitted"}
        if not self.H or not self.tac:
            return {"error": "forcetest is for the hands with touch sensing"}
        from PIL import Image
        self.t_first = self.t_first or time.time()
        W, n, names, F = self.W, self.H.N_HAND, list(self.H.HAND_JOINTS), list(self.H.FINGERS)
        side = "right"; i = self.off[side]; idx = F.index("index")
        rep, fails = {"mode": self.tac}, []

        def run(goals, note):
            """Step through the goals; one row per tick: time, the right hand's fingertip forces and joint angles."""
            rows = []

            def gen():
                for g in goals:
                    yield g
                    t = self.sim.touch
                    rows.append({"t": round(self.t, 3), "N": np.linalg.norm(t[side]["force"], axis=1), "vec": t[side]["force"][idx].copy(),
                                 "peak": {s: t[s]["peak"].copy() for s in SIDES}, "q": self.obs["q"][i + 6:i + W].copy(), "tgt": self.target[i + 6:i + W].copy()})
            self.calls += 1
            self._run(gen(), note)
            return rows

        def go(goal, seconds, note):
            start, k = self.target.copy(), max(1, int(round(seconds / DT)))
            return run([start + (j + 1) / k * (goal - start) for j in range(k)], note)

        def shot(name):
            Image.fromarray(composite(self.obs["images"])).save(self.dir / f"forcetest_{name}.png")

        def track_err():
            return round(float(np.max(np.abs(self.obs["q"][i + 6:i + W] - self.target[i + 6:i + W]))), 4)

        ready = self.target.copy()
        # 1. free air
        half = np.zeros(n)
        pose = np.r_[[0.35, 1.25, 1.35, -0.2, 0.3, 0.6], half, [-0.35, 1.25, 1.35, -0.2, -0.3, -0.6], half]
        rows = go(ready, 1.0, "force test: free air, hold") + go(pose, 1.0, "force test: free air, fast arm motion") + go(ready, 1.0, "back") + go(ready, 0.5, "hold")
        rep["free_air_peak_N"] = round(float(max(r["peak"][s].max() for r in rows for s in SIDES)), 3) if rows else None
        if rep["free_air_peak_N"] is None or rep["free_air_peak_N"] > 0.2:
            fails.append(f"free air: fingertip force peak {rep['free_air_peak_N']} N (limit 0.2)")
        # 2. the right hand over the table, palm down and the fingers tilted down, the open index fingertip 2 cm above it
        zt = float(self.sim.task.table_top) if self.sim.task is not None else 0.7475
        Rflat = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        tip0 = self.H.tips_tool(side, np.zeros(n))[idx]
        place = None
        for tilt in (0.6, 0.8, 0.45, 1.0):
            c, sn = np.cos(tilt), np.sin(tilt)
            Rpd = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]]) @ Rflat          # about world +y: the fingertips go down
            for xy in ((0.40, -0.30), (0.45, -0.30), (0.35, -0.30), (0.40, -0.22)):
                pos = [xy[0], xy[1], zt + 0.02 - float((Rpd @ tip0)[2])]
                k = self.ik_op(side, pos, Rpd)
                if k["reachable"]:
                    place = {"pos": pos, "arm_q": k["arm_q"], "tilt_rad": tilt}; break
            if place:
                break
        rep["press_pose"] = place
        if place is None:
            fails.append("no reachable pose with the fingertips just above the table for the press")
        else:
            above = self.ik_op(side, [place["pos"][0], place["pos"][1], place["pos"][2] + 0.15], Rpd)
            g = ready.copy(); g[i:i + 6] = above["arm_q"] if above["reachable"] else place["arm_q"]
            go(g, 2.5, "force test: over the table")
            g = self.target.copy(); g[i:i + 6] = place["arm_q"]
            rows = go(g, 2.0, "force test: palm down, low over the table") + go(g, 1.0, "hold")
            rep["at_press_pose"] = {"tool_point_error_m": round(float(np.linalg.norm(self._tcp(side)[0] - np.asarray(place["pos"]))), 4),
                                    "forces_N": {f: round(float(v), 2) for f, v in zip(F, rows[-1]["N"])} if rows else None}
            shot("press_pose")
            # 3. the index finger pressed on the table by its knuckle joint
            j = names.index("index_MCP_FE")
            top = min(0.9, float(self.sim.high[6 + j]))
            g = self.target.copy(); g[i + 6 + j] = top
            rows = go(g, 6.0, "force test: index knuckle closes onto the table")
            hold = go(g, 1.0, "hold")
            shot("press_max")
            Ns, tg = np.array([r["N"][idx] for r in rows]), np.array([r["tgt"][j] for r in rows])
            on = np.flatnonzero(Ns > 0.1)
            press = {"contact": bool(on.size), "max_N": round(float(Ns.max()), 2) if Ns.size else None,
                     "others_max_N": {f: round(float(max(r["N"][k] for r in rows)), 2) for k, f in enumerate(F) if f != "index"} if rows else None,
                     "held_N": round(float(np.mean([r["N"][idx] for r in hold])), 2) if hold else None,
                     "trace": [[round(float(a), 3), round(float(b), 2), round(float(r["q"][j]), 3)] for a, b, r in zip(tg, Ns, rows)][::4]}
            if on.size:
                k0 = int(on[0]); best = rows[int(np.argmax(Ns))]["vec"]
                press["contact_at_target_rad"] = round(float(tg[k0]), 3)
                press["direction_at_max"] = np.round(best / max(1e-9, np.linalg.norm(best)), 3).tolist()
                sel = (np.arange(len(tg)) >= k0) & (tg <= tg[k0] + 0.3)
                if sel.sum() >= 3:
                    press["N_per_rad"] = round(float(np.polyfit(tg[sel], Ns[sel], 1)[0]), 1)
                if press["direction_at_max"][2] < 0.8:
                    fails.append(f"table press: the force on the fingertip points {press['direction_at_max']}, expected up")
                if not (0.3 <= press["max_N"] <= 40.0):
                    fails.append(f"table press: largest force {press['max_N']} N is not plausible")
            else:
                fails.append("table press: the index fingertip never read a force")
            rep["press"] = press
            g = self.target.copy(); g[i + 6 + j] = 0.0
            go(g, 1.0, "force test: index back"); go(g, 0.5, "hold")
            # 4. the force loop on the table
            if self.tac == "force" and press["contact"]:
                tr = self.H.tracker(side)
                base_ki = tr.p["k_i"]
                sweep = [float(v) for v in (os.environ.get("DEXBENCH_YAM_FORCE_SWEEP") or str(base_ki)).replace(";", ",").split(",")]
                rep["steps"] = {}
                for ki in sweep:
                    tr.p["k_i"] = ki
                    res = {}
                    for want in (0.5, 1.0, 1.5):
                        tr.set_targets({"index": want})
                        rows = go(self.target.copy(), 4.0, f"force test: index {want:g} N on the table (k_i {ki})")
                        Ns = np.array([r["N"][idx] for r in rows]); last = Ns[-20:]
                        inside = np.flatnonzero(np.abs(Ns - want) <= 0.2 * want)
                        res[f"{want:g}N"] = {"mean_last_1s": round(float(last.mean()), 2), "std_last_1s": round(float(last.std()), 3),
                                               "first_within_20pct_s": round(float(inside[0] * DT), 2) if inside.size else None,
                                               "curl_rad": tr.status().get("index", {}).get("curl_rad"), "trace": np.round(Ns[::5], 2).tolist()}
                    tr.set_targets({})
                    go(self.target.copy(), 1.0, "force test: released")
                    res["after_release_tracking_rad"] = track_err()
                    rep["steps"][str(ki)] = res
                tr.p["k_i"] = base_ki
                mine = rep["steps"].get(str(base_ki))
                if mine:
                    cap, checked = 0.5 * press["max_N"], 0     # curling all three joints on a flat table reaches less than the knuckle alone
                    for name, r in mine.items():
                        if not isinstance(r, dict):
                            continue
                        want = float(name[:-1])
                        if want <= cap:
                            checked += 1
                            if abs(r["mean_last_1s"] - want) > 0.25 * want or r["std_last_1s"] > 0.3:
                                fails.append(f"force loop: {name} on the table gave {r['mean_last_1s']} N (std {r['std_last_1s']})")
                    if not checked:
                        fails.append(f"force loop: no force step could be checked (the press reached only {press['max_N']} N)")
                    if mine["after_release_tracking_rad"] > 0.05:
                        fails.append(f"force loop: {mine['after_release_tracking_rad']} rad from the targets after release")
            # 5. five fingers closing on nothing, then released
            go(ready, 3.0, "force test: back to the ready pose"); go(ready, 0.5, "hold")
            if self.tac == "force":
                tr = self.H.tracker(side)
                tr.set_targets({f: 1.5 for f in F})
                go(ready, 3.0, "force test: five fingers, 1.5 N each, nothing to hold")
                shot("five_fingers")
                rep["five_fingers"] = {"status": tr.status(), "hand_q": np.round(self.obs["q"][i + 6:i + W], 3).tolist()}
                tr.set_targets({})
                go(ready, 2.0, "force test: released")
                shot("released")
                rep["five_fingers"]["after_release_tracking_rad"] = track_err()
                if rep["five_fingers"]["after_release_tracking_rad"] > 0.05:
                    fails.append(f"five-finger close: the hand is {rep['five_fingers']['after_release_tracking_rad']} rad from open after release")
                # 6. thumb against index with nothing between them: what force a pinch can hold (reported, not judged)
                rep["pinch"] = {}
                for want in (1.5, 3.0, tr.p["force_max"]):
                    tr.set_targets({"thumb": want, "index": want})
                    rows = go(ready, 3.0, f"force test: thumb against index, {want:g} N")
                    st = tr.status()
                    rep["pinch"][f"{want:g}N"] = {f: {"mean_last_1s": round(float(np.mean([r["N"][F.index(f)] for r in rows[-20:]])), 2),
                                                      "std_last_1s": round(float(np.std([r["N"][F.index(f)] for r in rows[-20:]])), 3),
                                                      "curl_rad": st.get(f, {}).get("curl_rad"), "contact": st.get(f, {}).get("contact")} for f in ("thumb", "index")}
                shot("pinch_max")
                tr.set_targets({})
                go(ready, 2.0, "force test: released")
                rep["pinch"]["after_release_tracking_rad"] = track_err()
        rep["failures"], rep["pass"] = fails, not fails
        (self.dir / "forcetest.json").write_text(json.dumps(rep, indent=1))
        out = {} if self.ended else self._end("done")
        return {**out, "result": self.result, "forcetest": rep}

    def selftest(self, key):
        """Runner only, hands only: checks that do not need a task to be solved. The simulated links against the
        description's kinematics at the ready pose and at a second pose with the hands half closed, how closely the
        joints follow their targets, and the arm torques that holding the hands takes. Ends the episode."""
        if not self.allow_demo or not self.key or key != self.key:
            return {"error": "not permitted"}
        if not self.H:
            return {"error": "selftest is for the hands; use demo"}
        from PIL import Image
        self.t_first = self.t_first or time.time()
        W, n, rep = self.W, self.H.N_HAND, {"score_at_reset": self.score, "titration_pads_aliased": self.sim.pads_aliased}

        def measure(name):
            q = self.obs["q"]
            err = np.abs(q - self.target)
            rep[name] = {"body_check_m": self.sim.body_check(q), "arm_tracking_rad": round(float(max(err[:6].max(), err[W:W + 6].max())), 4),
                         "hand_tracking_rad": round(float(max(err[6:W].max(), err[W + 6:].max())), 4), "efforts_Nm": self.sim.efforts(),
                         "hand_q": {s: np.round(q[self.off[s] + 6:self.off[s] + W], 3).tolist() for s in SIDES}, "score": self.score}
            Image.fromarray(composite(self.obs["images"])).save(self.dir / f"selftest_{name}.png")
            for c in CAMERAS:
                Image.fromarray(self.obs["images"][c]).save(self.dir / f"selftest_{name}_{c}.png")

        def go(goal, seconds, note):
            start, k = self.target.copy(), int(round(seconds / DT))
            self.calls += 1
            return self._run([start + (j + 1) / k * (goal - start) for j in range(k)], note)

        half = np.zeros(n)
        for j, name in enumerate(self.H.HAND_JOINTS):
            half[j] = 0.8 if name == "thumb_CMC_FE" else 0.6 if name.endswith(("MCP_FE", "PIP", "IP")) else 0.4 if name.endswith("DIP") else 0.0
        fist = np.clip(2.2 * half, self.sim.low[6:W], self.sim.high[6:W])
        ready = self.target.copy()
        pose = np.r_[[0.35, 1.25, 1.35, -0.2, 0.3, 0.6], half, [-0.35, 1.25, 1.35, -0.2, -0.3, -0.6], half]
        go(ready, 1.0, "self-test: hold the ready pose"); measure("ready")
        if not self.ended:
            go(pose, 3.0, "self-test: second pose, hands half closed"); go(pose, 1.5, "hold"); measure("pose")
        if not self.ended:
            go(np.r_[pose[:6], fist, pose[W:W + 6], fist], 1.5, "self-test: close the hands"); go(self.target.copy(), 1.0, "hold"); measure("fist")
        if not self.ended:
            go(ready, 3.0, "self-test: back to the ready pose, hands open"); go(ready, 1.0, "hold"); measure("back")
        worst = max((v for k in rep if isinstance(rep[k], dict) for s in SIDES for v in rep[k]["body_check_m"][s].values() if v is not None), default=None)
        rep["worst_body_error_m"] = worst
        rep["missing_bodies"] = sorted({b for k in rep if isinstance(rep[k], dict) for s in SIDES for b, v in rep[k]["body_check_m"][s].items() if v is None})
        (self.dir / "selftest.json").write_text(json.dumps(rep, indent=1))
        out = {} if self.ended else self._end("done")
        return {**out, "result": self.result, "selftest": rep}

    def handle(self, req):
        op = req.get("op")
        if op == "ping": return {"ok": True}
        if op == "finalize": return self.finalize(req.get("key"))
        if op == "demo": return self.demo(req.get("key"))
        if op == "selftest": return self.selftest(req.get("key"))
        if op == "replay": return self.replay(req.get("key"), req.get("path"), req.get("diag"))
        if op == "forcetest": return self.forcetest(req.get("key"))
        if op == "policy": return self.policy(req.get("key"), req.get("bundle"), req.get("config"), req.get("runtime"))
        if self.t_first is None:
            self.t_first = time.time()
        if op == "spec": return self.spec()
        if op == "budget": return self.budget()
        if op == "observe": return {**self.observe(req.get("images", True), req.get("depth", False)), **self.budget()}
        if op == "command": return self.command(req.get("targets", {}), req.get("duration", DT), req.get("note", ""))
        if op == "move_cartesian": return self.move_cartesian(req["side"], req["pos"], req.get("rot"), req.get("duration", 1.0), req.get("gripper"), req.get("note", ""), req.get("hand"))
        if op == "joints_to_tips": return self.joints_to_tips(req["side"], req["hand_q"])
        if op == "tips_to_joints": return self.tips_to_joints(req["side"], req["tips"], req.get("q0"))
        if op == "set_fingertip_force": return self.set_fingertip_force(req.get("side"), req.get("forces"))
        if op == "ik": return self.ik_op(req["side"], req["pos"], req.get("rot"), req.get("q0"))
        if op == "fk": return self.fk_op(req["side"], req["arm_q"])
        if op == "note":
            self.note_text = str(req.get("text", ""))[:300]; self._log({"note": self.note_text, "v0": round(self.frames / CONTROL_HZ, 3), "v1": round(self.frames / CONTROL_HZ, 3)})
            return {"ok": True}
        if op in ("done", "give_up"):
            if self._blocked():
                return {**self.observe(False), **self._blocked()}
            self.calls += 1
            text = {"summary": str(req.get("summary", ""))[:1000]} if op == "done" else {"give_up_reason": str(req.get("reason", ""))[:1000]}
            out = self._end(op, {**text, "hindsight": str(req.get("hindsight", ""))[:1000]})
            return {**self.observe(False), **self.budget(), **out}
        return {"error": f"unknown op {op!r}"}


def main():
    import queue, threading
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()
    token = os.environ["DEXBENCH_AGENT_TOKEN"]
    srv = Server()
    work = queue.Queue()                                         # (request, where the answer goes)

    def serve(conn):
        """One client connection: its requests are queued for the main thread, which owns the simulator (Isaac Sim
        must be stepped from the thread that started it). A client left connected cannot block another one."""
        answer = queue.Queue(maxsize=1)
        try:
            while True:
                req = conn.recv()
                if not isinstance(req, dict):
                    conn.send({"error": "a request is a dict with an 'op'"}); continue
                work.put((req, answer))
                resp = answer.get()
                conn.send(resp)
                if req.get("op") == "finalize" and isinstance(resp, dict) and resp.get("ok"):
                    print("FINALIZED", flush=True)
                    os._exit(0)                                  # Kit can hang on a normal exit; the results are on disk
        except (EOFError, ConnectionError, OSError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def accept(lis):
        while True:
            try:
                conn = lis.accept()
            except Exception as e:                               # a failed handshake must not stop the server
                print("accept failed:", e, flush=True); continue
            threading.Thread(target=serve, args=(conn,), daemon=True).start()

    with Listener(("127.0.0.1", a.port), authkey=token.encode()) as lis:
        print(f"ROBOT ready on 127.0.0.1:{lis.address[1]}", flush=True)
        threading.Thread(target=accept, args=(lis,), daemon=True).start()
        while True:                                              # the main thread: every request, one at a time
            req, answer = work.get()
            try:
                resp = srv.handle(req)
            except Exception as e:
                traceback.print_exc(); sys.stdout.flush()
                resp = {"error": f"{type(e).__name__}: {e}"}
            answer.put(resp)


if __name__ == "__main__":
    main()
