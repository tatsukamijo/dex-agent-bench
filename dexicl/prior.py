"""Human hand priors from VITRA-1M for the agent: retrieval client, finger retargeting and dense replay.

The retrieval server (tools/vitra1m/prior_server.py in /scratch/tk3817/vitra, VITRA pixi env) answers text queries with
Ego4D episodes and returns each episode's MANO joints in the wrist frame (21x3 per 30 fps frame, handmap.joints_local
convention). Here they are retargeted to the 22 Sharpa finger joints (DexPilot, tools/sim/finger_retarget.py) and
replayed one control step per frame -- no RDP chunking -- with the wrist held at its current command.
Runs in the vitra `sim` pixi env (dex_retargeting, mujoco, dexicl).
"""
import math
import os
import sys
from multiprocessing.connection import Client
from pathlib import Path

import mujoco
import numpy as np

from . import actions as A

VITRA_ROOT = Path(os.environ.get("VITRA_ROOT", "/scratch/tk3817/vitra"))
for p in (VITRA_ROOT / "tools" / "sim", VITRA_ROOT / "tools" / "vitra1m"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OPENPOSE_TIP = (4, 8, 12, 16, 20)   # thumb, index, middle, ring, pinky tips in the 21-joint order
SEGMENTS = ("all", "close", "open")
MIRROR = np.diag([-1.0, 1.0, 1.0])  # left hands are stored as x-flipped right hands


def rotmat_to_rotvec(R):
    """(...,3,3) -> (...,3) axis-angle vectors."""
    R = np.asarray(R, dtype=float)
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    axis = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    ang = np.arctan2(n[..., 0] / 2, cos)              # atan2 is well conditioned near the identity (arccos is not: fp32 noise -> 1e-3 rad)
    axis = np.where(n > 1e-12, axis / np.maximum(n, 1e-15), np.array([1.0, 0.0, 0.0]))
    return axis * ang[..., None]


def rotvec_to_rotmat(v):
    """(...,3) axis-angle -> (...,3,3)."""
    v = np.asarray(v, dtype=float)
    ang = np.linalg.norm(v, axis=-1, keepdims=True)
    k = np.where(ang > 1e-12, v / np.maximum(ang, 1e-12), np.array([1.0, 0.0, 0.0]))
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    a = ang[..., None]
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


class PriorClient:
    """Socket client of prior_server.py (same transport as tools/sim/vitra_server.py)."""

    def __init__(self, port, authkey="vitra-prior"):
        self.conn = Client(("127.0.0.1", int(port)), authkey=authkey.encode())

    def _call(self, req):
        self.conn.send(req)
        r = self.conn.recv()
        if isinstance(r, dict) and "error" in r:
            raise RuntimeError(r["error"])
        return r

    def sheet(self, row, n=6, long_side=360, overlay=True, cols=3):
        """Contact sheet of the episode's video frames (`n` tiles, `cols` per row, `long_side` px per tile; `overlay` draws the
        reconstructed hand): {'jpeg': bytes, 'frames': [...], 'overlay': bool, 'size': [w, h]} or {'error': ...}."""
        return self._call({"op": "sheet", "row": int(row), "n": int(n), "long_side": int(long_side), "overlay": bool(overlay), "cols": int(cols)})

    def experience(self, query, k=4, n=8, long_side=320, cols=4, annotate=True):
        """Search + all k sheets in one round trip (sheets rendered in parallel on the server); with `annotate` the frames are
        cropped to the hands and annotated, and each sheet carries 'lines' (one motion summary per hand).
        -> {'hits': [...], 'sheets': [{'jpeg', 'frames', 'size', 'overlay', 'lines', 'crop'} | {'error'}], 'timing_s': {...}}"""
        return self._call({"op": "experience", "query": query, "k": int(k), "n": int(n), "long_side": int(long_side), "cols": int(cols),
                           "annotate": bool(annotate)})

    def neighbors(self, row, hand, n=2):
        """Episodes just before / after `row` in the same source video (same hit format as search, plus 'offset' = -2..2)."""
        return self._call({"op": "neighbors", "row": int(row), "hand": hand, "n": int(n)})["hits"]

    def search(self, query, hand=None, k=5):
        return self._call({"op": "search", "query": query, "hand": hand, "k": k})["hits"]

    def get(self, episode, hand):
        return self._call({"op": "get", "episode": episode, "hand": hand})

    def close(self):
        try:
            self.conn.send(None)
        finally:
            self.conn.close()


def fill_invalid(joints, kept):
    """Linearly interpolate frames whose reconstruction is invalid (kept == 0)."""
    kept = np.asarray(kept, dtype=bool)
    if kept.all() or kept.sum() < 2:
        return np.asarray(joints, dtype=float)
    J = np.asarray(joints, dtype=float)
    idx = np.arange(len(J))
    flat = J.reshape(len(J), -1)
    out = np.stack([np.interp(idx, idx[kept], flat[kept, i]) for i in range(flat.shape[1])], 1)
    return out.reshape(J.shape)


def segment_slice(joints, segment):
    """'all' | 'close' (start .. tightest thumb-index pinch) | 'open' (tightest pinch .. end)."""
    if segment not in SEGMENTS:
        raise ValueError(f"segment must be one of {SEGMENTS}")
    if segment == "all":
        return slice(0, len(joints))
    ap = np.linalg.norm(joints[:, OPENPOSE_TIP[1]] - joints[:, OPENPOSE_TIP[0]], axis=-1)
    i = int(np.argmin(ap))
    return slice(0, i + 1) if segment == "close" else slice(i, len(joints))


def resample(x, src_fps, dst_fps):
    """Linear resampling along axis 0 (T, ...) from src_fps to dst_fps; always keeps the first and last frame."""
    T = len(x)
    if T == 1:
        return np.asarray(x)
    t_src = np.arange(T) / src_fps
    t_dst = np.arange(0, t_src[-1] + 1e-9, 1.0 / dst_fps)
    if t_dst[-1] < t_src[-1] - 1e-6:
        t_dst = np.append(t_dst, t_src[-1])
    flat = np.asarray(x).reshape(T, -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, i]) for i in range(flat.shape[1])], 1)
    return out.reshape((len(t_dst),) + np.asarray(x).shape[1:])


class FingerPrior:
    """Retargeter bound to one env (URDF hand maps, DexPilot optimizers, flat-hand bias)."""

    def __init__(self, env):
        from finger_retarget import FingerRetarget   # tools/sim (sys.path above)
        self.rt = FingerRetarget(env)
        self.control_dt = float(getattr(sys.modules[type(env).__module__], "CONTROL_DT", 0.1))

    def sequence(self, side, joints, kept, fps, human_hand=None, speed=1.0, segment="all"):
        """(T',22) Sharpa finger targets at the control rate for the robot hand `side`.
        A human left-hand sequence applied to the right robot hand (or vice versa) is mirrored (x flip of the
        wrist-frame joints: left hands are stored as x-flipped right hands)."""
        J = fill_invalid(joints, kept)
        if human_hand is not None and human_hand != side:
            J = J.copy()
            J[..., 0] *= -1
        J = J[segment_slice(J, segment)]
        J = resample(J, float(fps) * float(speed), 1.0 / self.control_dt)
        return self.rt.sequence(side, J)

    # ---- wrist motion (robot hand frame: +x out of the palm, +y thumb side, +z along the fingers) ----
    def hand_motion(self, side, wrist_R, wrist_t, kept, fps, human_hand=None, speed=1.0, segment="all", joints=None):
        """The human wrist's rotation and translation relative to the clip's first frame, re-expressed in the robot hand's
        frame at the control rate: (T',3,3) dR and (T',3) dt (metres). A robot hand pose T0 follows the human by
        T(t) = T0 * [dR(t) | dt(t)]. Mirrored when the human hand is the other side; invalid frames interpolated."""
        R = fill_invalid(wrist_R, kept); t = fill_invalid(wrist_t, kept)
        if human_hand is not None and human_hand != side:
            R = MIRROR @ R @ MIRROR; t = t @ MIRROR
        if joints is not None:
            sl = segment_slice(fill_invalid(joints, kept), segment); R, t = R[sl], t[sl]
        R0t = R[0].T                                    # re-anchor at the first frame used (the store anchors at the clip's frame 0,
        R = np.einsum("ij,tjk->tik", R0t, R); t = (t - t[0]) @ R0t.T   # which may be invalid / outside the segment)
        R[0] = np.eye(3)
        hm = self.rt.hmap[side]
        Al = hm.R                                       # x_robot = Al @ x_mano + c  (hand-frame alignment)
        c = np.asarray(hm.c, float) + np.asarray(hm.off_mj, float)   # MANO wrist origin in the robot (MJCF) hand frame
        dR = Al @ R @ Al.T
        dt = t @ Al.T + (c - dR @ c)                    # the robot frame origin is offset from the wrist: rotation about the wrist moves it
        rv = resample(rotmat_to_rotvec(dR), float(fps) * float(speed), 1.0 / self.control_dt)
        dt = resample(dt, float(fps) * float(speed), 1.0 / self.control_dt)
        return rotvec_to_rotmat(rv), dt

    # ---- fingertip space (hand_C_MC frame, metres) ----
    def tips_from_q(self, side, q22):
        return self.rt.tips_from_q(side, q22)

    def q_from_tips(self, side, tips5, q_init=None):
        return self.rt.q_from_tips(side, tips5, q_init)

    def robot_tips(self, env, side):
        """Current measured fingertip positions (5,3) of the robot hand `side`."""
        return self.rt.tips_from_q(side, env.data.qpos[env.hand_qadr[side]])

    def tips_trajectory(self, side, joints, kept, fps, human_hand=None):
        """Robot-equivalent fingertip positions (T',5,3) at the control rate for the whole episode, plus the thumb-index gap (cm)."""
        q = self.sequence(side, joints, kept, fps, human_hand=human_hand, speed=1.0, segment="all")
        tips = np.stack([self.tips_from_q(side, qi) for qi in q])
        gap = np.linalg.norm(tips[:, 0] - tips[:, 1], axis=-1) * 100.0
        return tips, gap

    def tips_keyframes(self, side, joints, kept, fps, human_hand=None, segment="all"):
        """Robot-equivalent fingertip positions (3,5,3) at the start / middle / end of the human episode: the human finger
        motion retargeted exactly as replay_fingers would execute it, then forward kinematics. Same frame as robot_tips."""
        q = self.sequence(side, joints, kept, fps, human_hand=human_hand, speed=1.0, segment=segment)
        T = len(q)
        return np.stack([self.tips_from_q(side, q[i]) for i in (0, T // 2, T - 1)])


def tips_text(fp, env, sides=A.SIDES):
    """Observation lines with the measured fingertip positions per hand (hand_C_MC frame, metres)."""
    lines = []
    for s in sides:
        t = fp.robot_tips(env, s)
        lines.append(f"state[{s}_fingertips_m]: " + " ".join(f"{f}=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})" for f, p in zip(A.FINGERS, t)))
    return "\n".join(lines)


def fmt_tips(t):
    return " ".join(f"{f}=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})" for f, p in zip(A.FINGERS, t))


def step_once(env, vec):
    """One control step (CONTROL_DT) to the full 56-vector `vec`, no interpolation, no settling."""
    if hasattr(env, "_step"):              # MicrowaveEnv: IK sub-frames inside
        env._step(env.cmd, vec, 1, 1)
    else:                                   # SharpaBimanualEnv
        mod = sys.modules[type(env).__module__]
        env._apply(vec)
        for _ in range(mod.SUBSTEPS):
            mujoco.mj_step(env.model, env.data)
        env.step_count += 1
    env.cmd = np.asarray(vec, dtype=float).copy()


def replay_dense(env, side, q, frame_cb=None, eef=None):
    """Play a (T,22) finger sequence on hand `side` (and, with `eef` (T,6), the wrist pose too), one control step per
    frame; the other hand keeps its command. Frames that exceed the per-step finger / position / rotation speed limits of
    move_to are subdivided. Returns the number of control steps run."""
    mod = sys.modules[type(env).__module__]
    per_step = float(getattr(mod, "FINGER_PER_STEP", 0.5))
    pos_step = float(getattr(mod, "POS_PER_STEP", 0.02)); rot_step = float(getattr(mod, "ROT_PER_STEP", 0.15))
    i0 = A.DIM_INDEX[f"{side}_thumb_CMC_FE"]; e0 = A.DIM_INDEX[f"{side}_x"]
    lo, hi = A.BOUNDS_LO[i0:i0 + 22], A.BOUNDS_HI[i0:i0 + 22]
    q = np.asarray(q, dtype=float); eef = None if eef is None else np.asarray(eef, dtype=float)
    n_total = 0
    for i, qt in enumerate(q):
        target = env.cmd.copy()
        target[i0:i0 + 22] = np.clip(qt, lo, hi)
        n = int(math.ceil(np.abs(target[i0:i0 + 22] - env.cmd[i0:i0 + 22]).max() / per_step))
        if eef is not None:
            target[e0:e0 + 6] = np.clip(eef[i], A.BOUNDS_LO[e0:e0 + 6], A.BOUNDS_HI[e0:e0 + 6])
            n = max(n, int(math.ceil(np.linalg.norm(target[e0:e0 + 3] - env.cmd[e0:e0 + 3]) / pos_step)),
                    int(math.ceil(np.abs(target[e0 + 3:e0 + 6] - env.cmd[e0 + 3:e0 + 6]).max() / rot_step)))
        n = max(1, n)
        start = env.cmd.copy()
        for k in range(1, n + 1):
            step_once(env, start + (target - start) * (k / n))
            n_total += 1
            if frame_cb:
                frame_cb(env)
    return n_total


def hand_pose_targets(env, side, dR, dt, translation_scale=1.0):
    """eef targets (T,6) that make the robot hand `side` follow a relative wrist motion (dR, dt in the hand frame) from its
    current pose: T(t) = T0 * [dR | scale*dt]; the grasp site rides along."""
    from dexicl.mw_env import pose_to_eef, GRASP_SITE_LOCAL as offset   # the common rig: same grasp site in every task
    p0 = env.data.xpos[env.hand_body[side]].copy(); R0 = env.data.xmat[env.hand_body[side]].reshape(3, 3).copy()
    out = []
    for Rr, tr in zip(dR, dt):
        R = R0 @ Rr; p = p0 + R0 @ (translation_scale * tr)
        out.append(pose_to_eef(p + R @ offset, R))
    return np.array(out)


def describe_motion(dR, dt, control_dt=0.1, every=1):
    """Human-readable lines of a relative wrist motion in the hand frame (cm, degrees)."""
    rv = rotmat_to_rotvec(dR)
    lines = []
    for i in range(0, len(dt), every):
        ang = math.degrees(np.linalg.norm(rv[i])); ax = rv[i] / max(np.linalg.norm(rv[i]), 1e-9)
        lines.append(f"  t={i * control_dt:.1f}s wrist moved ({dt[i][0] * 100:+.1f}, {dt[i][1] * 100:+.1f}, {dt[i][2] * 100:+.1f}) cm from its start, "
                     f"rotated {ang:.0f} deg" + (f" about ({ax[0]:+.2f}, {ax[1]:+.2f}, {ax[2]:+.2f})" if ang >= 2 else ""))
    tot = dt[-1] * 100; axis_names = ("out of the palm" if tot[0] > 0 else "toward the back of the hand", "toward the thumb side" if tot[1] > 0 else "toward the little-finger side", "along the fingers" if tot[2] > 0 else "toward the wrist")
    dom = int(np.argmax(np.abs(tot)))
    summary = (f"overall: the wrist translated {np.linalg.norm(tot):.1f} cm (mostly {axis_names[dom]}: {tot[dom]:+.1f} cm) and rotated "
               f"{math.degrees(np.linalg.norm(rv[-1])):.0f} deg between the start and the end of the clip; "
               "frame: +x out of the palm, +y thumb side, +z along the fingers (cm).")
    return summary, lines


def describe_hit(pid, h, keyframes=None):
    """One entry per retrieved episode for the agent; with `keyframes` (3,5,3) the robot-equivalent fingertip positions at
    the start / middle / end are listed in the same frame the agent observes and commands."""
    a = h["tip_aperture_cm"]
    trend = "closes" if a[-1] < a[0] - 0.5 else "opens" if a[-1] > a[0] + 0.5 else "holds"
    line = (f"{pid}: \"{h['text']}\" ({h['hand']} hand, {h['duration_s']} s, {h['n_frames']} frames; "
            f"thumb-index gap {a[0]} -> {a[1]} -> {a[2]} cm, {trend})")
    if keyframes is not None:
        for name, kf in zip(("start", "middle", "end"), keyframes):
            line += f"\n    fingertips at {name}: " + fmt_tips(kf)
    return line
