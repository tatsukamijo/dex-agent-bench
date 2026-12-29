"""Pixel Code Policy (Jiang et al., arXiv 2611.40331) on the YAM + Sharpa robot: recording demonstrations in the method's
format and running a written policy through yam_server. Imported by yam_server.py only (same folder); numpy and PIL.

Robot layout YAM58, for both `state` (measured) and `action` (commanded target), one row per 20 Hz control tick:

    per arm, left then right (29 numbers each):
      [0:3]   tool point position x, y, z (m, world frame: x forward, y left, z up)
      [3:7]   tool orientation, unit quaternion w, x, y, z
      [7:29]  the 22 hand joint angles (rad), in the robot's joint order

Cameras (RGB, 320x180, bilinear from the simulator's 640x360): head = fixed top camera, wrist_1 = left hand camera,
wrist_2 = right hand camera.

Row t of a recording: the images and measured state before control tick t+1, and the target commanded in that tick.
The last observation of an episode (no command follows it) is dropped.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
VIEWS = {"head": "top_cam", "wrist_1": "left_cam", "wrist_2": "right_cam"}
IMAGE_SIZE = (320, 180)                      # width, height
ARM_W = 29                                   # numbers per arm in a YAM58 row
DIM = 2 * ARM_W


def resize(image):
    """uint8 HWC at IMAGE_SIZE: the same PIL bilinear resize as the method's runtime (pcp_runtime.prepare_image)."""
    from PIL import Image
    image = np.asarray(image)
    if image.shape[:2] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
        image = np.asarray(Image.fromarray(image).resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
    return np.ascontiguousarray(image[..., :3], dtype=np.uint8)


def quat_wxyz(R):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2; q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


class Rows:
    """YAM58 rows from the server's joint vectors. A quaternion and its negative are the same orientation; each arm's
    quaternion keeps the sign closest to the one written before it (w >= 0 at the start), so rows are continuous."""

    def __init__(self, server):
        self.s, self.last = server, {}

    def row(self, q):
        s, out = self.s, []
        for side in SIDES:
            i = s.off[side]
            p, R = s._tcp(side, q[i:i + 6])
            qt = quat_wxyz(R)
            ref = self.last.get(side)
            if (qt[0] < 0) if ref is None else (float(qt @ ref) < 0):
                qt = -qt
            self.last[side] = qt
            out += [p, qt, np.asarray(q[i + 6:i + s.W], float)]
        return np.concatenate(out).astype(np.float32)

    def views(self):
        return {v: resize(self.s.obs["images"][c]) for v, c in VIEWS.items()}


class Recorder:
    """DEXBENCH_YAM_PCP_RECORD=1: the run's observations and commands as pcp_record.npz in the run folder."""

    def __init__(self, server):
        self.s, self.rows = server, Rows(server)
        self.img = {v: [] for v in VIEWS}; self.state, self.action, self.q, self.tq = [], [], [], []
        self.chain, self.chk = np.asarray(server.target, float).copy(), {"ik_unreachable": 0}
        self.err = []                               # per tick: how far the runner's conversion of the row lands from the real target
        self._observe()

    def _observe(self):
        for v, im in self.rows.views().items():
            self.img[v].append(im)
        self.state.append(self.rows.row(self.s.obs["q"])); self.q.append(np.asarray(self.s.obs["q"], np.float32).copy())

    def tick(self, target):
        """After a control tick that commanded `target`."""
        self.action.append(self.rows.row(target)); self.tq.append(np.asarray(target, np.float32).copy())
        self.chain = to_target(self.s, self.action[-1], self.chk, base=self.chain)   # exactly what run_policy would command for this row
        e = []
        for side in SIDES:
            i = self.s.off[side]
            p0, _ = self.s._tcp(side, np.asarray(target, float)[i:i + 6]); p1, _ = self.s._tcp(side, self.chain[i:i + 6])
            e += [float(np.abs(self.chain[i:i + 6] - np.asarray(target, float)[i:i + 6]).max()), float(np.linalg.norm(p1 - p0))]
        self.err.append(e + [float(np.abs(self.chain - np.asarray(target, float)).max())])
        self._observe()

    def save(self):
        n = len(self.action)
        if n == 0:
            return
        np.savez_compressed(self.s.dir / "pcp_record.npz", state=np.stack(self.state[:n]), action=np.stack(self.action),
                            **{f"{v}_camera": np.stack(self.img[v][:n]) for v in VIEWS},
                            joint_q=np.stack(self.q[:n]), joint_target=np.stack(self.tq),   # raw joints: for checks only, not part of the dataset
                            roundtrip_err=np.asarray(self.err, np.float32), roundtrip_ik_unreachable=self.chk["ik_unreachable"],
                            success=bool(self.s.success), score=float(self.s.score), rate_hz=20.0, layout="YAM58")


def to_target(server, action, stats, base=None):
    """One YAM58 action row -> the server's joint target: inverse kinematics per arm from the arm's current target,
    hand joints as given. An arm whose pose cannot be reached within 1 cm / 0.15 rad keeps its previous joint target."""
    g = (server.target if base is None else base).copy()
    a = np.asarray(action, float)
    for k, side in enumerate(SIDES):
        r, i = a[k * ARM_W:(k + 1) * ARM_W], server.off[side]
        qw, qx, qy, qz = r[3:7] / max(np.linalg.norm(r[3:7]), 1e-9)
        p_now, R_now = server._tcp(side, g[i:i + 6])
        same = np.linalg.norm(r[:3] - p_now) < 1e-4 and abs(abs(float(quat_wxyz(R_now) @ np.array([qw, qx, qy, qz]))) - 1.0) < 1e-6
        if not same:
            q, pe, re = server.ik.solve(r[:3], np.array([qx, qy, qz, qw]), q_init=g[i:i + 6], base_pos=server.sim.bases[side], iters=60)
            if pe <= 0.01 and re <= 0.15 and np.all(np.isfinite(q)):
                g[i:i + 6] = q
            else:
                stats["ik_unreachable"] += 1
        g[i + 6:i + server.W] = r[7:]
    return g


def run_policy(server, bundle, config, runtime_dir):
    """Run a written policy to the end of the episode. The policy gets what the method's runtime gives it: the camera
    views its manifest declares and the measured YAM58 state; every decision returns `horizon` targets of which the
    first `execute` are issued, one per control tick. Nothing of the simulator's object state reaches it."""
    sys.path.insert(0, str(runtime_dir))
    import pcp_runtime as rt
    cfg = rt.TaskConfig(config)
    stats = {"decisions": 0, "issued": 0, "ik_unreachable": 0, "predict_ms": [], "error": None, "terminal": False}
    log = open(server.dir / "policy_log.jsonl", "w")
    try:
        policy, manifest = rt.load_bundle(bundle)
        policy.reset()
        rows = Rows(server)
        while not server.ended and stats["issued"] < cfg.budget:
            o = rt.make_observation(cfg, manifest, rows.views(), rows.row(server.obs["q"]), first=stats["issued"] == 0,
                                    action_index=stats["issued"], timestamp=stats["issued"] / cfg.rate_hz)
            t0 = time.perf_counter()
            chunk = rt.check_actions(cfg, policy.predict(o, horizon=cfg.horizon))
            ms = 1000 * (time.perf_counter() - t0)
            stats["predict_ms"].append(ms); stats["decisions"] += 1
            dbg = rt.debug_state(policy)
            dbg = {k: v for k, v in dbg.items() if isinstance(v, (int, float, str, bool))} if isinstance(dbg, dict) else {}
            log.write(json.dumps({"issued": stats["issued"], "sim_t": round(server.t, 3), "predict_ms": round(ms, 2), "debug": dbg,
                                  "chunk_first": [round(float(x), 5) for x in chunk[0]]}) + "\n"); log.flush()
            if dbg.get("terminal"):                               # a terminal decision issues no action
                stats["terminal"] = True
                break

            def goals():
                for k in range(cfg.execute):
                    policy.on_action_issued(np.array(chunk[k], copy=True))
                    stats["issued"] += 1
                    yield to_target(server, np.clip(chunk[k], cfg.low, cfg.high), stats)
            server.calls += 1
            note = str(dbg.get("skill") or dbg.get("phase") or dbg.get("stage") or "")[:80]
            server._run(goals(), f"policy decision {stats['decisions']}" + (f": {note}" if note else ""), {"policy": {"issued": stats["issued"], "predict_ms": round(ms, 2)}})
    except Exception as e:                                        # report, do not hide
        import traceback
        traceback.print_exc(); sys.stdout.flush()
        stats["error"] = f"{type(e).__name__}: {e}"[:600]
    finally:
        log.close()
    lat = stats.pop("predict_ms")
    stats.update({"predict_ms_median": round(float(np.median(lat)), 2) if lat else None, "predict_ms_max": round(float(np.max(lat)), 2) if lat else None,
                  "bundle": str(bundle), "horizon": cfg.horizon, "execute": cfg.execute})
    return stats
