"""Low-level robot + experience server for the coding-agent mode.

Exposes the simulated robot the way a real position-controlled robot is exposed: raw joint state and sensors, cameras,
joint position targets applied over a chosen duration (safety: joint limits and a velocity clamp), optional kinematics
helpers (arm FK/IK for the grasp site, fingertip <-> finger-joint retargeting), episode boundaries (done / give_up with
automatic reset to the next layout), and the experience database (search / trajectory / frames / neighbors). Every
command and note is appended to steps.jsonl so a trial can be replayed and rendered. No approver, no grasp-point policy.

    DEXICL_TASK=pick DEXICL_TRIAL_DIR=... DEXICL_SEED=1 DEXICL_SIDE=right DEXICL_EPISODE_SEEDS=1,3,5 \\
    DEXICL_EPISODE_SIM_TIME=180 DEXICL_PRIOR_PORT=... DEXICL_AGENT_TOKEN=... python -m dexicl.robot_server
Prints "ROBOT ready on 127.0.0.1:<port>".
"""
import argparse, io, json, math, os, time, traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
from dexicl import actions as A  # noqa: E402
from dexicl.tasks import make_env, CAMERAS, TASK  # noqa: E402

TRIAL_DIR = Path(os.environ.get("DEXICL_TRIAL_DIR", "runs/_adhoc")); TRIAL_DIR.mkdir(parents=True, exist_ok=True)
SEED = int(os.environ.get("DEXICL_SEED", "1"))
SIDE = os.environ.get("DEXICL_SIDE", "right")
EPISODE_SEEDS = [int(x) for x in os.environ.get("DEXICL_EPISODE_SEEDS", str(SEED)).split(",") if x.strip()]
SIM_TIME = float(os.environ.get("DEXICL_EPISODE_SIM_TIME", "180"))      # simulated seconds per episode
MAX_QUERIES = int(os.environ.get("DEXICL_EPISODE_QUERIES", "40"))      # experience queries per episode
PRIOR_PORT = os.environ.get("DEXICL_PRIOR_PORT")
CONTROL_DT = 0.05                                                       # one control tick (IK_DT of the env)
MAX_JOINT_VEL = {"arm": 1.5, "hand": 6.0}                                # rad/s safety clamps


def step_targets(env, start, goal, n, substeps):
    """Ramp joint position targets linearly from `start` to `goal` over n control ticks of CONTROL_DT (physics substeps each).
    start/goal: {side: {"arm": (7,), "hand": (22,)}}. Keeps env.step_count (0.1 s steps) and the per-step hooks in sync."""
    d = env.data
    for i in range(1, n + 1):
        a = i / n
        for s in A.SIDES:
            q_arm = start[s]["arm"] + a * (goal[s]["arm"] - start[s]["arm"])
            q_hand = start[s]["hand"] + a * (goal[s]["hand"] - start[s]["hand"])
            for _ in range(substeps):
                d.ctrl[env.arm_act[s]] = q_arm
                d.ctrl[env.hand_act[s]] = q_hand
                mujoco.mj_step(env.model, d)
                env._on_substep()
            env.q_cmd[s] = q_arm
        if i % 2 == 0:
            env.step_count += 1
            env._on_step()


def png_bytes(arr):
    b = io.BytesIO(); PILImage.fromarray(np.asarray(arr)).save(b, format="PNG"); return b.getvalue()


class RobotService:
    def __init__(self):
        self.env = make_env()
        m = self.env.model
        import importlib
        self.mod = importlib.import_module("dexicl.mw_env" if TASK in ("microwave", "pick", "ipad", "assembly", "bottle", "door", "cabinet") else "dexicl.env")   # scene constants, composite, eef<->pose
        self.substeps = int(round(CONTROL_DT / self.mod.PHYSICS_DT))
        self.arm_names = {s: [m.joint(j).name for j in self.env.arm_jnt[s]] for s in A.SIDES}
        self.hand_names = {s: list(A.HAND_JOINTS) for s in A.SIDES}
        self.lim = {s: {"arm": (m.jnt_range[self.env.arm_jnt[s], 0].copy(), m.jnt_range[self.env.arm_jnt[s], 1].copy()),
                        "hand": (np.array([A.HAND_JOINT_RANGE[j][0] for j in A.HAND_JOINTS]), np.array([A.HAND_JOINT_RANGE[j][1] for j in A.HAND_JOINTS]))}
                    for s in A.SIDES}
        self.episode, self.ep_results, self.ended = 1, [], False
        self.ep_time, self.ep_queries, self.n_cmds = 0.0, 0, 0
        self.priors, self.fp, self.client = {}, None, None
        self.log = open(TRIAL_DIR / "steps.jsonl", "a")
        self._reset(EPISODE_SEEDS[0], first=True)

    # ---------------- episodes ----------------
    def _reset(self, seed, first=False):
        obs = self.env.reset(seed=seed, side=SIDE)
        self.ep_time, self.ep_queries = 0.0, 0
        self.targets = {s: {"arm": self.env.data.qpos[self.env.arm_qadr[s]].copy(), "hand": np.zeros(22)} for s in A.SIDES}
        name = "server_obs_0000" if first else f"obs_e{self.episode:02d}_0000"
        (TRIAL_DIR / f"{name}.png").write_bytes(png_bytes(obs["composite"]))
        (TRIAL_DIR / f"{name}.txt").write_text(self.state_text())

    def _log(self, entry):
        entry = {"episode": self.episode, "t": round(self.ep_time, 3), "step": self.env.step_count, **entry}
        self.log.write(json.dumps(entry) + "\n"); self.log.flush()

    def _hold(self, seconds=1.0):
        """Hold the current joint targets for `seconds` (physics only; the env's IK-based settle is not used here)."""
        n = max(1, int(round(seconds / CONTROL_DT)))
        step_targets(self.env, self.targets, self.targets, n, self.substeps)
        self.ep_time += n * CONTROL_DT

    def _end_episode(self, reason, extra):
        e = self.env
        try:
            self._hold(1.0)
        except Exception:
            traceback.print_exc()
        res = {"reason": reason, "episode": self.episode, "seed": EPISODE_SEEDS[self.episode - 1], "side": SIDE, "sim_time": round(self.ep_time, 2),
               "queries": self.ep_queries, "commands": self.n_cmds, "object_init": e.object_init, **e.metrics(), **(extra or {})}
        self.ep_results.append(res)
        (TRIAL_DIR / f"result_e{self.episode:02d}.json").write_text(json.dumps(res, indent=1))
        self._log({"episode_end": reason, "success": res["success"], "call": self.n_cmds})
        if self.episode < len(EPISODE_SEEDS):
            self.episode += 1
            self._reset(EPISODE_SEEDS[self.episode - 1])
            head = (f"Episode {self.episode - 1} ended ({reason}); scored success={res['success']}"
                    + (f", can clearance {res['clearance']:.3f} m, held={res['held']}" if "clearance" in res else "") + ".\n"
                    f"Episode {self.episode} of {len(EPISODE_SEEDS)} starts now: same task and embodiment, new object layout, fresh budget.")
            return {"text": head, **self.observe(True), **self.budget()}
        summary = {"reason": reason, "seed": SEED, "side": SIDE, "object_init": e.object_init, **e.metrics(), **(extra or {}),
                   "n_episodes": len(EPISODE_SEEDS), "episode_seeds": EPISODE_SEEDS, "episode_success": [r["success"] for r in self.ep_results],
                   "episode_calls": [r["commands"] for r in self.ep_results], "episode_reason": [r["reason"] for r in self.ep_results]}
        (TRIAL_DIR / "result.json").write_text(json.dumps(summary, indent=1))
        self.ended = True
        return {"text": "Trial ended: all episodes are finished and scored. Nothing further to do.", "ended": True, **self.budget()}

    # ---------------- state ----------------
    def budget(self):
        return {"episode": self.episode, "n_episodes": len(EPISODE_SEEDS), "sim_time_used": round(self.ep_time, 2), "sim_time_per_episode": SIM_TIME,
                "queries_used": self.ep_queries, "queries_per_episode": MAX_QUERIES, "ended": self.ended}

    def fingertips(self, s):
        return self._fp().robot_tips(self.env, s)

    def _fp(self):
        if self.fp is None:
            from dexicl.prior import FingerPrior
            self.fp = FingerPrior(self.env)
        return self.fp

    def state(self):
        e, d = self.env, self.env.data
        st = {"sim_time": round(self.ep_time, 3), "episode": self.episode}
        for s in A.SIDES:
            st[f"{s}_arm_q"] = d.qpos[e.arm_qadr[s]].round(4).tolist()
            st[f"{s}_arm_qd"] = d.qvel[e.arm_dofs[s]].round(3).tolist()
            st[f"{s}_arm_torque"] = d.actuator_force[e.arm_act[s]].round(2).tolist()
            st[f"{s}_hand_q"] = d.qpos[e.hand_qadr[s]].round(3).tolist()
            st[f"{s}_fingertip_force_N"] = {k: round(v, 2) for k, v in e.fingertip_forces(s).items()}
            st[f"{s}_fingertips_m"] = self.fingertips(s).round(4).tolist()
            st[f"{s}_grasp_site"] = e.eef_state(s).round(4).tolist()   # x y z yaw pitch roll of the grasp site, task frame
        return st

    def state_text(self):
        st = self.state()
        lines = [f"Instruction: {self.env.instruction}", f"sim_time={st['sim_time']} s  episode={st['episode']}"]
        for s in A.SIDES:
            lines.append(f"{s}_arm_q: {st[f'{s}_arm_q']}  torque: {st[f'{s}_arm_torque']}")
            lines.append(f"{s}_grasp_site(x,y,z,yaw,pitch,roll): {st[f'{s}_grasp_site']}")
            lines.append(f"{s}_hand_q: {st[f'{s}_hand_q']}")
            lines.append(f"{s}_fingertips_m: " + " ".join(f"{f}={tuple(round(v, 3) for v in p)}" for f, p in zip(A.FINGERS, st[f'{s}_fingertips_m'])))
            lines.append(f"{s}_fingertip_force_N: {st[f'{s}_fingertip_force_N']}")
        return "\n".join(lines)

    def observe(self, images=True):
        r = {"state": self.state(), "text": self.state_text(), "step": self.env.step_count, "instruction": self.env.instruction}
        if images and self.env.renderer is not None:
            imgs = {c: self.env.render(c) for c in CAMERAS}
            r["images"] = {c: png_bytes(imgs[c]) for c in CAMERAS}
            r["composite"] = png_bytes(self.mod.composite(imgs, self.env.step_count))
        return r

    # ---------------- control ----------------
    def command(self, targets, duration, note=""):
        """Joint position targets (any subset: left_arm[7], right_arm[7], left_hand[22], right_hand[22]) reached by linear
        interpolation over `duration` seconds (multiples of 0.05 s), with joint limits and a velocity clamp."""
        if self.ended:
            return {"error": "the trial has ended"}
        e, d = self.env, self.env.data
        n = max(1, int(round(float(duration) / CONTROL_DT)))
        goal = {s: {k: v.copy() for k, v in self.targets[s].items()} for s in A.SIDES}
        clamped = []
        for key, arr in targets.items():
            s, part = key.split("_", 1)
            if s not in A.SIDES or part not in ("arm", "hand"):
                return {"error": f"unknown target {key!r}; use left_arm, right_arm (7 values), left_hand, right_hand (22 values)"}
            v = np.asarray(arr, dtype=float).reshape(-1)
            if v.shape[0] != (7 if part == "arm" else 22):
                return {"error": f"{key} needs {7 if part == 'arm' else 22} values, got {v.shape[0]}"}
            lo, hi = self.lim[s][part]
            vc = np.clip(v, lo, hi)
            if np.any(np.abs(vc - v) > 1e-9):
                clamped.append(f"{key} clamped to joint limits")
            vmax = MAX_JOINT_VEL[part] * n * CONTROL_DT
            dv = vc - goal[s][part]
            if np.abs(dv).max() > vmax:
                vc = goal[s][part] + np.clip(dv, -vmax, vmax); clamped.append(f"{key} limited to {MAX_JOINT_VEL[part]} rad/s")
            goal[s][part] = vc
        start = {s: {k: v.copy() for k, v in self.targets[s].items()} for s in A.SIDES}
        step_targets(e, start, goal, n, self.substeps)
        self.targets = goal
        self.ep_time += n * CONTROL_DT
        self.n_cmds += 1
        self._log({"call": self.n_cmds, "cmd": {f"{s}_{p}": goal[s][p].round(5).tolist() for s in A.SIDES for p in ("arm", "hand")},
                   "ticks": n, "duration": n * CONTROL_DT, "note": note, "clamped": clamped, "object_pos": self.env.object_pos().round(4).tolist(),
                   "success_now": bool(self.env.success()), "state": {k: v for k, v in self.state().items() if "force" in k or k.endswith("_grasp_site")}})
        out = {"report": f"executed {n * CONTROL_DT:.2f} s" + (f"; {'; '.join(clamped)}" if clamped else ""), "clamped": clamped, **self.budget()}
        if self.ep_time >= SIM_TIME:
            return {**out, **self._end_episode("time_budget_exhausted", None)}
        return out

    # ---------------- kinematics helpers ----------------
    def ik(self, side, pos, rpy, q0=None, iters=200):
        """Arm joint targets that put the grasp site at task-frame position `pos` with yaw/pitch/roll `rpy` (relative to the
        start orientation): damped least squares on MuJoCo's site Jacobian from the current arm configuration (or q0),
        joint limits clamped. Always returns; check position_error_m / orientation_error_rad."""
        e, m = self.env, self.env.model
        eef = np.r_[np.asarray(pos, float), np.asarray(rpy, float)]
        p_t, R_t = self.mod.eef_to_pose(eef)
        lo, hi = self.lim[side]["arm"]
        d2 = mujoco.MjData(m); d2.qpos[:] = e.data.qpos
        adr = np.array(e.arm_qadr[side]); dofs = np.array(e.arm_dofs[side]); sid = e.grasp_site[side]
        q = np.clip(np.asarray(q0, float) if q0 is not None else d2.qpos[adr].copy(), lo + 1e-3, hi - 1e-3)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        for _ in range(iters):
            d2.qpos[adr] = q; mujoco.mj_kinematics(m, d2); mujoco.mj_comPos(m, d2)
            p = d2.site_xpos[sid]; R = d2.site_xmat[sid].reshape(3, 3)
            e_p = p_t - p
            dR = R_t @ R.T
            ang = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
            e_r = np.zeros(3) if ang < 1e-9 else ang / (2 * math.sin(ang)) * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            if np.linalg.norm(e_p) < 5e-4 and ang < 2e-3:
                break
            mujoco.mj_jacSite(m, d2, jp, jr, sid)
            J = np.vstack([jp[:, dofs], 0.5 * jr[:, dofs]]); err = np.r_[e_p, 0.5 * e_r]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            n = np.linalg.norm(dq)
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, lo + 1e-3, hi - 1e-3)
        d2.qpos[adr] = q; mujoco.mj_kinematics(m, d2); mujoco.mj_comPos(m, d2)
        R = d2.site_xmat[sid].reshape(3, 3); dR = R_t @ R.T
        return {"arm_q": q.round(5).tolist(), "position_error_m": round(float(np.linalg.norm(p_t - d2.site_xpos[sid])), 4),
                "orientation_error_rad": round(float(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))), 4)}

    def fk(self, side, arm_q):
        e = self.env
        d2 = mujoco.MjData(e.model); d2.qpos[:] = e.data.qpos; d2.qpos[e.arm_qadr[side]] = np.asarray(arm_q, float); mujoco.mj_forward(e.model, d2)
        sid = e.grasp_site[side]
        return {"grasp_site": self.mod.pose_to_eef(d2.site_xpos[sid].copy(), d2.site_xmat[sid].reshape(3, 3).copy()).round(4).tolist()}

    def tips_to_joints(self, side, tips):
        fp = self._fp(); q = fp.q_from_tips(side, np.asarray(tips, float).reshape(5, 3), q_init=self.env.data.qpos[self.env.hand_qadr[side]])
        return {"hand_q": np.round(q, 5).tolist(), "fingertips_m": fp.tips_from_q(side, q).round(4).tolist()}

    def joints_to_tips(self, side, hand_q):
        return {"fingertips_m": self._fp().tips_from_q(side, np.asarray(hand_q, float)).round(4).tolist()}

    # ---------------- experience ----------------
    def _client(self):
        if self.client is None:
            from dexicl.prior import PriorClient
            self.client = PriorClient(PRIOR_PORT, os.environ.get("DEXICL_PRIOR_AUTHKEY", "vitra-prior"))
        return self.client

    def _query(self):
        if self.ended:
            return {"error": "the trial has ended"}
        if self.ep_queries >= MAX_QUERIES:
            return {"error": f"experience query budget of {MAX_QUERIES} per episode exhausted"}
        self.ep_queries += 1
        return None

    def _register(self, hits, side):
        out = []
        for h in hits:
            pid = f"P{len(self.priors) + 1}"
            f = self._client().get(h["episode"], h["hand"])
            kf = self._fp().tips_keyframes(side, f["joints"], f["kept"], f["fps"], human_hand=h["hand"], segment="all")
            rec = {"id": pid, "episode": h["episode"], "hand": h["hand"], "text": h["text"], "score": round(float(h.get("score", 0)), 3),
                   "duration_s": h.get("duration_s"), "n_frames": h.get("n_frames"), "tip_aperture_cm": h.get("tip_aperture_cm"),
                   "tips_keyframes": np.round(kf, 4).tolist(), "offset": h.get("offset"), "row": h.get("row")}
            self.priors[pid] = rec; out.append(rec)
        return out

    def search(self, instruction, hand, k):
        if (err := self._query()): return err
        side = SIDE if SIDE in A.SIDES else "right"
        hits = self._client().search(instruction, hand=hand or None, k=int(k))
        recs = self._register(hits, side)
        self._log({"retrieve": instruction, "hand": hand, "hits": [{k: v for k, v in r.items() if k != "row"} for r in recs]})
        return {"hits": [{k: v for k, v in r.items() if k != "row"} for r in recs], **self.budget()}

    def trajectory(self, pid):
        if (err := self._query()): return err
        h = self.priors.get(pid)
        if h is None: return {"error": f"unknown id {pid!r}"}
        side = SIDE if SIDE in A.SIDES else "right"
        f = self._client().get(h["episode"], h["hand"])
        tips, gap = self._fp().tips_trajectory(side, f["joints"], f["kept"], f["fps"], human_hand=h["hand"])
        q = self._fp().sequence(side, f["joints"], f["kept"], f["fps"], human_hand=h["hand"])
        dR, dt = self._fp().hand_motion(side, f["wrist_R"], f["wrist_t"], f["kept"], f["fps"], human_hand=h["hand"])
        T = min(len(q), len(dR))
        self._log({"inspect": pid, "what": "trajectory"})
        return {"id": pid, "dt": self._fp().control_dt, "tips": np.round(tips[:T], 4).tolist(), "gap_cm": np.round(gap[:T], 2).tolist(),
                "hand_q": np.round(q[:T], 4).tolist(), "wrist_dR": np.round(dR[:T], 5).tolist(), "wrist_dt": np.round(dt[:T], 4).tolist(), **self.budget()}

    def frames(self, pid, n=6):
        if (err := self._query()): return err
        h = self.priors.get(pid)
        if h is None: return {"error": f"unknown id {pid!r}"}
        r = self._client().sheet(h["row"], n=int(n))
        if "error" in r: return r
        (TRIAL_DIR / f"clip_{pid}_{h['episode']}.jpg").write_bytes(r["jpeg"])
        self._log({"inspect": pid, "what": "video", "frames": r["frames"]})
        return {"id": pid, "jpeg": r["jpeg"], "frames": r["frames"], **self.budget()}

    def neighbors(self, pid):
        if (err := self._query()): return err
        h = self.priors.get(pid)
        if h is None: return {"error": f"unknown id {pid!r}"}
        side = SIDE if SIDE in A.SIDES else "right"
        recs = self._register(self._client().neighbors(h["row"], h["hand"], n=2), side)
        self._log({"inspect": pid, "what": "neighbors", "hits": [{k: v for k, v in r.items() if k != "row"} for r in recs]})
        return {"hits": [{k: v for k, v in r.items() if k != "row"} for r in recs], **self.budget()}

    # ---------------- dispatch ----------------
    def handle(self, req):
        op = req.get("op")
        if op == "ping": return {"ok": True}
        if op == "spec":
            return {"task": TASK, "side": SIDE, "instruction": self.env.instruction, "control_dt": CONTROL_DT, "cameras": list(CAMERAS),
                    "arm_joints": self.arm_names, "hand_joints": self.hand_names,
                    "joint_limits": {f"{s}_{p}": [self.lim[s][p][0].tolist(), self.lim[s][p][1].tolist()] for s in A.SIDES for p in ("arm", "hand")},
                    "max_joint_vel": MAX_JOINT_VEL, "grasp_site_in_hand_frame": [0.05, 0.0, 0.06], "experience": bool(PRIOR_PORT), **self.budget()}
        if op == "budget": return self.budget()
        if op == "observe": return {**self.observe(req.get("images", True)), **self.budget()}
        if op == "command": return self.command(req.get("targets", {}), req.get("duration", CONTROL_DT), req.get("note", ""))
        if op == "note":
            self._log({"note": req.get("text", "")}); return {"ok": True}
        if op == "ik": return self.ik(req["side"], req["pos"], req.get("rpy", [0, 0, 0]), req.get("q0"))
        if op == "fk": return self.fk(req["side"], req["arm_q"])
        if op == "tips_to_joints": return self.tips_to_joints(req["side"], req["tips"])
        if op == "joints_to_tips": return self.joints_to_tips(req["side"], req["hand_q"])
        if op == "done":
            if self.ended: return {"error": "the trial has ended"}
            return self._end_episode("done", {"summary": req.get("summary", ""), "hindsight": req.get("hindsight", "")})
        if op == "give_up":
            if self.ended: return {"error": "the trial has ended"}
            return self._end_episode("give_up", {"give_up_reason": req.get("reason", ""), "hindsight": req.get("hindsight", "")})
        if not PRIOR_PORT: return {"error": "the experience database is not enabled for this trial"}
        if op == "search": return self.search(req["instruction"], req.get("hand", ""), req.get("k", 5))
        if op == "trajectory": return self.trajectory(req["prior_id"])
        if op == "frames": return self.frames(req["prior_id"], req.get("n", 6))
        if op == "neighbors": return self.neighbors(req["prior_id"])
        return {"error": f"unknown op {op!r}"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=0); a = ap.parse_args()
    token = os.environ.get("DEXICL_AGENT_TOKEN", "dexicl")
    svc = RobotService()
    with Listener(("127.0.0.1", a.port), authkey=token.encode()) as lis:
        print(f"ROBOT ready on 127.0.0.1:{lis.address[1]}", flush=True)
        while True:
            with lis.accept() as conn:
                try:
                    while True:
                        req = conn.recv()
                        if req is None: break
                        try:
                            conn.send(svc.handle(req))
                        except Exception as e:
                            traceback.print_exc(); conn.send({"error": f"{type(e).__name__}: {e}"})
                except (EOFError, ConnectionResetError):
                    pass


if __name__ == "__main__":
    main()
