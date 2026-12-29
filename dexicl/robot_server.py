"""Low-level robot server for the coding-agent mode (protocol version 2).

Exposes the simulated robot the way a calibrated, position-controlled real robot is exposed: joint state and sensors,
cameras with their calibration (and depth), joint position targets applied over a chosen duration (joint limits and a
velocity clamp; optionally guarded: stop on contact), a straight-line Cartesian move, kinematics helpers, and episode
boundaries. Every motion is logged to steps.jsonl as joint targets over the ticks that actually ran, so a trial replays
exactly (dexicl.trial_viewer). No approver, no grasp-point policy.

Phases of one server run:
  practice  free resets to practice layouts (reset / done / give_up), scoring feedback on request (score); one total
            simulated-time budget. Ends with start_test or when the budget is used up.
  test      scored episodes on fixed seeds, one after the other, each with its own simulated-time budget; no reset, no
            score. With DEXICL_GATED=1 the next episode only starts when the holder of DEXICL_RUNNER_KEY sends `advance`
            (policy evaluation: dexicl.run_agent_trial runs the agent's policy.py through clients/mujoco/run_policy.py).
`finalize` (same key) scores whatever is in progress and writes result.json; the harness sends it when the agent has left.

    DEXICL_TASK=pick DEXICL_TRIAL_DIR=... DEXICL_SIDE=right DEXICL_PRACTICE_SIM_TIME=1200 DEXICL_PRACTICE_SEEDS=201,203 \\
    DEXICL_EPISODE_SEEDS=1,3,5 DEXICL_EPISODE_SIM_TIME=180 DEXICL_AGENT_TOKEN=... python -m dexicl.robot_server
Prints "ROBOT ready on 127.0.0.1:<port>".

Switches (all recorded in the trial's config.json by run_agent_trial): DEXICL_FEEDBACK=full|success|none (what score and
the end of an episode report), DEXICL_AGENT_IMG (camera side in pixels), DEXICL_AGENT_DEPTH=1|0, DEXICL_AGENT_CAMERA_INFO=1|0,
DEXICL_AGENT_CONTACTS=named|none. The experience database (DEXICL_PRIOR_PORT) is optional and off by default.
"""
import argparse, io, json, math, os, time, traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
from dexicl import actions as A  # noqa: E402
from dexicl import force_control as FC  # noqa: E402
from dexicl.tasks import make_env, CAMERAS, TASK  # noqa: E402

PROTOCOL_VERSION = 2
STEPPER = 2      # 2: dexicl.force_control.step_tick, one control tick = CONTROL_DT of physics. 1 (logs without "stepper"): step_targets below,
                 # which stepped the physics once per arm, so a tick was 2 x CONTROL_DT of physics and "1 s" of motion took 2 s.
TRIAL_DIR = Path(os.environ.get("DEXICL_TRIAL_DIR", "runs/_adhoc")); TRIAL_DIR.mkdir(parents=True, exist_ok=True)
SIDE = os.environ.get("DEXICL_SIDE", "right")
INSTRUCTION = os.environ.get("DEXICL_INSTRUCTION")       # the task file's sentence (tasks/<task>/task.json); default: the environment's own


def _ints(name, default=""):
    return [int(x) for x in os.environ.get(name, default).split(",") if x.strip()]


EPISODE_SEEDS = _ints("DEXICL_EPISODE_SEEDS", os.environ.get("DEXICL_SEED", "1"))     # test episodes (may be empty)
PRACTICE_SEEDS = _ints("DEXICL_PRACTICE_SEEDS", "201,203,205,207,209,211,213,215")  # cycled; keep disjoint from test / eval seeds
PRACTICE_TIME = float(os.environ.get("DEXICL_PRACTICE_SIM_TIME", "0"))               # simulated seconds for the whole practice phase
SIM_TIME = float(os.environ.get("DEXICL_EPISODE_SIM_TIME", "180"))                   # simulated seconds per test episode
MAX_QUERIES = int(os.environ.get("DEXICL_EPISODE_QUERIES", "40"))                   # experience queries per episode
PRIOR_PORT = os.environ.get("DEXICL_PRIOR_PORT")
FEEDBACK = os.environ.get("DEXICL_FEEDBACK", "full")                                 # full | success | none
RUNNER_KEY = os.environ.get("DEXICL_RUNNER_KEY")                                     # authorizes `advance` and `finalize` (the harness, not the agent)
GATED = os.environ.get("DEXICL_GATED", "0") == "1"                                   # test episodes start only on `advance` (policy evaluation)
IMG = int(os.environ.get("DEXICL_AGENT_IMG", "448"))
DEPTH = os.environ.get("DEXICL_AGENT_DEPTH", "1") == "1"
CAMERA_INFO = os.environ.get("DEXICL_AGENT_CAMERA_INFO", "1") == "1"
CONTACTS = os.environ.get("DEXICL_AGENT_CONTACTS", "named")                          # named | none
assert FEEDBACK in ("full", "success", "none") and CONTACTS in ("named", "none")
CONTROL_DT = 0.05                                                                    # one control tick (IK_DT of the env)
MAX_JOINT_VEL = {"arm": 1.5, "hand": 6.0}                                            # rad/s safety clamps
MAX_COMMAND_S = 10.0                                                                 # longest single motion
CART_SEGMENT_TICKS = 4                                                               # a Cartesian move is joint-linear over 0.2 s pieces
CART_TOL = (0.01, 0.1)                                                               # m, rad: a waypoint farther than this is unreachable
PRIVILEGED = ("object_pos", "object_height", "object_init", "steps")                # never part of the feedback


def step_targets(env, start, goal, n, substeps):
    """LEGACY stepper, kept only so that logs written before STEPPER = 2 replay exactly (dexicl.trial_viewer). It runs the
    physics substeps once per arm, i.e. twice per control tick. Ramp joint position targets linearly from `start` to `goal`
    over n control ticks. start/goal: {side: {"arm": (7,), "hand": (22,)}}."""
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


def _copy(t):
    return {s: {k: v.copy() for k, v in t[s].items()} for s in A.SIDES}


def _rotvec(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-9:
        return np.zeros(3)
    return ang / (2 * math.sin(ang)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _rot(v):
    ang = float(np.linalg.norm(v))
    if ang < 1e-12:
        return np.eye(3)
    k = v / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class RobotService:
    def __init__(self):
        import importlib
        self.mod = importlib.import_module("dexicl.mw_env" if TASK in ("microwave", "pick", "ipad", "assembly", "bottle", "door", "cabinet") else "dexicl.env")   # scene constants, composite, eef<->pose
        self.substeps = int(round(CONTROL_DT / self.mod.PHYSICS_DT))
        self._build_env()
        self.phase = "practice" if PRACTICE_TIME > 0 else "test"
        assert self.phase == "practice" or EPISODE_SEEDS, "nothing to run: no practice time and no test episodes"
        self.episode, self.ep_results, self.ended, self.waiting, self.finalizing = 1, [], False, False, False
        self.seeds_used, self.phases_used = [], []
        self.practice_used, self.practice_i, self.test_i = 0.0, 0, 0
        self.ep_time, self.ep_queries, self.n_cmds = 0.0, 0, 0
        self.priors, self.fp, self.client = {}, None, None
        self.log = open(TRIAL_DIR / "steps.jsonl", "a")
        self._reset(self._next_seed(), first=True)

    def _build_env(self):
        self.env = make_env(img_size=IMG)
        m = self.env.model
        e = self.env
        self.arm_names = {s: [m.joint(j).name for j in e.arm_jnt[s]] for s in A.SIDES}
        self.hand_names = {s: list(A.HAND_JOINTS) for s in A.SIDES}
        self.lim = {s: {"arm": (m.jnt_range[e.arm_jnt[s], 0].copy(), m.jnt_range[e.arm_jnt[s], 1].copy()),
                        "hand": (np.array([A.HAND_JOINT_RANGE[j][0] for j in A.HAND_JOINTS]), np.array([A.HAND_JOINT_RANGE[j][1] for j in A.HAND_JOINTS]))}
                    for s in A.SIDES}
        # geoms of each arm + hand (everything below the body that carries the arm's first joint)
        root = {s: int(m.jnt_bodyid[e.arm_jnt[s][0]]) for s in A.SIDES}
        self.robot_geoms = {s: set() for s in A.SIDES}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b > 0:
                hit = [s for s in A.SIDES if b == root[s]]
                if hit:
                    self.robot_geoms[hit[0]].add(g); break
                b = int(m.body_parentid[b])
        self.home = {s: self.mod.PANDA_HOME.copy() if hasattr(self.mod, "PANDA_HOME") else None for s in A.SIDES}
        self.fp = None
        self.tracker = FC.Tracker(self.env)              # fingertip force loop; idle until set_fingertip_force

    # ---------------- episodes ----------------
    def _next_seed(self):
        if self.phase == "practice":
            seed = PRACTICE_SEEDS[self.practice_i % len(PRACTICE_SEEDS)]; self.practice_i += 1
        else:
            seed = EPISODE_SEEDS[self.test_i]; self.test_i += 1
        return seed

    def _reset(self, seed, first=False):
        try:
            obs = self.env.reset(seed=seed, side=SIDE)
        except Exception:                        # a broken simulator state must not end the trial: rebuild the scene once
            traceback.print_exc()
            try:
                if self.env.renderer is not None: self.env.renderer.close()
            except Exception:
                pass
            self.env = None
            self._build_env()
            obs = self.env.reset(seed=seed, side=SIDE)
        if INSTRUCTION:
            self.env.instruction = INSTRUCTION
        self.tracker.reset()
        self.seed = seed
        self.seeds_used.append(seed); self.phases_used.append(self.phase)
        self.ep_time, self.ep_queries, self.ticks = 0.0, 0, 0
        self.ep_wall0 = time.time()                                    # wall clock of the episode (thinking included)
        self.targets = {s: {"arm": self.env.data.qpos[self.env.arm_qadr[s]].copy(), "hand": np.zeros(22)} for s in A.SIDES}
        name = "server_obs_0000" if first else f"obs_e{self.episode:02d}_0000"
        (TRIAL_DIR / f"{name}.png").write_bytes(png_bytes(obs["composite"]))
        (TRIAL_DIR / f"{name}.txt").write_text(self.state_text())

    def _log(self, entry):
        entry = {"episode": self.episode, "phase": self.phase, "t": round(self.ep_time, 3), "wall": round(time.time() - self.ep_wall0, 1),
                 "ts": round(time.time(), 2),          # epoch seconds: lines up robot motions with the agent's commands (stream_ts.txt)
                 "step": self.env.step_count, "stepper": STEPPER, **entry}
        self.log.write(json.dumps(entry) + "\n"); self.log.flush()

    def _tick(self, a0, a1):
        """One control tick from targets a0 to a1; keeps the env's 0.1 s step clock and hooks going."""
        FC.step_tick(self.env, a0, a1, self.substeps, self.tracker)
        self.ticks += 1
        if self.ticks % 2 == 0:
            self.env.step_count += 1
            self.env._on_step()

    def _spend(self, seconds):
        self.ep_time += seconds
        if self.phase == "practice":
            self.practice_used += seconds

    def _left(self):
        return max(0.0, PRACTICE_TIME - self.practice_used) if self.phase == "practice" else max(0.0, SIM_TIME - self.ep_time)

    def feedback(self, metrics):
        if FEEDBACK == "none":
            return {}
        if FEEDBACK == "success":
            return {"success": bool(metrics.get("success"))}
        return {k: v for k, v in metrics.items() if k not in PRIVILEGED}

    def _end_episode(self, reason, extra=None):
        """Score the current episode and move on. Never raises: scoring and the reset are each guarded."""
        e = self.env
        try:
            for _ in range(int(round(1.0 / CONTROL_DT))):          # hold the joint targets 1 s (physics only, no IK)
                self._tick(self.targets, self.targets)
            self._spend(1.0)
        except Exception:
            traceback.print_exc()
        try:
            metrics = e.metrics()
        except Exception as ex:
            traceback.print_exc(); metrics = {"success": False, "scoring_error": f"{type(ex).__name__}: {ex}"}
        res = {"reason": reason, "episode": self.episode, "phase": self.phase, "seed": self.seed, "side": SIDE, "sim_time": round(self.ep_time, 2),
               "wall_s": round(time.time() - self.ep_wall0, 1),
               "queries": self.ep_queries, "commands": self.n_cmds, "object_init": getattr(e, "object_init", None), **metrics, **(extra or {})}
        self.ep_results.append(res)
        (TRIAL_DIR / f"result_e{self.episode:02d}.json").write_text(json.dumps(res, indent=1))
        self._log({"episode_end": reason, "success": bool(res.get("success")), "call": self.n_cmds, "seed": self.seed})
        fb = self.feedback(metrics)
        head = f"Episode {self.episode} ({self.phase}, layout seed {self.seed}) ended: {reason}." + (f" Scored: {json.dumps(fb)}." if fb else "")
        was = self.phase
        if self.phase == "practice" and (reason == "start_test" or self.practice_used >= PRACTICE_TIME):
            self.phase = "test"
            head += " The practice phase is over."
        if self.finalizing or (self.phase == "test" and self.test_i >= len(EPISODE_SEEDS)):
            return self._finish(head, reason, metrics, extra)
        if GATED and was == "test":
            self.waiting = True                                    # the evaluator starts the next episode
            head += " Waiting for the evaluator to start the next episode."
            return {"message": head, "text": head, "episode_over": True, "feedback": fb, **self.budget()}
        return self._begin_next(head, fb)

    def _begin_next(self, head, fb=None):
        self.episode += 1
        self._reset(self._next_seed())
        if self.phase == "practice":
            head += f"\nPractice episode {self.episode} starts now: new object layout (seed {self.seed}); {self._left():.0f} s of practice time left."
        else:
            head += (f"\nTest episode {self.test_i} of {len(EPISODE_SEEDS)} starts now: new object layout, {SIM_TIME:.0f} s of simulated time, "
                     "no resets and no scoring feedback.")
        obs = self.observe(True)
        return {**obs, "message": head.strip(), "text": head.strip() + "\n\n" + obs["text"], "feedback": fb or {}, "episode_over": True, **self.budget()}

    def _finish(self, head, reason, metrics, extra):
        test = [r for r in self.ep_results if r["phase"] == "test"]
        summary = {"reason": reason, "side": SIDE, **metrics, **(extra or {}), "protocol_version": PROTOCOL_VERSION,
                   "n_episodes": len(self.ep_results), "episode_seeds": self.seeds_used, "episode_phase": self.phases_used,
                   "episode_success": [bool(r.get("success")) for r in self.ep_results], "episode_calls": [r["commands"] for r in self.ep_results],
                   "episode_reason": [r["reason"] for r in self.ep_results], "practice_sim_time": round(self.practice_used, 2),
                   "episode_sim_time": [r["sim_time"] for r in self.ep_results], "episode_wall_s": [r["wall_s"] for r in self.ep_results],
                   "test_seeds": [r["seed"] for r in test], "test_success": [bool(r.get("success")) for r in test],
                   "success": bool(test and all(r.get("success") for r in test))}
        (TRIAL_DIR / "result.json").write_text(json.dumps(summary, indent=1))
        self.ended = True
        head += "\nThe session with the robot is over: nothing further can be commanded."
        return {"message": head, "text": head, "episode_over": True, "feedback": self.feedback(metrics), **self.budget()}

    def advance(self, key):
        if not RUNNER_KEY or key != RUNNER_KEY:
            return {"error": "not permitted"}
        if self.ended:
            return {"ended": True, **self.budget()}
        if not self.waiting:
            return {"error": "the current episode has not ended"}
        self.waiting = False
        return {**self._begin_next(""), "ended": False}

    def finalize(self, key):
        """The harness closes the session: score what is in progress (unless an episode just ended) and write result.json."""
        if not RUNNER_KEY or key != RUNNER_KEY:
            return {"error": "not permitted"}
        if not self.ended:
            self.finalizing = True
            if self.waiting:
                last = self.ep_results[-1]
                self._finish("", last["reason"], {k: v for k, v in last.items() if k in ("success",)}, None)
            else:
                self._end_episode("session_end")
        return {"ended": True, **self.budget()}

    def reset_op(self, same=False):
        if self.phase != "practice":
            return {"error": "reset is only available in the practice phase"}
        if same:
            self.practice_i -= 1
        return self._end_episode("practice_reset")

    def score_op(self):
        if self.phase != "practice" or FEEDBACK == "none":
            return {"error": "score is only available in the practice phase"}
        return {"feedback": self.feedback(self.env.metrics()), **self.budget()}

    def start_test(self):
        if self.phase != "practice":
            return {"error": "the practice phase is already over"}
        return self._end_episode("start_test")

    # ---------------- state ----------------
    def budget(self):
        b = {"phase": "ended" if self.ended else self.phase, "episode": self.episode, "ended": self.ended, "waiting": self.waiting,
             "sim_time_used": round(self.ep_time, 2), "sim_time_left": round(self._left(), 2),
             "practice_sim_time": PRACTICE_TIME, "practice_sim_time_used": round(self.practice_used, 2),
             "sim_time_per_episode": SIM_TIME, "test_episode": self.test_i if self.phase == "test" else 0, "n_test_episodes": len(EPISODE_SEEDS)}
        if PRIOR_PORT:
            b.update({"queries_used": self.ep_queries, "queries_per_episode": MAX_QUERIES})
        return b

    def _fp(self):
        if self.fp is None:
            from dexicl.prior import FingerPrior
            self.fp = FingerPrior(self.env)
        return self.fp

    def fingertips(self, s):
        return self._fp().robot_tips(self.env, s)

    def _site_pose(self, s, data=None):
        d = data or self.env.data
        sid = self.env.grasp_site[s]
        return d.site_xpos[sid] - self.mod.FRAME_ORIGIN, d.site_xmat[sid].reshape(3, 3).copy()

    def camera_poses(self):
        """Current pose of every camera in the task frame, OpenCV convention (x right, y down, z forward into the scene)."""
        m, d = self.env.model, self.env.data
        out = {}
        for c in CAMERAS:
            cid = m.camera(self.mod.CAM_NAMES[c]).id
            R = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            out[c] = {"pos": (d.cam_xpos[cid] - self.mod.FRAME_ORIGIN).round(5).tolist(), "R": R.round(6).tolist()}
        return out

    def camera_intrinsics(self):
        m = self.env.model
        out = {}
        for c in CAMERAS:
            f = 0.5 * IMG / math.tan(math.radians(float(m.cam_fovy[m.camera(self.mod.CAM_NAMES[c]).id])) / 2)
            out[c] = {"width": IMG, "height": IMG, "fx": round(f, 3), "fy": round(f, 3), "cx": IMG / 2, "cy": IMG / 2,
                      "mount": "fixed" if c == "front_cam" else f"moves with the {c.split('_')[0]} hand"}
        return out

    def contacts(self):
        """External contacts of each arm + hand: which link touches which body, with the normal force (N)."""
        m, d = self.env.model, self.env.data
        f6 = np.zeros(6); agg = {}
        for i in range(d.ncon):
            c = d.contact[i]
            for s in A.SIDES:
                own = self.robot_geoms[s]
                a_in, b_in = c.geom1 in own, c.geom2 in own
                if a_in == b_in:                      # not this arm, or the arm touching itself
                    continue
                mine, other = (c.geom1, c.geom2) if a_in else (c.geom2, c.geom1)
                mujoco.mj_contactForce(m, d, i, f6)
                o_side = [t for t in A.SIDES if other in self.robot_geoms[t]]
                o_name = f"{o_side[0]} arm/hand" if o_side else (m.body(m.geom_bodyid[other]).name or "world")
                link = m.body(m.geom_bodyid[mine]).name.replace(f"benchhand_{s}_native_{s}_", "")
                k = (s, link, o_name)
                agg[k] = agg.get(k, 0.0) + abs(float(f6[0]))
        return [{"side": s, "link": link, "touching": o, "force_N": round(f, 2)} for (s, link, o), f in sorted(agg.items()) if f > 0.05]

    def state(self):
        e, d = self.env, self.env.data
        st = {"sim_time": round(self.ep_time, 3), "episode": self.episode, "phase": self.phase}
        for s in A.SIDES:
            st[f"{s}_arm_q"] = d.qpos[e.arm_qadr[s]].round(4).tolist()
            st[f"{s}_arm_qd"] = d.qvel[e.arm_dofs[s]].round(3).tolist()
            st[f"{s}_arm_torque"] = d.actuator_force[e.arm_act[s]].round(2).tolist()
            st[f"{s}_hand_q"] = d.qpos[e.hand_qadr[s]].round(3).tolist()
            st[f"{s}_fingertip_force_N"] = {k: round(v, 2) for k, v in e.fingertip_forces(s).items()}
            st[f"{s}_fingertips_m"] = self.fingertips(s).round(4).tolist()
            st[f"{s}_grasp_site"] = e.eef_state(s).round(4).tolist()   # x y z yaw pitch roll of the grasp site, task frame
            p, R = self._site_pose(s)
            st[f"{s}_hand_R"] = R.round(5).tolist()                    # columns: palm normal, thumb-side axis (right hand), finger direction
            if self.tracker.target[s]:
                st[f"{s}_force_control"] = self.tracker.status(s)       # per finger with a force target: target, measured (filtered), curl
        if CONTACTS == "named":
            st["contacts"] = self.contacts()
        if CAMERA_INFO:
            st["camera_poses"] = self.camera_poses()
        return st

    def state_text(self):
        st = self.state()
        lines = [f"Instruction: {self.env.instruction}", f"phase={st['phase']}  episode={st['episode']}  sim_time={st['sim_time']} s"]
        for s in A.SIDES:
            lines.append(f"{s}_arm_q: {st[f'{s}_arm_q']}  torque: {st[f'{s}_arm_torque']}")
            lines.append(f"{s}_grasp_site(x,y,z,yaw,pitch,roll): {st[f'{s}_grasp_site']}")
            lines.append(f"{s}_hand_q: {st[f'{s}_hand_q']}")
            lines.append(f"{s}_fingertips_m: " + " ".join(f"{f}={tuple(round(v, 3) for v in p)}" for f, p in zip(A.FINGERS, st[f'{s}_fingertips_m'])))
            lines.append(f"{s}_fingertip_force_N: {st[f'{s}_fingertip_force_N']}")
        if CONTACTS == "named":
            lines.append("contacts: " + ("; ".join(f"{c['side']} {c['link']} on {c['touching']} {c['force_N']} N" for c in st["contacts"]) or "none"))
        return "\n".join(lines)

    def observe(self, images=True, depth=False):
        r = {"state": self.state(), "text": self.state_text(), "step": self.env.step_count, "instruction": self.env.instruction}
        rn = self.env.renderer
        if images and rn is not None:
            imgs = {c: self.env.render(c) for c in CAMERAS}
            r["images"] = {c: png_bytes(imgs[c]) for c in CAMERAS}
            r["composite"] = png_bytes(self.mod.composite(imgs, self.env.step_count))
            if depth and DEPTH:
                rn.enable_depth_rendering()
                try:
                    r["depth"] = {}
                    for c in CAMERAS:
                        rn.update_scene(self.env.data, camera=self.mod.CAM_NAMES[c])
                        r["depth"][c] = np.clip(rn.render() * 1000.0, 0, 65535).astype(np.uint16).tobytes()   # millimetres along the optical axis
                    r["depth_shape"] = [IMG, IMG]
                finally:
                    rn.disable_depth_rendering()
        return r

    # ---------------- control ----------------
    def _stop_reason(self, stop_on):
        """Why a guarded motion should stop now (None: keep going). stop_on:
        {"fingertip_force": {side: newtons | {finger: newtons}}, "contact_force": {side: newtons}}."""
        if not stop_on:
            return None
        for s, thr in (stop_on.get("fingertip_force") or {}).items():
            f = self.env.fingertip_forces(s)
            for finger, v in f.items():
                lim = thr.get(finger) if isinstance(thr, dict) else thr
                if lim is not None and v >= float(lim):
                    return f"{s} {finger} fingertip force {v:.1f} N >= {float(lim):.1f} N"
        if stop_on.get("contact_force"):
            tot = {s: 0.0 for s in A.SIDES}
            for c in self.contacts():
                tot[c["side"]] += c["force_N"]
            for s, lim in stop_on["contact_force"].items():
                if tot[s] >= float(lim):
                    return f"{s} arm/hand contact force {tot[s]:.1f} N >= {float(lim):.1f} N"
        return None

    def _check_stop_on(self, stop_on):
        if stop_on is None:
            return None
        if not isinstance(stop_on, dict) or set(stop_on) - {"fingertip_force", "contact_force"}:
            return "stop_on takes the keys 'fingertip_force' and 'contact_force'"
        for k in stop_on:
            if not isinstance(stop_on[k], dict) or set(stop_on[k]) - set(A.SIDES):
                return f"stop_on[{k!r}] must be a dict keyed by 'left' / 'right'"
        return None

    def _run(self, goal, n, note, stop_on=None, extra_log=None):
        """Ramp from the current targets to `goal` over up to n ticks; stops early on a stop_on condition or when the phase's
        time is used up. Logs what actually ran (ticks, target reached) so the replay is exact."""
        start = _copy(self.targets)
        n = max(1, min(n, int(math.ceil(self._left() / CONTROL_DT)) or 1))
        done_ticks, why = 0, None
        reached = start
        for i in range(n):
            a0 = {s: {k: start[s][k] + (i / n) * (goal[s][k] - start[s][k]) for k in ("arm", "hand")} for s in A.SIDES}
            a1 = {s: {k: start[s][k] + ((i + 1) / n) * (goal[s][k] - start[s][k]) for k in ("arm", "hand")} for s in A.SIDES}
            self._tick(a0, a1)
            done_ticks, reached = i + 1, a1
            why = self._stop_reason(stop_on)
            if why:
                break
        self.targets = _copy(reached)
        self._spend(done_ticks * CONTROL_DT)
        self.n_cmds += 1
        self._log({"call": self.n_cmds, "cmd": {f"{s}_{p}": reached[s][p].tolist() for s in A.SIDES for p in ("arm", "hand")},   # full precision: the replay must be exact
                   "ticks": done_ticks, "duration": round(done_ticks * CONTROL_DT, 3), "note": note, "stopped": why,
                   "object_pos": self.env.object_pos().round(4).tolist(), "success_now": bool(self.env.success()),
                   "state": {k: v for k, v in self.state().items() if "force" in k or k.endswith("_grasp_site")}, **(extra_log or {})})
        return done_ticks, why

    def set_fingertip_force(self, side, forces):
        """Force targets (N) for the fingertips of one hand: {finger: newtons}; None, {} or 0 for a finger releases it. The
        loop then runs during every later motion (and holds) until changed. See dexicl.force_control."""
        if (err := self._blocked()): return err
        if side not in A.SIDES:
            return {"error": "side must be 'left' or 'right'"}
        forces = forces or {}
        if not isinstance(forces, dict) or set(forces) - set(FC.FINGERS):
            return {"error": f"forces must be a dict keyed by {', '.join(FC.FINGERS)}"}
        try:
            vals = {f: float(v or 0) for f, v in forces.items()}
        except (TypeError, ValueError):
            return {"error": "force targets must be numbers (newtons)"}
        if any(not math.isfinite(v) or v < 0 for v in vals.values()):
            return {"error": "force targets must be finite and >= 0"}
        cur = self.tracker.targets(); cur[side] = vals
        self.tracker.set_targets(cur)
        capped = [f for f, v in vals.items() if v > FC.FORCE_MAX]
        self._log({"force_targets": self.tracker.targets()})
        return {"force_targets": self.tracker.targets().get(side, {}), "capped_to_N": FC.FORCE_MAX if capped else None, **self.budget()}

    def _after_motion(self, out):
        if self._left() <= 0 and not self.ended:
            return {**out, **self._end_episode("practice_time_exhausted" if self.phase == "practice" else "time_budget_exhausted")}
        return out

    def _blocked(self):
        if self.ended:
            return {"error": "the session with the robot has ended"}
        if self.waiting:
            return {"error": "this episode is over; waiting for the evaluator to start the next one"}
        return None

    def command(self, targets, duration, note="", stop_on=None):
        """Joint position targets (any subset: left_arm[7], right_arm[7], left_hand[22], right_hand[22]) reached by linear
        interpolation over `duration` seconds (multiples of 0.05 s), with joint limits and a velocity clamp."""
        if (err := self._blocked()): return err
        if (bad := self._check_stop_on(stop_on)): return {"error": bad}
        n = max(1, int(round(min(float(duration), MAX_COMMAND_S) / CONTROL_DT)))
        goal = _copy(self.targets)
        clamped = []
        if float(duration) > MAX_COMMAND_S:
            clamped.append(f"duration limited to {MAX_COMMAND_S:.0f} s")
        for key, arr in targets.items():
            s, _, part = key.partition("_")
            if s not in A.SIDES or part not in ("arm", "hand"):
                return {"error": f"unknown target {key!r}; use left_arm, right_arm (7 values), left_hand, right_hand (22 values)"}
            v = np.asarray(arr, dtype=float).reshape(-1)
            if v.shape[0] != (7 if part == "arm" else 22) or not np.all(np.isfinite(v)):
                return {"error": f"{key} needs {7 if part == 'arm' else 22} finite values, got {v.shape[0]}"}
            lo, hi = self.lim[s][part]
            vc = np.clip(v, lo, hi)
            if np.any(np.abs(vc - v) > 1e-9):
                clamped.append(f"{key} clamped to joint limits")
            vmax = MAX_JOINT_VEL[part] * n * CONTROL_DT
            dv = vc - goal[s][part]
            if np.abs(dv).max() > vmax:
                vc = goal[s][part] + np.clip(dv, -vmax, vmax); clamped.append(f"{key} limited to {MAX_JOINT_VEL[part]} rad/s")
            goal[s][part] = vc
        ticks, why = self._run(goal, n, note, stop_on, {"clamped": clamped})
        rep = f"executed {ticks * CONTROL_DT:.2f} s" + (f" of {n * CONTROL_DT:.2f} s, stopped: {why}" if why else "") + (f"; {'; '.join(clamped)}" if clamped else "")
        return self._after_motion({"report": rep, "clamped": clamped, "stopped": why, "completed": why is None and ticks == n, **self.budget()})

    def move_cartesian(self, side, pos, rpy, duration, hand=None, note="", stop_on=None):
        """Move one hand's grasp site in a straight line (rotation interpolated) to task-frame `pos` / `rpy`, as joint-linear
        pieces of 0.2 s solved by the arm IK from the previous piece. Stops at the last reachable waypoint."""
        if (err := self._blocked()): return err
        if (bad := self._check_stop_on(stop_on)): return {"error": bad}
        if side not in A.SIDES:
            return {"error": "side must be 'left' or 'right'"}
        e = self.env
        d2 = mujoco.MjData(e.model); d2.qpos[:] = e.data.qpos; d2.qpos[e.arm_qadr[side]] = self.targets[side]["arm"]
        mujoco.mj_kinematics(e.model, d2)
        p0, R0 = self._site_pose(side, d2)
        p1w, R1 = self.mod.eef_to_pose(np.r_[np.asarray(pos, float), np.asarray(rpy, float)]); p1 = p1w - self.mod.FRAME_ORIGIN
        rv = _rotvec(R1 @ R0.T)
        n_seg = max(1, int(math.ceil(min(float(duration), MAX_COMMAND_S) / (CART_SEGMENT_TICKS * CONTROL_DT))))
        h0 = self.targets[side]["hand"].copy()
        h1 = h0 if hand is None else np.clip(np.asarray(hand, float).reshape(-1), *self.lim[side]["hand"])
        if h1.shape[0] != 22:
            return {"error": "hand needs 22 values"}
        q = self.targets[side]["arm"].copy()
        ran, why, frac, slowed = 0, None, 0.0, False
        for k in range(1, n_seg + 1):
            a = k / n_seg
            p = p0 + a * (p1 - p0); R = _rot(a * rv) @ R0
            sol = self._ik_from(side, p + self.mod.FRAME_ORIGIN, R, q, iters=60)
            if sol["position_error_m"] > CART_TOL[0] or sol["orientation_error_rad"] > CART_TOL[1]:
                why = (f"waypoint at {a:.0%} of the path is not reachable from the current arm configuration "
                       f"(error {sol['position_error_m'] * 100:.1f} cm, {sol['orientation_error_rad']:.2f} rad)")
                break
            qn = np.asarray(sol["arm_q"])
            ticks = CART_SEGMENT_TICKS
            need = float(np.abs(qn - q).max()) / (MAX_JOINT_VEL["arm"] * CONTROL_DT)
            if need > ticks:
                ticks, slowed = int(math.ceil(need)), True
            goal = _copy(self.targets)
            goal[side]["arm"] = qn; goal[side]["hand"] = h0 + a * (h1 - h0)
            t, why = self._run(goal, ticks, (note + f" (straight-line move, piece {k} of {n_seg})") if note else "", stop_on, {"cartesian": [k, n_seg]})
            ran += t; q = self.targets[side]["arm"].copy()
            frac = a if why is None else (k - 1 + t / ticks) / n_seg
            if why or self._left() <= 0:
                break
        rep = (f"executed {ran * CONTROL_DT:.2f} s, {frac:.0%} of the path" + (f"; stopped: {why}" if why else "")
               + ("; slowed to respect the joint speed limit" if slowed else ""))
        return self._after_motion({"report": rep, "stopped": why, "completed": why is None and frac >= 1.0 - 1e-9, "fraction": round(frac, 3),
                                   "grasp_site": e.eef_state(side).round(4).tolist(), **self.budget()})

    # ---------------- kinematics helpers ----------------
    def _ik_from(self, side, p_t, R_t, q0, iters=200):
        """Damped least squares on the grasp-site Jacobian from q0, with a weak pull toward the home posture in the null space
        (keeps the arm away from its joint limits). p_t in world coordinates."""
        e, m = self.env, self.env.model
        lo, hi = self.lim[side]["arm"]
        d2 = mujoco.MjData(m); d2.qpos[:] = e.data.qpos
        adr = np.array(e.arm_qadr[side]); dofs = np.array(e.arm_dofs[side]); sid = e.grasp_site[side]
        q = np.clip(np.asarray(q0, float), lo + 1e-3, hi - 1e-3)
        home = self.home[side] if self.home[side] is not None else 0.5 * (lo + hi)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        for _ in range(iters):
            d2.qpos[adr] = q; mujoco.mj_kinematics(m, d2); mujoco.mj_comPos(m, d2)
            p = d2.site_xpos[sid]; R = d2.site_xmat[sid].reshape(3, 3)
            e_p = p_t - p; e_r = _rotvec(R_t @ R.T)
            if np.linalg.norm(e_p) < 5e-4 and np.linalg.norm(e_r) < 2e-3:
                break
            mujoco.mj_jacSite(m, d2, jp, jr, sid)
            J = np.vstack([jp[:, dofs], 0.5 * jr[:, dofs]]); err = np.r_[e_p, 0.5 * e_r]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ err + (np.eye(7) - Jp @ J) @ (0.05 * (home - q))
            nrm = np.linalg.norm(dq)
            if nrm > 0.25:
                dq *= 0.25 / nrm
            q = np.clip(q + dq, lo + 1e-3, hi - 1e-3)
        d2.qpos[adr] = q; mujoco.mj_kinematics(m, d2); mujoco.mj_comPos(m, d2)
        return {"arm_q": q.round(5).tolist(), "position_error_m": round(float(np.linalg.norm(p_t - d2.site_xpos[sid])), 4),
                "orientation_error_rad": round(float(np.linalg.norm(_rotvec(R_t @ d2.site_xmat[sid].reshape(3, 3).T))), 4),
                "limit_margin_rad": round(float(np.minimum(q - lo, hi - q).min()), 3)}

    def ik(self, side, pos, rpy, q0=None, seeds="auto"):
        """Arm joint targets that put the grasp site at task-frame `pos` with yaw/pitch/roll `rpy`. Tries the current
        configuration (or q0) first; with seeds="auto" also the home posture and a few fixed perturbations of it, and
        returns the solution with the smallest error (ties: the one closest to the current configuration)."""
        e = self.env
        p_t, R_t = self.mod.eef_to_pose(np.r_[np.asarray(pos, float), np.asarray(rpy, float)])
        cur = e.data.qpos[e.arm_qadr[side]].copy()
        starts = [np.asarray(q0, float) if q0 is not None else cur]
        best = self._ik_from(side, p_t, R_t, starts[0])
        ok = lambda s: s["position_error_m"] <= 2e-3 and s["orientation_error_rad"] <= 2e-2
        tried = 1
        if seeds == "auto" and not ok(best) and self.home[side] is not None:
            rng = np.random.default_rng(0)
            cands = [self.home[side]] + [self.home[side] + rng.uniform(-0.6, 0.6, 7) for _ in range(6)]
            for c in cands:
                sol = self._ik_from(side, p_t, R_t, c); tried += 1
                key = lambda s: (round(s["position_error_m"] + 0.1 * s["orientation_error_rad"], 3), float(np.abs(np.asarray(s["arm_q"]) - cur).max()))
                if key(sol) < key(best):
                    best = sol
                if ok(best):
                    break
        return {**best, "reachable": ok(best), "seeds_tried": tried, "joint_travel_rad": round(float(np.abs(np.asarray(best["arm_q"]) - cur).max()), 3)}

    def fk(self, side, arm_q):
        e = self.env
        d2 = mujoco.MjData(e.model); d2.qpos[:] = e.data.qpos; d2.qpos[e.arm_qadr[side]] = np.asarray(arm_q, float); mujoco.mj_forward(e.model, d2)
        sid = e.grasp_site[side]
        return {"grasp_site": self.mod.pose_to_eef(d2.site_xpos[sid].copy(), d2.site_xmat[sid].reshape(3, 3).copy()).round(4).tolist(),
                "hand_R": d2.site_xmat[sid].reshape(3, 3).round(5).tolist()}

    def tips_to_joints(self, side, tips):
        fp = self._fp(); q = fp.q_from_tips(side, np.asarray(tips, float).reshape(5, 3), q_init=self.env.data.qpos[self.env.hand_qadr[side]])
        return {"hand_q": np.round(q, 5).tolist(), "fingertips_m": fp.tips_from_q(side, q).round(4).tolist()}

    def joints_to_tips(self, side, hand_q):
        return {"fingertips_m": self._fp().tips_from_q(side, np.asarray(hand_q, float)).round(4).tolist()}

    # ---------------- experience (optional) ----------------
    def _client(self):
        if self.client is None:
            from dexicl.prior import PriorClient
            self.client = PriorClient(PRIOR_PORT, os.environ.get("DEXICL_PRIOR_AUTHKEY", "vitra-prior"))
        return self.client

    def _query(self):
        if self.ended:
            return {"error": "the session with the robot has ended"}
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
    def spec(self):
        sp = {"protocol_version": PROTOCOL_VERSION, "task": TASK, "side": SIDE, "instruction": self.env.instruction, "control_dt": CONTROL_DT,
              "cameras": list(CAMERAS), "arm_joints": self.arm_names, "hand_joints": self.hand_names,
              "joint_limits": {f"{s}_{p}": [self.lim[s][p][0].tolist(), self.lim[s][p][1].tolist()] for s in A.SIDES for p in ("arm", "hand")},
              "max_joint_vel": MAX_JOINT_VEL, "max_command_s": MAX_COMMAND_S,
              "arm_torque_limit": list(getattr(self.mod, "FORCE", [])), "arm_home_q": {s: (self.home[s].tolist() if self.home[s] is not None else None) for s in A.SIDES},
              "grasp_site_in_hand_frame": [0.05, 0.0, 0.06], "image_size": IMG,
              "hand_joint_kp": self.tracker.kp[A.SIDES[-1]].round(3).tolist(), "fingertip_force_max_N": FC.FORCE_MAX, "depth": DEPTH, "feedback": FEEDBACK,
              "experience": bool(PRIOR_PORT), **self.budget()}
        if CAMERA_INFO:
            sp["camera_intrinsics"] = self.camera_intrinsics()
        return sp

    def handle(self, req):
        op = req.get("op")
        if op == "ping": return {"ok": True}
        if op == "spec": return self.spec()
        if op == "budget": return self.budget()
        if op == "observe": return {**self.observe(req.get("images", True), req.get("depth", False)), **self.budget()}
        if op == "command": return self.command(req.get("targets", {}), req.get("duration", CONTROL_DT), req.get("note", ""), req.get("stop_on"))
        if op == "move_cartesian":
            return self.move_cartesian(req["side"], req["pos"], req.get("rpy", [0, 0, 0]), req.get("duration", 1.0), req.get("hand"), req.get("note", ""), req.get("stop_on"))
        if op == "set_fingertip_force": return self.set_fingertip_force(req.get("side"), req.get("forces"))
        if op == "note":
            self._log({"note": req.get("text", "")}); return {"ok": True}
        if op == "ik": return self.ik(req["side"], req["pos"], req.get("rpy", [0, 0, 0]), req.get("q0"), req.get("seeds", "auto"))
        if op == "fk": return self.fk(req["side"], req["arm_q"])
        if op == "tips_to_joints": return self.tips_to_joints(req["side"], req["tips"])
        if op == "joints_to_tips": return self.joints_to_tips(req["side"], req["hand_q"])
        if op == "advance": return self.advance(req.get("key"))
        if op == "finalize": return self.finalize(req.get("key"))
        if op in ("reset", "score", "start_test", "done", "give_up"):
            if (err := self._blocked()): return err
            if op == "reset": return self.reset_op(bool(req.get("same", False)))
            if op == "score": return self.score_op()
            if op == "start_test": return self.start_test()
            if op == "done":
                return self._end_episode("done", {"summary": req.get("summary", ""), "hindsight": req.get("hindsight", "")})
            return self._end_episode("give_up", {"give_up_reason": req.get("reason", ""), "hindsight": req.get("hindsight", "")})
        if not PRIOR_PORT: return {"error": f"unknown op {op!r}"}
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
            try:
                conn = lis.accept()
            except Exception:                 # a client with the wrong token must not take the server down
                traceback.print_exc(); continue
            with conn:
                try:
                    while True:
                        req = conn.recv()
                        if req is None: break
                        try:
                            conn.send(svc.handle(req))
                        except Exception as e:
                            traceback.print_exc(); conn.send({"error": f"{type(e).__name__}: {e}"})
                except (EOFError, ConnectionResetError, BrokenPipeError):
                    pass


if __name__ == "__main__":
    main()
