"""One YAM + Sharpa episode inside the simulator process (runs in the Isaac Lab-Arena environment).

dex-agent-bench's own robot server (dex_agent_bench/yam_server.py ``Server``) owns the simulator, the reset to
the layout, every control tick, the task file's scoring and the run folder (rollout.mp4,
steps.jsonl, result.json), exactly as in that repository's other runs: same scene, arms, hands,
cameras, gains, 20 Hz control. This session adds the harness contract around it: identity-checked
RPC ops, agent observations (the three cameras, optional depth and calibration, the 58-number
state vector), action rows turned into joint targets with dex_agent_bench/yam_pcp.py ``to_target``, and
the operator files that dashboards and formal scoring read. Privileged state (object poses, the
score) stays in operator-only files.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from services.simulator.io import RejectedBeforeAction, action_execution_scope, reject_unless, require, write_json
from services.yam import tasks as T
from services.yam.rotation_math import hold_row
from services.yam.tools import FRAME_STRIDE

SCHEMA = "yam_operator_state_v1"
DT = 1.0 / T.CONTROL_HZ


class YamSession:
    def __init__(self, output, task, collection, *, include_depth):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.info = T.task_info(task)
        self.collection = int(collection)
        self.episode_mode = "formal" if self.collection == T.FORMAL_COLLECTION else "exploration"
        self.include_depth = bool(include_depth)
        self.cameras = list(T.CAMERAS)
        self.step_limit = self.info["step_limit"]
        self.server = None
        self.rows = None
        self.episode_id = None
        self.layout_id = None
        self.layout = None
        self.step_id = 0
        self.terminated = self.truncated = self.success = False
        self.invalid_reason = None
        self.finish_reason = None
        self.in_stay = False
        self.obs = None
        self.ik_unreachable = 0
        self.metadata = {
            "task": task, "benchmark": "yam", "instruction": self.info["instruction"], "cameras": self.cameras,
            "control_frequency_hz": T.CONTROL_HZ, "physics_seconds_per_step": T.PHYSICS_SECONDS_PER_STEP,
            "native_step_limit": self.step_limit, "action_dim": T.ACTION_DIM, "state_dim": T.STATE_DIM,
            "depth": self.include_depth, "frame_stride": FRAME_STRIDE, "episode_mode": self.episode_mode,
        }

    # ------------------------------------------------------------- environment
    def _build(self):
        root = T.repo_root()
        sys.path.insert(0, str(root / "dex_agent_bench"))          # yam_server.py imports its neighbours by name
        os.environ.update({
            "DEXBENCH_TRIAL_DIR": str(self.output / "trial"), "DEXBENCH_SEED": "1",
            "DEXBENCH_INSTRUCTION": self.info["instruction"],
            "DEXBENCH_EPISODE_SIM_TIME": str(self.step_limit / T.CONTROL_HZ),
            "DEXBENCH_YAM_TASK": self.info["task_file"], "DEXBENCH_YAM_DEPTH": "1" if self.include_depth else "0",
            "DEXBENCH_YAM_HAND": "sharpa", "DEXBENCH_YAM_EPISODES": "1",
            "DEXBENCH_DV_LAYOUT": str(self.layout["dv_layout"])})
        os.environ.setdefault("DEXBENCH_YAM_SHARPA_DIR", str(root / "data" / "yam_sharpa"))
        for name in ("DEXBENCH_YAM_TACTILE", "DEXBENCH_YAM_ALLOW_DEMO", "DEXBENCH_YAM_PCP_RECORD", "DEXBENCH_RUNNER_KEY"):
            os.environ.pop(name, None)
        import yam_pcp
        import yam_server

        self._pcp = yam_pcp
        self.server = yam_server.Server()
        self.rows = yam_pcp.Rows(self.server)

    def _state(self):
        return [float(v) for v in self.rows.row(self.server.obs["q"])]

    def _calibration(self):
        intrinsics, poses = {}, {}
        K, P = self.server.sim.camera_intrinsics(), self.server.sim.camera_poses()
        for camera in self.cameras:
            k, p = K[T.SIM_CAMERA[camera]], P[T.SIM_CAMERA[camera]]
            intrinsics[camera] = {"matrix": [[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]],
                                  "width": int(k["width"]), "height": int(k["height"])}
            poses[camera] = {"position_m": [float(v) for v in p["pos"]],
                             "quaternion_wxyz": [float(v) for v in self._pcp.quat_wxyz(np.asarray(p["R"], float))],
                             "frame": "world",
                             "convention": "camera looks along +Z, +X to the image right, +Y down the image; "
                                           "image row 0 at the top"}
        return intrinsics, poses

    def _agent_observation(self, *, depth=None):
        depth = self.include_depth if depth is None else depth
        raw = self.server.obs
        obs = {camera: np.ascontiguousarray(np.asarray(raw["images"][T.SIM_CAMERA[camera]])[..., :3]).astype(np.uint8)
               for camera in self.cameras}
        obs["state"] = self._state()
        obs["instruction"] = self.info["instruction"]
        obs["step_id"] = int(self.step_id)
        if depth:
            for camera in self.cameras:
                obs[f"{camera}_depth_m"] = np.asarray(raw["depth"][T.SIM_CAMERA[camera]], dtype=np.float32)
            obs["camera_intrinsics"], obs["camera_poses"] = self._calibration()
        return obs

    # ----------------------------------------------------------------- episode
    def reset(self, layout_id, source="agent", policy_version="mcp"):
        require(self.episode_id is None, "One fresh episode per process; no reset")
        self.layout_id = int(layout_id)
        self.layout = T.layout(self.task, self.collection, self.layout_id)
        started = time.monotonic()
        self._build()
        self.episode_id = f"{self.task}_{self.episode_mode}_{self.layout_id}_{uuid.uuid4().hex[:8]}"
        self.episode_dir = self.output / self.episode_id
        self.episode_dir.mkdir(parents=True)
        self.step_id = 0
        self.in_stay = False
        self.obs = self._agent_observation()
        sim, H = self.server.sim, self.server.H
        self.metadata.update({
            "hand_joint_names": list(H.HAND_JOINTS), "hand_joint_lower": [float(v) for v in sim.low[6:self.server.W]],
            "hand_joint_upper": [float(v) for v in sim.high[6:self.server.W]],
            "arm_base_position_m": {side: [float(v) for v in sim.bases[side]] for side in T.SIDES},
            "table_top_z_m": float(sim.task.table_top),
            "tool_point_in_wrist_frame_m": [float(v) for v in H.TOOL_OFFSET]})
        write_json(self.output / "reset.json", {
            "episode_id": self.episode_id, "task": self.task, "collection": self.collection,
            "layout_id": self.layout_id, "dv_layout": self.layout["dv_layout"], "source": source,
            "policy_version": policy_version, "native_step_limit": self.step_limit,
            "reset_seconds": round(time.monotonic() - started, 3), "started_at_unix_s": time.time()})
        (self.output / "reset.json").chmod(0o600)
        (self.output / "trial" / "dv_layout.json").write_text(json.dumps({"dv_layout": self.layout["dv_layout"]}))
        self._write_operator_state()
        return {"episode_id": self.episode_id, "step_id": 0, "native_step_limit": self.step_limit,
                "robot": {k: self.metadata[k] for k in ("hand_joint_names", "hand_joint_lower", "hand_joint_upper",
                                                         "arm_base_position_m", "table_top_z_m",
                                                         "tool_point_in_wrist_frame_m")}}

    def _ended(self):
        srv = self.server
        return bool(srv.ended or srv.success or srv.terminated or srv._left() < DT - 1e-9)

    def _close_episode(self):
        """End the server's episode as its own stepping loop does, once, and take its verdict."""
        srv = self.server
        if not srv.ended:
            if srv.success:
                srv._end("success")
            elif srv.terminated:
                srv._end("terminated: " + str(srv.terminated))
            else:
                srv._end("time_budget_exhausted")
        self.terminated, self.success = True, bool(srv.success)

    def _execute(self, rows, *, kind, note):
        """Run rows (or holds), one control tick each; keep every FRAME_STRIDE-th frame plus the
        final one. Operator state is written once, at the end of the call."""
        require(not (self.terminated or self.truncated), "Episode already ended")
        srv = self.server
        srv.t_first = srv.t_first or time.time()
        srv.calls += 1
        srv.note_text = note
        v0, t0, n0, unreachable0 = srv.frames / T.CONTROL_HZ, srv.t, srv.ticks, self.ik_unreachable
        frames, steps = [], []
        for row in rows:
            target, executed = row()
            srv.target = np.clip(target, srv.sim.low, srv.sim.high)
            srv._tick(srv.target)
            self.step_id += 1
            ended = self._ended()
            steps.append({"step_id": self.step_id, "executed_action": executed,
                          "terminated": ended, "truncated": False,
                          **({"success": bool(srv.success)} if ended else {})})
            if self.step_id % FRAME_STRIDE == 0 and not ended:
                frames.append(self._agent_observation(depth=False))
            if ended:
                break
        srv._log({"cmd": [float(x) for x in srv.target], "ticks": srv.ticks - n0, "duration": round(srv.t - t0, 3),
                  "note": note, "score": round(srv.score, 4), "v0": round(v0, 3),
                  "v1": round(srv.frames / T.CONTROL_HZ, 3), "rax": {"kind": kind, "step_id": self.step_id}})
        if self._ended():
            self._close_episode()
        self.obs = self._agent_observation()
        frames.append(self.obs)
        if self.terminated:
            self._write_summary("terminal")
        else:
            self._write_operator_state()
        return {"episode_id": self.episode_id, "step_id": self.step_id, "kind": kind,
                "observation_frequency_hz": T.CONTROL_HZ / FRAME_STRIDE, "control_frequency_hz": T.CONTROL_HZ,
                "frame_stride": FRAME_STRIDE, "frame_count": len(frames), "frames": frames, "steps": steps,
                "arm_poses_not_reached_by_ik": self.ik_unreachable - unreachable0,
                "terminated": self.terminated, "truncated": False,
                **({"success": self.success} if self.terminated else {})}

    def _row58(self, values):
        """An action row (rotation vectors) as the server's YAM58 target row (quaternions wxyz)."""
        from scipy.spatial.transform import Rotation

        out = []
        for k in range(2):
            arm = values[k * T.ARM_ACTION:(k + 1) * T.ARM_ACTION]
            out += [*arm[:3], *Rotation.from_rotvec(arm[3:6]).as_quat(scalar_first=True), *arm[6:]]
        return np.asarray(out, dtype=np.float64)

    def chunk_step(self, actions):
        matrix = np.asarray(actions, dtype=np.float64)
        reject_unless(matrix.ndim == 2 and matrix.shape[1] == T.ACTION_DIM and len(matrix) >= 1,
                      f"actions must be rows of {T.ACTION_DIM} numbers")
        reject_unless(bool(np.isfinite(matrix).all()), "actions must be finite")
        stats = {"ik_unreachable": 0}

        def row(values):
            def run():
                before = stats["ik_unreachable"]
                target = self._pcp.to_target(self.server, self._row58(values), stats)
                self.ik_unreachable += stats["ik_unreachable"] - before
                self.in_stay = False
                return target, values.tolist()
            return run

        return self._execute((row(r) for r in matrix), kind="action_rows", note=f"yam_step: {len(matrix)} rows")

    def hold(self, steps):
        reject_unless(type(steps) is int and steps >= 1, "steps must be a positive integer")
        held = {}

        def run():
            # The first held step targets the measured joints; consecutive holds keep that target.
            if not self.in_stay:
                self._stay_target = np.asarray(self.server.obs["q"], dtype=np.float64).copy()
                self._stay_row = hold_row(self._state())
            self.in_stay = True
            held["row"] = self._stay_row
            return self._stay_target, self._stay_row

        return self._execute((run for _ in range(steps)), kind="hold", note=f"yam_hold: {steps} steps")

    # ---------------------------------------------------------- operator files
    def _write_operator_state(self, reason=None):
        if self.episode_id is None:
            return
        srv = self.server
        state = {
            "schema": SCHEMA, "simulator_pid": os.getpid(), "updated_at_unix_s": time.time(),
            "benchmark": "yam", "task": self.task, "instruction": self.info["instruction"],
            "episode_id": self.episode_id, "collection": self.collection, "layout_id": self.layout_id,
            "dv_layout": self.layout["dv_layout"], "episode_mode": self.episode_mode,
            "step_id": int(self.step_id), "native_reference_step_limit": self.step_limit,
            "step_limit_enforced": True, "episode_step_limit": self.step_limit,
            "observation_file": f"{self.episode_id}/live.npz", "cameras": self.cameras, "reason": reason,
            "reward": {"native_success": bool(srv.success), "native_reward": float(srv.score),
                       "native_score_percent": 100.0 * float(srv.score),
                       "terminated": bool(self.terminated), "truncated": False,
                       "valid_for_success_rate": bool(self.terminated and not self.invalid_reason)},
            "env_info": {"score": float(srv.score), "ik_unreachable": int(self.ik_unreachable),
                         "sim_time_s": round(float(srv.t), 3)},
        }
        live = self.episode_dir / "live.npz"
        with open(live.with_suffix(".tmp"), "wb") as stream:
            np.savez(stream, **{camera: self.obs[camera] for camera in self.cameras if camera in self.obs})
        live.with_suffix(".tmp").replace(live)
        path = self.output / "operator_state.json"
        write_json(path, state)
        path.chmod(0o600)

    def _write_summary(self, reason):
        if self.episode_id is None:
            return
        reason = self.finish_reason or reason
        complete = bool(self.terminated)
        eligible = complete and not self.invalid_reason
        write_json(self.output / "evaluation_outcome.json", {
            "complete": complete, "valid_for_success_rate": eligible,
            "native_success": self.success if eligible else None,
            # Binary scoring, as the harness's DexJoCo backend: the task file's graded score stays in
            # the run folder's result.json (trial/) for the dex-agent-bench dashboard.
            "native_score": None if self.invalid_reason else (1.0 if self.success else 0.0),
            "valid_for_score": not self.invalid_reason, "score_source": "yam_task_success",
            "invalid_reason": self.invalid_reason, "status": "native_completed" if eligible else "incomplete",
            "reason": reason,
            "end_reason": "task_complete" if self.success else ("environment_terminated" if self.terminated else None),
            "native_control_steps": self.step_id, "native_reference_step_limit": self.step_limit,
            "step_limit_enforced": True, "episode_step_limit": self.step_limit})
        write_json(self.output / "summary.json", {
            "episode_id": self.episode_id, "step_id": self.step_id, "success": self.success,
            "terminated": self.terminated, "truncated": False, "complete": complete, "reason": reason,
            "control_dt": DT, "no_rollback": True, "collection": self.collection,
            "layout_id": self.layout_id, "dv_layout": self.layout["dv_layout"], "episode_mode": self.episode_mode})
        self._write_operator_state(reason=reason)

    def finish(self, reason):
        self.finish_reason = self.finish_reason or reason
        srv = self.server
        if srv is not None and not srv.ended:
            # Closed before the task ended it: scored as it stands, with no extra hold.
            srv._end("session_ended", {"closed_by": str(reason)})
            self.terminated, self.success = True, bool(srv.success)
        self._write_summary(reason)
        self._link_video()
        return {"episode_id": self.episode_id, "step_id": self.step_id, "reason": reason}

    def _link_video(self):
        video, link = self.output / "trial" / "rollout.mp4", self.output / "sensors.mp4"
        if video.exists() and not link.exists():
            try:
                os.link(video, link)
            except OSError:
                link.symlink_to(video)

    def close(self):
        srv = self.server
        if srv is not None and not srv.ended:
            srv._end("session_ended", {"closed_by": "process_exit"})
        self._link_video()

    # --------------------------------------------------------------- dispatch
    def _check_identity(self, episode_id, step_id):
        require(self.episode_id is not None, "No active episode")
        reject_unless(episode_id == self.episode_id, "Stale episode")
        reject_unless(int(step_id) == self.step_id, f"Stale step: {step_id} != {self.step_id}")

    def dispatch(self, op, args):
        with action_execution_scope(self, op):
            return self._dispatch(op, args)

    def _dispatch(self, op, args):
        if op == "metadata":
            return self.metadata
        if op == "reset":
            return self.reset(**args)
        if op == "finish_pilot":
            require(args["episode_id"] == self.episode_id, "Stale episode")
            return self.finish(str(args.get("reason", "finish")))
        self._check_identity(args["episode_id"], args["step_id"])
        data = {k: v for k, v in args.items() if k not in ("episode_id", "step_id")}
        if op == "observe":
            return self.obs
        if op == "chunk_step":
            return self.chunk_step(data["actions"])
        if op == "hold":
            return self.hold(int(data["steps"]))
        raise RejectedBeforeAction(f"Unknown op: {op}")
