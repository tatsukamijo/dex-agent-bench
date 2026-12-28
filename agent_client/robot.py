"""Robot client: the only way to observe and command the robot from the workspace. See README.md next to this file.

    from robot import Robot
    r = Robot()
    spec = r.spec()                   # task, instruction, joints and limits, camera calibration, budgets, phase
    obs = r.observe(depth=True)       # free: state, images (numpy), depth (metres); obs.save("step1") writes PNGs
    r.command({"right_arm": q7, "right_hand": q22}, duration=0.5, note="...")        # joint targets over 0.5 s
    r.move_cartesian("right", pos=[0.7, 0.0, 0.15], rpy=[0, 0, 0], duration=2.0)     # straight line of the grasp site
    r.ik("right", pos, rpy); r.fk("right", q7); r.tips_to_joints("right", tips5x3); r.joints_to_tips("right", q22)
    r.reset(); r.score(); r.start_test()          # practice phase only
    r.done(summary, hindsight) / r.give_up(reason, hindsight)

Units: joint angles rad, positions m, forces N, simulated time s.
"""
import io, os
from multiprocessing.connection import Client

import numpy as np
from PIL import Image

_BUDGET_KEYS = ("phase", "episode", "ended", "waiting", "sim_time_used", "sim_time_left", "practice_sim_time", "practice_sim_time_used",
                "sim_time_per_episode", "test_episode", "n_test_episodes", "queries_used", "queries_per_episode")


class Observation:
    def __init__(self, r):
        self.text = r.get("text", "")
        self.state = r.get("state", {})
        self.step = r.get("step")
        self.instruction = r.get("instruction")
        self.report = r.get("report", "")
        self.message = r.get("message", "")              # what the server said at an episode boundary (scores, what starts next)
        self.stopped = r.get("stopped")                  # why a guarded motion stopped early (None: it did not)
        self.completed = r.get("completed")
        self.feedback = r.get("feedback") or {}          # practice scoring / what the end of an episode reported
        self.episode_over = bool(r.get("episode_over"))
        self.images = {c: np.array(Image.open(io.BytesIO(b)).convert("RGB")) for c, b in (r.get("images") or {}).items()}
        self.composite = np.array(Image.open(io.BytesIO(r["composite"])).convert("RGB")) if r.get("composite") else None
        h, w = r.get("depth_shape") or (0, 0)
        self.depth = {c: np.frombuffer(b, dtype=np.uint16).reshape(h, w).astype(np.float32) / 1000.0 for c, b in (r.get("depth") or {}).items()}
        self.budget = {k: r[k] for k in _BUDGET_KEYS if k in r}
        self.ended = bool(r.get("ended"))

    def save(self, prefix="obs"):
        """Write the camera images as PNG files `<prefix>_<camera>.png` and `<prefix>_composite.png`; returns the paths."""
        paths = []
        for c, im in self.images.items():
            p = f"{prefix}_{c}.png"; Image.fromarray(im).save(p); paths.append(p)
        if self.composite is not None:
            p = f"{prefix}_composite.png"; Image.fromarray(self.composite).save(p); paths.append(p)
        return paths

    def __repr__(self):
        return f"Observation(step={self.step}, budget={self.budget})\n{self.report}\n{self.text}"


class Robot:
    def __init__(self, host="127.0.0.1", port=None, token=None):
        port = int(port or os.environ["SIM_PORT"]); token = token or os.environ["SIM_TOKEN"]
        self.conn = Client((host, port), authkey=token.encode())

    def _call(self, req):
        self.conn.send(req)
        r = self.conn.recv()
        if isinstance(r, dict) and "error" in r:
            raise RuntimeError(r["error"])
        return r

    def spec(self):
        return self._call({"op": "spec"})

    def budget(self):
        return self._call({"op": "budget"})

    def observe(self, images=True, depth=False):
        """Current state and cameras. Free. depth=True adds obs.depth[camera]: metres along the camera's optical axis."""
        return Observation(self._call({"op": "observe", "images": images, "depth": depth}))

    def _after(self, r, images):
        if r.get("episode_over"):                        # the motion ended the episode: r carries the message (+ the next observation)
            o = Observation(r)
        else:
            o = Observation({**r, **self._call({"op": "observe", "images": images})})
        o.report = r.get("report", "") + ("\n" + r["message"] if r.get("message") else "")
        o.stopped, o.completed = r.get("stopped"), r.get("completed")
        o.budget.update({k: r[k] for k in _BUDGET_KEYS if k in r})
        return o

    def command(self, targets, duration=0.05, note="", stop_on=None, images=False):
        """Joint position targets, ramped linearly over `duration` seconds (multiples of the 0.05 s control tick, at most
        spec()['max_command_s']). `targets`: any subset of {"left_arm": 7 values, "right_arm": 7, "left_hand": 22,
        "right_hand": 22} (rad, absolute); joints not listed hold their current target. Joint limits and a velocity clamp
        apply. `stop_on` makes the motion guarded: it stops at the first control tick where a condition holds, and the
        targets stay where the motion stopped, e.g. {"fingertip_force": {"right": 2.0}} (any right fingertip >= 2 N),
        {"fingertip_force": {"right": {"thumb": 1.0, "index": 1.0}}}, {"contact_force": {"right": 5.0}} (all external
        contact on the right arm and hand, summed). Returns the observation after the motion (obs.report, obs.stopped,
        obs.completed); cameras only if images=True."""
        tg = {k: np.asarray(v, dtype=float).reshape(-1).tolist() for k, v in targets.items()}
        return self._after(self._call({"op": "command", "targets": tg, "duration": float(duration), "note": str(note), "stop_on": stop_on}), images)

    def move_cartesian(self, side, pos, rpy=(0.0, 0.0, 0.0), duration=1.0, hand=None, note="", stop_on=None, images=False):
        """Move one hand's grasp site along a straight line to task-frame `pos` (m) with yaw/pitch/roll `rpy` (rad), the
        rotation interpolated, in `duration` seconds; `hand` (22 values) is ramped along the way if given. The arm follows
        the inverse kinematics continuously from where it is, so it cannot jump to another arm configuration; if a point of
        the line is not reachable the motion stops there (obs.stopped says so). `stop_on` as in command()."""
        req = {"op": "move_cartesian", "side": side, "pos": [float(x) for x in pos], "rpy": [float(x) for x in rpy], "duration": float(duration),
               "note": str(note), "stop_on": stop_on}
        if hand is not None:
            req["hand"] = np.asarray(hand, dtype=float).reshape(-1).tolist()
        return self._after(self._call(req), images)

    def set_fingertip_force(self, side, forces=None):
        """Force control of the fingertips of one hand. `forces`: {finger: newtons} for any of thumb, index, middle, ring,
        pinky (at most spec()['fingertip_force_max_N'] each); None or {} switches it off for that hand, and a finger left
        out or set to 0 is released. A finger with a force target closes further, on top of its commanded joint
        targets, until its fingertip pad reads the target force, and keeps tracking it during every later motion (use
        command({}, duration) to let time pass). Uses no simulated time itself. obs.state['<side>_force_control'] shows
        target, measured force and curl (0..1, how much of the extra closing range is used) per finger."""
        return self._call({"op": "set_fingertip_force", "side": side, "forces": forces})

    def note(self, text):
        """Free: record a note for the human watching the replay."""
        return self._call({"op": "note", "text": str(text)})

    def ik(self, side, pos, rpy=(0.0, 0.0, 0.0), q0=None, seeds="auto"):
        """7 arm joint angles placing the grasp site at task-frame `pos` (m) with yaw/pitch/roll `rpy` (rad). Solved from
        the current configuration (or `q0`); if that fails, from the home posture and a few variations of it
        (seeds="auto"; seeds=None keeps to the first start). Returns {'arm_q', 'position_error_m', 'orientation_error_rad',
        'reachable', 'limit_margin_rad' (distance of the closest joint to its limit), 'joint_travel_rad' (largest joint
        change from the current configuration: a large value means a different arm configuration)}."""
        req = {"op": "ik", "side": side, "pos": [float(x) for x in pos], "rpy": [float(x) for x in rpy], "seeds": seeds}
        if q0 is not None:
            req["q0"] = [float(x) for x in q0]
        return self._call(req)

    def fk(self, side, arm_q, matrix=False):
        """Grasp-site pose [x, y, z, yaw, pitch, roll] for 7 arm joint angles; matrix=True returns (pose, 3x3 hand rotation)."""
        r = self._call({"op": "fk", "side": side, "arm_q": [float(x) for x in arm_q]})
        return (r["grasp_site"], np.asarray(r["hand_R"])) if matrix else r["grasp_site"]

    def tips_to_joints(self, side, tips):
        """22 finger joint angles whose fingertips best match `tips` (5 x 3, hand frame, m; thumb, index, middle, ring,
        pinky). Returns {'hand_q', 'fingertips_m' (achieved)}."""
        return self._call({"op": "tips_to_joints", "side": side, "tips": np.asarray(tips, dtype=float).reshape(5, 3).tolist()})

    def joints_to_tips(self, side, hand_q):
        """Fingertip positions (5 x 3, hand frame) for 22 finger joint angles."""
        return np.asarray(self._call({"op": "joints_to_tips", "side": side, "hand_q": [float(x) for x in hand_q]})["fingertips_m"])

    # ---- practice phase ----
    def reset(self, same=False):
        """Practice only: put the scene back (a new practice layout, or the same one with same=True) and the arms home.
        Returns the first observation of the new attempt; obs.feedback scores the attempt that just ended."""
        return Observation(self._call({"op": "reset", "same": bool(same)}))

    def score(self):
        """Practice only: how the task's scorer judges the scene right now (a dict; 'success' is the verdict)."""
        return self._call({"op": "score"})["feedback"]

    def start_test(self):
        """End the practice phase for good."""
        return Observation(self._call({"op": "start_test"}))

    # ---- episode end ----
    def done(self, summary="", hindsight=""):
        """Declare the attempt finished. The scorer judges the scene as it is; the claim itself counts for nothing."""
        return Observation(self._call({"op": "done", "summary": str(summary), "hindsight": str(hindsight)}))

    def give_up(self, reason="", hindsight=""):
        return Observation(self._call({"op": "give_up", "reason": str(reason), "hindsight": str(hindsight)}))

    def close(self):
        self.conn.close()


# ---- camera geometry (pure numpy; uses spec()['camera_intrinsics'][cam] and obs.state['camera_poses'][cam]) ----
def project(points, intr, pose):
    """Task-frame points (N,3) -> pixel coordinates (N,2) [u right, v down] and depth along the optical axis (N,)."""
    P = (np.atleast_2d(np.asarray(points, float)) - np.asarray(pose["pos"])) @ np.asarray(pose["R"])
    z = P[:, 2]
    return np.stack([intr["fx"] * P[:, 0] / z + intr["cx"], intr["fy"] * P[:, 1] / z + intr["cy"]], axis=1), z


def unproject(uv, depth, intr, pose):
    """Pixels (N,2) with their depth (N,) (metres along the optical axis, as in obs.depth) -> task-frame points (N,3)."""
    uv = np.atleast_2d(np.asarray(uv, float)); z = np.atleast_1d(np.asarray(depth, float))
    P = np.stack([(uv[:, 0] - intr["cx"]) / intr["fx"] * z, (uv[:, 1] - intr["cy"]) / intr["fy"] * z, z], axis=1)
    return P @ np.asarray(pose["R"]).T + np.asarray(pose["pos"])
