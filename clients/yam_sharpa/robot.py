"""Robot client: the only way to observe and command the robot from the workspace. See README.md next to this file.

    from robot import Robot, palm_down, fingers_down, project, unproject
    r = Robot()
    spec = r.spec()                   # instruction, joint names and limits, arm bases, camera intrinsics, time budget
    obs = r.observe()                 # free: obs.state, obs.images (numpy), obs.save("step1") writes PNGs
    r.command({"left_arm": q6, "left_hand": q22}, duration=1.0, note="...")         # joint targets over 1 s
    r.move_cartesian("left", pos=[0.35, 0.1, 0.9], rot=palm_down(), duration=2.0)    # straight line of the tool point
    r.ik("left", pos, rot); r.fk("left", q6)
    r.joints_to_tips("left", q22); r.tips_to_joints("left", tips)                    # finger kinematics
    r.done(summary, hindsight) / r.give_up(reason, hindsight)

Units: joint angles rad, positions m, simulated time s.
"""
import io, os
from multiprocessing.connection import Client

import numpy as np
from PIL import Image

_BUDGET_KEYS = ("phase", "episode", "ended", "sim_time_used", "sim_time_left", "sim_time_per_episode")


class Observation:
    def __init__(self, r):
        self.text = r.get("text", "")
        self.state = r.get("state", {})
        self.step = r.get("step")
        self.instruction = r.get("instruction")
        self.report = r.get("report", "")
        self.message = r.get("message", "")              # what the server said when the episode ended
        self.stopped = r.get("stopped")                  # why a Cartesian motion stopped early (None: it did not)
        self.completed = r.get("completed")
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
        """Current state and cameras. Free. depth=True adds obs.depth[camera] (metres along the camera's optical axis, 0
        where there is none) if spec()['depth'] is True."""
        return Observation(self._call({"op": "observe", "images": images, "depth": depth}))

    def _after(self, r, images):
        o = Observation(r) if r.get("episode_over") else Observation({**r, **self._call({"op": "observe", "images": images})})
        o.report = r.get("report", "") + ("\n" + r["message"] if r.get("message") else "")
        o.stopped, o.completed = r.get("stopped"), r.get("completed")
        o.budget.update({k: r[k] for k in _BUDGET_KEYS if k in r})
        return o

    def command(self, targets, duration=0.05, note="", images=False):
        """Joint position targets, ramped linearly over `duration` seconds (multiples of the 0.05 s control tick, at most
        spec()['max_command_s']). `targets`: any subset of {"left_arm": 6 angles, "right_arm": 6 angles,
        "left_hand": 22 angles, "right_hand": 22 angles} (absolute, in the order of spec()['hand_joint_names']); what
        is not listed holds its current target. Targets are clipped to the joint limits. Returns the observation after the motion; cameras only
        if images=True."""
        tg = {k: np.asarray(v, dtype=float).reshape(-1).tolist() for k, v in targets.items()}
        return self._after(self._call({"op": "command", "targets": tg, "duration": float(duration), "note": str(note)}), images)

    def move_cartesian(self, side, pos, rot=None, duration=1.0, hand=None, note="", images=False):
        """Move one arm's tool point along a straight line to world `pos` (m) in `duration` seconds, turning to the 3x3
        rotation `rot` on the way (None keeps the current orientation); `hand` (22 joint angles) is ramped along the
        way if given. The arm follows the inverse kinematics continuously from where it is; if a point of the line cannot be
        reached the motion stops there and obs.stopped says so."""
        req = {"op": "move_cartesian", "side": side, "pos": [float(x) for x in pos], "duration": float(duration), "note": str(note)}
        if rot is not None:
            req["rot"] = np.asarray(rot, dtype=float).reshape(3, 3).tolist()
        if hand is not None:
            req["hand"] = np.asarray(hand, dtype=float).reshape(-1).tolist()
        return self._after(self._call(req), images)

    def note(self, text):
        """Free: record a note for the human watching the replay."""
        return self._call({"op": "note", "text": str(text)})

    def ik(self, side, pos, rot=None, q0=None):
        """6 arm joint angles placing the tool point at world `pos` (m) with the 3x3 rotation `rot` (None: position
        only). Solved from the arm's current target (or `q0`), then from the ready pose. Returns {'arm_q',
        'position_error_m', 'orientation_error_rad', 'reachable', 'limit_margin_rad', 'joint_travel_rad'}."""
        req = {"op": "ik", "side": side, "pos": [float(x) for x in pos]}
        if rot is not None:
            req["rot"] = np.asarray(rot, dtype=float).reshape(3, 3).tolist()
        if q0 is not None:
            req["q0"] = [float(x) for x in q0]
        return self._call(req)

    def fk(self, side, arm_q):
        """Tool point for 6 arm joint angles: (position (3,), rotation (3, 3)) in the world frame."""
        r = self._call({"op": "fk", "side": side, "arm_q": [float(x) for x in arm_q]})
        return np.asarray(r["pos"]), np.asarray(r["R"])

    def joints_to_tips(self, side, hand_q):
        """Fingertip points (5 x 3: thumb, index, middle, ring, pinky; tool frame, m) for 22 hand joint angles."""
        return np.asarray(self._call({"op": "joints_to_tips", "side": side, "hand_q": [float(x) for x in hand_q]})["fingertips_m"])

    def tips_to_joints(self, side, tips, q0=None):
        """22 hand joint angles whose fingertips best match `tips` (5 points in the tool frame, m; None for a finger
        leaves it as it is), each finger solved on its own from the hand's current target (or `q0`) inside the joint
        limits. Returns {'hand_q', 'fingertips_m' (what those angles give), 'error_m' (per finger)}."""
        req = {"op": "tips_to_joints", "side": side, "tips": [None if t is None else [float(x) for x in t] for t in tips]}
        if q0 is not None:
            req["q0"] = [float(x) for x in q0]
        return self._call(req)

    # [force
    def set_fingertip_force(self, side, forces=None):
        """Fingertip force targets for one hand, in newtons: {finger: N} with fingers thumb, index, middle, ring, pinky
        (at most spec()['fingertip_force_max_N'] each). None or {} switches it off for that hand; a finger left out, or
        set to 0, goes back to its joint position targets. Free; it acts during the motions that follow. See README.md."""
        return self._call({"op": "set_fingertip_force", "side": side, "forces": forces})

    # force]
    def done(self, summary="", hindsight=""):
        """Declare the task finished. The current pose is held for spec()['done_hold_s'] seconds (less if less time is
        left) and the task is then scored; the claim itself counts for nothing."""
        return Observation(self._call({"op": "done", "summary": str(summary), "hindsight": str(hindsight)}))

    def give_up(self, reason="", hindsight=""):
        return Observation(self._call({"op": "give_up", "reason": str(reason), "hindsight": str(hindsight)}))

    def close(self):
        self.conn.close()


def palm_down(yaw=0.0):
    """Rotation (3x3) of the tool frame with the palm facing straight down (tool +y = world -z) and, at yaw 0, the
    fingers pointing along world +x (tool +z = world +x); yaw (rad) turns the hand about the vertical, counterclockwise
    seen from above."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def fingers_down(yaw=0.0):
    """Rotation (3x3) of the tool frame with the fingers pointing straight down (tool +z = world -z) and, at yaw 0, the
    palm facing world +x (tool +y = world +x); yaw (rad) turns the hand about the vertical, counterclockwise seen from
    above."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


# ---- camera geometry (pure numpy; uses spec()['camera_intrinsics'][cam] and obs.state['camera_poses'][cam]) ----
def project(points, intr, pose):
    """World points (N,3) -> pixel coordinates (N,2) [u right, v down] and depth along the optical axis (N,)."""
    P = (np.atleast_2d(np.asarray(points, float)) - np.asarray(pose["pos"])) @ np.asarray(pose["R"])
    z = P[:, 2]
    return np.stack([intr["fx"] * P[:, 0] / z + intr["cx"], intr["fy"] * P[:, 1] / z + intr["cy"]], axis=1), z


def unproject(uv, depth, intr, pose):
    """Pixels (N,2) with their depth (N,) (metres along the optical axis, as in obs.depth) -> world points (N,3)."""
    uv = np.atleast_2d(np.asarray(uv, float)); z = np.atleast_1d(np.asarray(depth, float))
    P = np.stack([(uv[:, 0] - intr["cx"]) / intr["fx"] * z, (uv[:, 1] - intr["cy"]) / intr["fy"] * z, z], axis=1)
    return P @ np.asarray(pose["R"]).T + np.asarray(pose["pos"])


def pixel_ray(uv, intr, pose):
    """Camera position (3,) and unit direction (3,) in the world of the viewing ray through pixel (u, v): intersect it
    with a known plane (a horizontal surface at height z, say) to place a point seen in one camera without depth."""
    d = np.array([(uv[0] - intr["cx"]) / intr["fx"], (uv[1] - intr["cy"]) / intr["fy"], 1.0]) @ np.asarray(pose["R"]).T
    return np.asarray(pose["pos"], float), d / np.linalg.norm(d)
