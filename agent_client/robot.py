"""Robot client: the only way to observe and command the robot from the agent workspace. Low level, like a real
position-controlled robot: raw joint state and sensors, cameras, joint position targets over a duration you choose.

    from robot import Robot
    r = Robot()
    spec = r.spec()                   # task, instruction, joint names and limits, control tick, cameras, budgets
    obs = r.observe()                 # free: state dict + text, images as numpy arrays; obs.save("step1") writes PNGs
    r.command({"right_arm": q7, "right_hand": q22}, duration=0.5, note="...")   # joint targets, any subset, ramped over 0.5 s
    r.ik("right", pos=[0.7, 0.0, 0.15], rpy=[0, 0, 0])    # optional helper: arm joints for a grasp-site pose
    r.fk("right", q7); r.tips_to_joints("right", tips5x3); r.joints_to_tips("right", q22)   # optional helpers
    r.note("what I see / plan")       # free: a note for the human watching the replay
    r.done(summary, hindsight) / r.give_up(reason, hindsight)   # ends the episode; the next one starts automatically

Units: joint angles rad, positions m, sim time s. Each episode has a simulated-time budget (see spec()['sim_time_per_episode']).
"""
import io, os
from multiprocessing.connection import Client

import numpy as np
from PIL import Image


class Observation:
    def __init__(self, r):
        self.text = r.get("text", "")
        self.state = r.get("state", {})
        self.step = r.get("step")
        self.instruction = r.get("instruction")
        self.report = r.get("report", "")
        self.images = {c: np.array(Image.open(io.BytesIO(b)).convert("RGB")) for c, b in (r.get("images") or {}).items()}
        self.composite = np.array(Image.open(io.BytesIO(r["composite"])).convert("RGB")) if r.get("composite") else None
        self.budget = {k: r[k] for k in ("episode", "n_episodes", "sim_time_used", "sim_time_per_episode", "queries_used", "queries_per_episode", "ended") if k in r}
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

    def observe(self, images=True):
        """Current state and cameras. Free: does not use any budget."""
        return Observation(self._call({"op": "observe", "images": images}))

    def command(self, targets, duration=0.05, note="", images=False):
        """Joint position targets, ramped linearly over `duration` seconds (multiples of the 0.05 s control tick).
        `targets`: any subset of {"left_arm": 7 values, "right_arm": 7, "left_hand": 22, "right_hand": 22} (rad, absolute);
        joints not listed hold their current target. Joint limits and a velocity clamp apply (see spec()).
        Returns the observation after the motion (images only if images=True; call observe() for cameras)."""
        tg = {k: np.asarray(v, dtype=float).reshape(-1).tolist() for k, v in targets.items()}
        r = self._call({"op": "command", "targets": tg, "duration": float(duration), "note": str(note)})
        if images or "text" in r:          # an episode boundary returns the next episode's first observation
            o = Observation(self._call({"op": "observe", "images": images})) if "text" not in r else Observation(r)
        else:
            o = Observation({**r, **self._call({"op": "observe", "images": False})})
        o.report = r.get("report", r.get("text", "")); o.budget.update({k: r[k] for k in o.budget if k in r})
        return o

    def note(self, text):
        """Free: record a note for the human watching the replay."""
        return self._call({"op": "note", "text": str(text)})

    def ik(self, side, pos, rpy=(0.0, 0.0, 0.0), q0=None):
        """Helper: 7 arm joint angles placing the grasp site at task-frame `pos` (m) with yaw/pitch/roll `rpy` (rad, relative
        to the start orientation), damped least squares from the current configuration (or `q0`). Always returns; check
        'position_error_m' and 'orientation_error_rad' (unreachable poses give the nearest reachable solution)."""
        req = {"op": "ik", "side": side, "pos": [float(x) for x in pos], "rpy": [float(x) for x in rpy]}
        if q0 is not None:
            req["q0"] = [float(x) for x in q0]
        return self._call(req)

    def fk(self, side, arm_q):
        """Helper: grasp-site pose [x, y, z, yaw, pitch, roll] for 7 arm joint angles."""
        return self._call({"op": "fk", "side": side, "arm_q": [float(x) for x in arm_q]})["grasp_site"]

    def tips_to_joints(self, side, tips):
        """Helper: 22 finger joint angles whose fingertips best match `tips` (5 x 3, wrist frame, m; thumb, index, middle,
        ring, pinky). Returns {'hand_q', 'fingertips_m' (achieved)}."""
        return self._call({"op": "tips_to_joints", "side": side, "tips": np.asarray(tips, dtype=float).reshape(5, 3).tolist()})

    def joints_to_tips(self, side, hand_q):
        """Helper: fingertip positions (5 x 3) for 22 finger joint angles."""
        return np.asarray(self._call({"op": "joints_to_tips", "side": side, "hand_q": [float(x) for x in hand_q]})["fingertips_m"])

    def done(self, summary, hindsight):
        """Declare the episode finished: it is scored, and the next episode's first observation is returned."""
        return Observation(self._call({"op": "done", "summary": str(summary), "hindsight": str(hindsight)}))

    def give_up(self, reason, hindsight):
        return Observation(self._call({"op": "give_up", "reason": str(reason), "hindsight": str(hindsight)}))

    def close(self):
        self.conn.close()
