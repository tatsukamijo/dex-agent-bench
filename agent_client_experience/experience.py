"""Experience client: the human hand-experience database (egocentric video clips with reconstructed 3D hand motion).

    from experience import Experience
    ex = Experience(r)                      # r = robot.Robot()
    hits = ex.search("Pick up the can from the table.", hand="right", k=5)   # list of clips with ids P1, P2, ...
    traj = ex.trajectory("P1")              # fingertip trajectory mapped to this robot hand, and the matching finger joints
    path = ex.frames("P1")                  # six frames of the clip's video saved to an image file (open it to look)
    more = ex.neighbors("P1")               # clips recorded just before / after P1 in the same video (new ids)

Fingertip positions are in the robot hand's wrist frame, metres, the same frame as obs.state['<side>_fingertips_m'] and
Robot.tips_to_joints(). Each call here uses one of the episode's experience queries (see spec()['queries_per_episode']).
"""
import numpy as np

from robot import Robot


class Experience:
    def __init__(self, robot=None):
        self.r = robot or Robot()

    def search(self, instruction, hand="", k=5):
        """Closest human clips to the instruction. Each: id, text, hand, duration_s, n_frames, tip_aperture_cm (thumb-index
        gap at start/middle/end), tips_keyframes (3 x 5 x 3 fingertips at start / middle / end, mapped to this robot hand)."""
        r = self.r._call({"op": "search", "instruction": str(instruction), "hand": hand, "k": int(k)})
        return [self._hit(h) for h in r["hits"]]

    def trajectory(self, prior_id):
        """{'dt': s per row, 'tips': (T,5,3) fingertips, 'gap_cm': (T,), 'hand_q': (T,22) finger joint angles that realise it,
        'wrist_dR': (T,3,3), 'wrist_dt': (T,3): the human wrist's rotation / translation (m) relative to the clip's first frame,
        in the robot hand's frame (+x out of the palm, +y thumb side, +z along the fingers): a hand pose T0 follows the human
        with T(t) = T0 @ [wrist_dR[t] | wrist_dt[t]]}."""
        r = self.r._call({"op": "trajectory", "prior_id": prior_id})
        return {"dt": r["dt"], "tips": np.asarray(r["tips"]), "gap_cm": np.asarray(r["gap_cm"]), "hand_q": np.asarray(r["hand_q"]),
                "wrist_dR": np.asarray(r["wrist_dR"]), "wrist_dt": np.asarray(r["wrist_dt"])}

    def frames(self, prior_id, path=None, n=6):
        """Save `n` frames of the clip's egocentric video (start to end) as one image; returns the file path."""
        r = self.r._call({"op": "frames", "prior_id": prior_id, "n": int(n)})
        path = path or f"clip_{prior_id}.jpg"
        with open(path, "wb") as f:
            f.write(r["jpeg"])
        return path

    def neighbors(self, prior_id):
        """Clips just before and after `prior_id` in the same source video; same fields as search plus 'offset' (-2..2)."""
        r = self.r._call({"op": "neighbors", "prior_id": prior_id})
        return [self._hit(h) for h in r["hits"]]

    @staticmethod
    def _hit(h):
        h = dict(h)
        if h.get("tips_keyframes") is not None:
            h["tips_keyframes"] = np.asarray(h["tips_keyframes"])
        return h
