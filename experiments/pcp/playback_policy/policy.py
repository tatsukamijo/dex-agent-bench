"""Not a learned policy: plays back the recorded action rows of one demonstration (actions.npy), ignoring what it sees.
A check of the policy runner only: on the demonstration's own start layout it must reproduce the demonstration."""
from pathlib import Path
import numpy as np


class Policy:
    def __init__(self, d):
        self.a = np.load(Path(d) / "actions.npy").astype(np.float64)

    def reset(self):
        self.i = 0

    def predict(self, observation, horizon=16):
        idx = np.minimum(np.arange(self.i, self.i + horizon), len(self.a) - 1)
        return self.a[idx]

    def on_action_issued(self, action):
        self.i += 1

    def get_debug_state(self):
        return {"terminal": self.i >= len(self.a), "skill": "playback", "row": self.i}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
