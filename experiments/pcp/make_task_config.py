"""task_config.json for the Pixel Code Policy runtime (the authors' generic one, claude_exploration_setup/common) on the
YAM + Sharpa robot: layout YAM58 (dex_agent_bench/yam_pcp.py), 20 Hz, 16-step chunks of which 4 are issued, the task's step limit.

    python experiments/pcp/make_task_config.py <task folder in tasks_dexverse> <out json>
"""
import json, re, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, "/projects/work/yang-lab/users/tk3817/robocurve/yam-isaac-lab-arena")
from dex_agent_bench import yam_sharpa as H

task = Path(sys.argv[1])
steps = int(re.match(r"\s*(\d[\d,]*)", json.loads((task / "task.json").read_text())["run_limit"]).group(1).replace(",", ""))
low, high = [], []
for side in ("left", "right"):
    lo, hi = H.limits(side)
    lo, hi = np.asarray(lo, float)[-22:], np.asarray(hi, float)[-22:]
    low += [-1.0, -1.0, 0.5] + [-1.0] * 4 + lo.round(4).tolist()        # tool point inside the station; quaternion parts; hand joint limits
    high += [1.2, 1.0, 1.6] + [1.0] * 4 + hi.round(4).tolist()
cfg = {"task": task.name, "layout": "YAM58", "state_dim": 58, "action_dim": 58, "rate_hz": 20, "horizon": 16, "execute": 4,
       "cameras": ["head", "wrist_1", "wrist_2"], "image_size": {c: [320, 180] for c in ("head", "wrist_1", "wrist_2")},
       "action_low": low, "action_high": high, "action_margin": 0.05, "budget": steps}
Path(sys.argv[2]).write_text(json.dumps(cfg, indent=1))
print(json.dumps({k: v for k, v in cfg.items() if not k.startswith("action_l") and not k.startswith("action_h")}))
