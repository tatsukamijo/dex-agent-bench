"""Checks on recorded demonstrations (pcp_record.npz, dex_agent_bench/yam_pcp.py) before they become a dataset.

    python experiments/pcp/check_records.py <task_config.json> <run folder> [...]

Per recording: replay success, rows, share of consecutive frames that are identical per camera (a camera that does not
refresh every control tick shows up here), how far the policy runner's conversion of each action row lands from the
joint target that was really commanded, inverse-kinematics failures, and whether every action is inside the bounds the
runtime enforces.
"""
import json, sys
from pathlib import Path
import numpy as np

cfg = json.loads(Path(sys.argv[1]).read_text())
lo, hi = np.array(cfg["action_low"]) - cfg["action_margin"], np.array(cfg["action_high"]) + cfg["action_margin"]
bad = 0
for r in map(Path, sys.argv[2:]):
    f = r / "pcp_record.npz"
    if not f.exists():
        print(f"{r.name}: NO RECORDING"); bad += 1; continue
    z = np.load(f); a, e = z["action"], z["roundtrip_err"]
    same = {c: float(np.mean([np.array_equal(x, y) for x, y in zip(z[f"{c}_camera"][:-1], z[f"{c}_camera"][1:])])) for c in cfg["cameras"]}
    moving = np.abs(np.diff(z["state"], axis=0)).max(1) > 1e-4                     # frames may repeat only while the robot is still
    stale = {c: float(np.mean([np.array_equal(x, y) for x, y, m in zip(z[f"{c}_camera"][:-1], z[f"{c}_camera"][1:], moving) if m] or [0])) for c in cfg["cameras"]}
    inb = bool(((a >= lo) & (a <= hi)).all())
    ok = inb and int(z["roundtrip_ik_unreachable"]) == 0 and e[:, [1, 3]].max() < 0.002 and max(stale.values()) < 0.05
    bad += not ok
    print(f"{r.name}: success {bool(z['success'])} rows {len(a)} | identical consecutive frames {({k: round(v, 3) for k, v in same.items()})} while moving {({k: round(v, 3) for k, v in stale.items()})}"
          f" | conversion: tool point off by up to {1000 * e[:, [1, 3]].max():.2f} mm, arm joints {e[:, [0, 2]].max():.4f} rad, IK failures {int(z['roundtrip_ik_unreachable'])} | in bounds {inb} | {'OK' if ok else 'CHECK'}")
print("ALL OK" if not bad else f"{bad} recordings need a look")
