"""Pixel Code Policy demonstrations (one Zarr directory, the authors' generic format) from recorded replays.

    python experiments/pcp/build_dataset.py <out.zarr> <run folder> [<run folder> ...]

Each run folder holds pcp_record.npz (dex_agent_bench/yam_pcp.py) and result.json. Only runs whose replay succeeded are written;
the rest are listed and left out. Arrays: data/{head,wrist_1,wrist_2}_camera uint8 [T,180,320,3], data/state and
data/action float32 [T,58] (layout YAM58), meta/episode_ends; root attributes cameras, state_dim, action_dim, episodes,
rate_hz. Needs zarr<3 (run with the container Python and its package folder).
"""
import json, sys
from pathlib import Path
import numpy as np
import zarr

out, runs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
keep, skipped = [], []
for r in runs:
    f = r / "pcp_record.npz"
    res = json.loads((r / "result.json").read_text()) if (r / "result.json").exists() else {}
    (keep if f.exists() and res.get("success") else skipped).append(r)
assert keep, "no successful recording"
cams = ["head", "wrist_1", "wrist_2"]
Z = [np.load(r / "pcp_record.npz") for r in keep]
root = zarr.open_group(str(out), mode="w")
data, meta = root.require_group("data"), root.require_group("meta")
for c in cams:
    a = np.concatenate([z[f"{c}_camera"] for z in Z]); data.create_dataset(f"{c}_camera", data=a, chunks=(64,) + a.shape[1:], dtype="uint8")
data.create_dataset("state", data=np.concatenate([z["state"] for z in Z]).astype(np.float32))
data.create_dataset("action", data=np.concatenate([z["action"] for z in Z]).astype(np.float32))
meta.create_dataset("episode_ends", data=np.cumsum([len(z["action"]) for z in Z]).astype(np.int64))
root.attrs.update({"cameras": cams, "state_dim": 58, "action_dim": 58, "rate_hz": 20.0, "layout": "YAM58", "episodes": [r.name for r in keep]})
print(json.dumps({"episodes": [r.name for r in keep], "lengths": [len(z["action"]) for z in Z], "left_out": [r.name for r in skipped], "out": str(out)}))
