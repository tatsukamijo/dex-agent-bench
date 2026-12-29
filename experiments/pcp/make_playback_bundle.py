"""python experiments/pcp/make_playback_bundle.py <run folder with pcp_record.npz> <out folder>: the playback check bundle (experiments/pcp/playback_policy)."""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shutil.copy(Path(__file__).parent / "playback_policy" / "policy.py", out / "policy.py")
np.save(out / "actions.npy", np.load(src / "pcp_record.npz")["action"])
(out / "manifest.json").write_text(json.dumps({"entrypoint": "policy.py:load_policy", "observation_cameras": ["head"],
                                               "artifacts": {"actions.npy": hashlib.sha256((out / "actions.npy").read_bytes()).hexdigest()}}, indent=1))
print(out, len(np.load(out / "actions.npy")))
