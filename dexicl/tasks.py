"""Task switch: DEXICL_TASK selects the rig (env class, cameras, demo directory). Read once at import by every module."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("DEXICL_TASK", "can")
assert TASK in ("can", "microwave"), TASK

if TASK == "microwave":
    from .mw_env import MicrowaveEnv as Env, CAMERAS
    DEMO_DIR = ROOT / "data" / "demos_microwave"
    MAX_LLM_CALLS = 40
    MAX_DEMO_IMAGES = 56      # keep every request under the API's 100-image cap: 56 demo + 1 initial + up to 40 rollout
else:
    from .env import SharpaBimanualEnv as Env, CAMERAS
    DEMO_DIR = ROOT / "data" / "demos"
    MAX_LLM_CALLS = 35
    MAX_DEMO_IMAGES = 60

CAMERA_LABEL = " | ".join(CAMERAS)


def make_env(**kw):
    return Env(**kw)
