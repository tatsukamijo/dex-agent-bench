"""Task switch: DEXICL_TASK selects the rig (env class, cameras, demo directory). Read once at import by every module."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("DEXICL_TASK", "can")
assert TASK in ("can", "microwave", "pick", "ipad", "assembly", "bottle", "door", "cabinet", "ds_open_safe", "ds_make_coffee"), TASK

if TASK == "microwave":
    from .mw_env import MicrowaveEnv as Env, CAMERAS
    DEMO_DIR = ROOT / "data" / "demos_microwave"
    MAX_LLM_CALLS = 50      # a faithful demo copy needs 22-23 calls; the k=3 pilot gave up at 28/40 for lack of retry budget
    MAX_DEMO_IMAGES = 48      # keep every request under the API's 100-image cap: 48 demo + 1 initial + up to 50 rollout
elif TASK == "ipad":
    from .ipad_env import IpadEnv as Env
    from .mw_env import CAMERAS
    DEMO_DIR = ROOT / "data" / "demos_ipad"
    MAX_LLM_CALLS = 50
    MAX_DEMO_IMAGES = 48
elif TASK == "assembly":
    from .assembly_env import AssemblyEnv as Env
    from .mw_env import CAMERAS
    DEMO_DIR = ROOT / "data" / "demos_assembly"
    MAX_LLM_CALLS = 50
    MAX_DEMO_IMAGES = 48
elif TASK == "bottle":
    from .bottle_env import BottleEnv as Env
    from .mw_env import CAMERAS
    DEMO_DIR = ROOT / "data" / "demos_bottle"
    MAX_LLM_CALLS = 50
    MAX_DEMO_IMAGES = 48
elif TASK in ("door", "cabinet"):
    from .door_env import DoorEnv, CabinetEnv
    from .mw_env import CAMERAS
    Env = DoorEnv if TASK == "door" else CabinetEnv
    DEMO_DIR = ROOT / "data" / f"demos_{TASK}"
    MAX_LLM_CALLS = 50
    MAX_DEMO_IMAGES = 48
elif TASK.startswith("ds_"):     # DexSuite (Genesis) task, one floating right Sharpa hand: dexicl.dexsuite_env
    from .dexsuite_env import DexSuiteEnv as Env, CAMERAS
    DEMO_DIR = ROOT / "data" / f"demos_{TASK}"
    MAX_LLM_CALLS = 50
    MAX_DEMO_IMAGES = 48
elif TASK == "pick":
    from .pick_env import PickEnv as Env
    from .mw_env import CAMERAS
    DEMO_DIR = ROOT / "data" / "demos_pick"
    MAX_LLM_CALLS = 35
    MAX_DEMO_IMAGES = 48
else:
    from .env import SharpaBimanualEnv as Env, CAMERAS
    DEMO_DIR = ROOT / "data" / "demos"
    MAX_LLM_CALLS = 35
    MAX_DEMO_IMAGES = 60

CAMERA_LABEL = " | ".join(CAMERAS)


def make_env(**kw):
    return Env(**kw)
