"""Action-space definitions shared by env, scripted expert, MCP server and prompts."""
import math, os
import numpy as np

SIDES = ("left", "right")
EEF_DIMS = ("x", "y", "z", "yaw", "pitch", "roll")
# Sharpa Wave joint order (menagerie actuator order), without the side prefix.
HAND_JOINTS = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)
HAND_JOINT_RANGE = {  # radians, from the menagerie model
    "thumb_CMC_FE": (-0.1745, 1.9199), "thumb_CMC_AA": (-0.3491, 0.3491), "thumb_MCP_FE": (-0.5236, 1.3963),
    "thumb_MCP_AA": (-0.3491, 0.3491), "thumb_IP": (0.0, 1.7453),
    "index_MCP_FE": (-0.1745, 1.5708), "index_MCP_AA": (-0.3491, 0.3491), "index_PIP": (0.0, 1.7453), "index_DIP": (0.0, 1.3963),
    "middle_MCP_FE": (-0.1745, 1.5708), "middle_MCP_AA": (-0.3491, 0.3491), "middle_PIP": (0.0, 1.7453), "middle_DIP": (0.0, 1.3963),
    "ring_MCP_FE": (-0.1745, 1.5708), "ring_MCP_AA": (-0.3491, 0.3491), "ring_PIP": (0.0, 1.7453), "ring_DIP": (0.0, 1.3963),
    "pinky_CMC": (0.0, 0.2618), "pinky_MCP_FE": (-0.1745, 1.5708), "pinky_MCP_AA": (-0.3491, 0.3491), "pinky_PIP": (0.0, 1.7453), "pinky_DIP": (0.0, 1.3963),
}
TASK = os.environ.get("DEXICL_TASK", "can")   # "can" (xArm7 rig, dexicl.env), "microwave" / "pick" / "ipad" / "assembly" / "bottle" (DexJoCo scene, dexicl.mw_env / pick_env / ipad_env / assembly_env / bottle_env)
EEF_BOUNDS_BY_TASK = {
    "can": {  # per arm, in that arm's base frame
        "x": (0.15, 0.75), "y": (-0.35, 0.35), "z": (0.0, 0.5),
        "yaw": (-math.pi, math.pi), "pitch": (-0.6, 0.6), "roll": (-1.5708, 1.5708),
    },
    "microwave": {  # shared task frame (x forward from the arm rail, z = 0 at arm-base height); reach-limited, no tilt clamp
        "x": (0.10, 1.00), "y": (-0.75, 0.75), "z": (-0.05, 0.80),
        "yaw": (-math.pi, math.pi), "pitch": (-1.6, 1.6), "roll": (-math.pi, math.pi),
    },
}
EEF_BOUNDS_BY_TASK["pick"] = EEF_BOUNDS_BY_TASK["microwave"]   # same scene and task frame
EEF_BOUNDS_BY_TASK["ipad"] = EEF_BOUNDS_BY_TASK["microwave"]   # same scene and task frame (dexicl.ipad_env)
EEF_BOUNDS_BY_TASK["assembly"] = EEF_BOUNDS_BY_TASK["microwave"]   # same scene and task frame (dexicl.assembly_env)
EEF_BOUNDS_BY_TASK["bottle"] = EEF_BOUNDS_BY_TASK["microwave"]   # same scene and task frame (dexicl.bottle_env)
EEF_BOUNDS_BY_TASK["door"] = EEF_BOUNDS_BY_TASK["cabinet"] = EEF_BOUNDS_BY_TASK["microwave"]   # dexicl.door_env
# DexSuite tasks (dexicl.dexsuite_env, DEXICL_TASK=ds_<task>): one floating right Sharpa hand in DexSuite's world frame.
EEF_BOUNDS_BY_TASK.update({t: {"x": (-0.20, 1.10), "y": (-0.80, 0.90), "z": (-0.05, 0.90),
                               "yaw": (-math.pi, math.pi), "pitch": (-1.6, 1.6), "roll": (-math.pi, math.pi)}
                           for t in ("ds_open_safe", "ds_make_coffee")})
if TASK.startswith("ds_"):
    SIDES = ("right",)
EEF_BOUNDS = EEF_BOUNDS_BY_TASK[TASK]
# Finger action space seen by the agent: "joints" (22 joint angles per hand, the controller space) or "tips" (5 fingertip
# positions per hand in the hand's wrist frame, metres; converted to joint targets by DexPilot in the MCP server).
FINGER_SPACE = os.environ.get("DEXICL_FINGER_SPACE", "joints")
assert FINGER_SPACE in ("joints", "tips"), FINGER_SPACE
# DexJoCo rig tasks: describe roll by where the palm turns, and add a state[hand_pose] line saying in words where each palm,
# the fingers and the thumb point and how far each hand is from its commanded pose ("0" = the older angle-only wording).
POSE_WORDS = os.environ.get("DEXICL_POSE_WORDS", "1") == "1"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIP_DIMS = tuple(f"{f}_tip_{ax}" for f in FINGERS for ax in ("x", "y", "z"))
TIP_BOUND = (-0.25, 0.25)

def eef_dim_names(side):
    return [f"{side}_{d}" for d in EEF_DIMS]

def hand_dim_names(side):
    return [f"{side}_{j}" for j in HAND_JOINTS]

# Canonical order per side in SIDES: eef(6), hand(22). Two hands: 56 dims (left first); DexSuite tasks: right only, 28.
DIM_NAMES = tuple(n for s in SIDES for n in eef_dim_names(s) + hand_dim_names(s))
DIM_INDEX = {n: i for i, n in enumerate(DIM_NAMES)}
N_DIMS = len(DIM_NAMES)
assert N_DIMS == 28 * len(SIDES)

def dim_bounds(name):
    side, rest = name.split("_", 1)
    if rest in EEF_BOUNDS:
        return EEF_BOUNDS[rest]
    return HAND_JOINT_RANGE[rest]

BOUNDS_LO = np.array([dim_bounds(n)[0] for n in DIM_NAMES])
BOUNDS_HI = np.array([dim_bounds(n)[1] for n in DIM_NAMES])

# What the agent writes in move_to: 56 joint-space dims, or 42 dims = per side 6 eef + 15 fingertip coordinates.
def tip_dim_names(side):
    return [f"{side}_{d}" for d in TIP_DIMS]

# DEXICL_GRASP_TOOL=1: move_to commands only the hand poses (6 per arm); fingers are set with the grasp tool (dexicl.grasps).
GRASP_TOOL = os.environ.get("DEXICL_GRASP_TOOL", "0") == "1"
assert not (GRASP_TOOL and FINGER_SPACE != "joints"), "DEXICL_GRASP_TOOL=1 requires DEXICL_FINGER_SPACE=joints"
ACTION_DIM_NAMES = tuple(n for s in SIDES for n in eef_dim_names(s)) if GRASP_TOOL else DIM_NAMES if FINGER_SPACE == "joints" else tuple(eef_dim_names("left") + tip_dim_names("left") + eef_dim_names("right") + tip_dim_names("right"))
ACTION_DIM_INDEX = {n: i for i, n in enumerate(ACTION_DIM_NAMES)}

def action_dim_bounds(name):
    return TIP_BOUND if name.split("_", 1)[1] in TIP_DIMS else dim_bounds(name)

def split_action(d):
    """tips-mode action dict -> {side: (eef[6], tips[5,3])}; missing entries are None."""
    out = {}
    for s in SIDES:
        eef = np.array([float(d[f"{s}_{k}"]) for k in EEF_DIMS])
        tips = np.array([float(d[f"{s}_{k}"]) for k in TIP_DIMS]).reshape(5, 3)
        out[s] = (eef, tips)
    return out

def vec_to_dict(vec, ndigits=4):
    return {n: round(float(v), ndigits) for n, v in zip(DIM_NAMES, vec)}

def dict_to_vec(d, default=None):
    """Full 56-vector from a dict; missing entries come from `default` (vector) if given."""
    out = np.array(default, dtype=float).copy() if default is not None else np.full(N_DIMS, np.nan)
    for k, v in d.items():
        out[DIM_INDEX[k]] = float(v)
    return out

def split_vec(vec):
    """-> {side: (eef[6], hand[22])}"""
    return {s: (vec[28 * i:28 * i + 6], vec[28 * i + 6:28 * i + 28]) for i, s in enumerate(SIDES)}

# Named finger postures (22 values in HAND_JOINTS order) used by the scripted expert.
HAND_OPEN = np.zeros(22)
