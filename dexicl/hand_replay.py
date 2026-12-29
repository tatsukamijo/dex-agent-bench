"""Plays a finger (and wrist) sequence recorded in a trial log, one control step per frame."""
import math
import sys

import mujoco
import numpy as np

from . import actions as A


def step_once(env, vec):
    """One control step (CONTROL_DT) to the full 56-vector `vec`, no interpolation, no settling."""
    if hasattr(env, "_step"):              # MicrowaveEnv: IK sub-frames inside
        env._step(env.cmd, vec, 1, 1)
    else:                                   # SharpaBimanualEnv
        mod = sys.modules[type(env).__module__]
        env._apply(vec)
        for _ in range(mod.SUBSTEPS):
            mujoco.mj_step(env.model, env.data)
        env.step_count += 1
    env.cmd = np.asarray(vec, dtype=float).copy()


def replay_dense(env, side, q, frame_cb=None, eef=None):
    """Play a (T,22) finger sequence on hand `side` (and, with `eef` (T,6), the wrist pose too), one control step per
    frame; the other hand keeps its command. Frames that exceed the per-step finger / position / rotation speed limits of
    move_to are subdivided. Returns the number of control steps run."""
    mod = sys.modules[type(env).__module__]
    per_step = float(getattr(mod, "FINGER_PER_STEP", 0.5))
    pos_step = float(getattr(mod, "POS_PER_STEP", 0.02)); rot_step = float(getattr(mod, "ROT_PER_STEP", 0.15))
    i0 = A.DIM_INDEX[f"{side}_thumb_CMC_FE"]; e0 = A.DIM_INDEX[f"{side}_x"]
    lo, hi = A.BOUNDS_LO[i0:i0 + 22], A.BOUNDS_HI[i0:i0 + 22]
    q = np.asarray(q, dtype=float); eef = None if eef is None else np.asarray(eef, dtype=float)
    n_total = 0
    for i, qt in enumerate(q):
        target = env.cmd.copy()
        target[i0:i0 + 22] = np.clip(qt, lo, hi)
        n = int(math.ceil(np.abs(target[i0:i0 + 22] - env.cmd[i0:i0 + 22]).max() / per_step))
        if eef is not None:
            target[e0:e0 + 6] = np.clip(eef[i], A.BOUNDS_LO[e0:e0 + 6], A.BOUNDS_HI[e0:e0 + 6])
            n = max(n, int(math.ceil(np.linalg.norm(target[e0:e0 + 3] - env.cmd[e0:e0 + 3]) / pos_step)),
                    int(math.ceil(np.abs(target[e0 + 3:e0 + 6] - env.cmd[e0 + 3:e0 + 6]).max() / rot_step)))
        n = max(1, n)
        start = env.cmd.copy()
        for k in range(1, n + 1):
            step_once(env, start + (target - start) * (k / n))
            n_total += 1
            if frame_cb:
                frame_cb(env)
    return n_total
