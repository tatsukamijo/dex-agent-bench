import numpy as np, itertools
import dexicl.scripted as SP, dexicl.env as E
from dexicl.env import SharpaBimanualEnv
from dexicl.scripted import ScriptedExpert
from dexicl.scene import OBJECT_HALF_H
env = SharpaBimanualEnv(render=False)
P1 = dict(thumb=(1.3, 0.0, 0.9, 0.0, 0.7), fingers=(1.0, 1.4, 0.8), pinky_cmc=0.1)
variants = {"gz065": (0.065, 0.04), "gz075": (0.075, 0.04), "gz065_slow": (0.065, 0.03), "gz070": (0.070, 0.04)}
for name, (gz, pps) in variants.items():
    SP.GRASP_Z = gz; SP.PLACE_Z = OBJECT_HALF_H + 0.02; SP.CLOSED = P1; E.POS_PER_STEP = pps
    res = []; tilts = []
    for seed in range(1, 11):
        for side in ("right", "left"):
            env.reset(seed=seed, side=side)
            for i, (vec, _) in enumerate(ScriptedExpert(env, side).plan()):
                env.execute(vec)
                if i == 5: tilts.append(env.data.xmat[env.obj_body].reshape(3,3)[2,2])
            env.settle(1.0); res.append(env.success())
    # offsets +-1cm on 4 seeds
    off = []
    for seed in (1, 2, 3, 4):
        side = "right" if seed % 2 else "left"
        for dx, dy in [(0.01, 0.01), (-0.01, -0.01), (0.01, -0.01), (-0.01, 0.01)]:
            env.reset(seed=seed, side=side); plan = ScriptedExpert(env, side).plan(); x, y, yaw = env.object_init
            env.reset(seed=seed, side=side, object_pose=(x + dx, y + dy, yaw))
            for vec, _ in plan: env.execute(vec)
            env.settle(1.0); off.append(env.success())
    print(f"{name}: nominal {sum(res)}/20 (fails: {[i for i, r in enumerate(res) if not r]}), +-1cm offsets {sum(off)}/16, up-cos after carry mean {np.mean(tilts):.3f} min {np.min(tilts):.2f}", flush=True)
