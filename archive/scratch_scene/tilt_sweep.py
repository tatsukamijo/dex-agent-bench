import numpy as np, mujoco, itertools, sys
import dexicl.scripted as SP
from dexicl.env import SharpaBimanualEnv
from dexicl.scripted import ScriptedExpert, posture
from dexicl.scene import OBJECT_HALF_H
env = SharpaBimanualEnv(render=False)
P1 = dict(thumb=(1.3, 0.0, 0.9, 0.0, 0.7), fingers=(1.0, 1.4, 0.8), pinky_cmc=0.1)
P2 = dict(thumb=(1.5, 0.0, 1.2, 0.0, 1.0), fingers=(1.2, 1.5, 1.0), pinky_cmc=0.2)
P4 = dict(thumb=(0.9, 0.0, 0.5, 0.0, 0.4), fingers=(1.1, 1.5, 0.9), pinky_cmc=0.15)   # lighter thumb
configs = list(itertools.product([0.045, 0.055, 0.065], [0.0, 0.006, 0.02], [("p1", P1), ("p2", P2), ("p4", P4)]))
offsets = [(0, 0), (0.01, 0.01), (-0.01, -0.01), (0.02, -0.01), (-0.02, 0.01)]
for gz, pz, (pn, post) in configs:
    SP.GRASP_Z = gz; SP.PLACE_Z = OBJECT_HALF_H + pz; SP.CLOSED = post
    succ = 0; tilts = []
    for seed in (1, 2, 3, 4):
        side = "right" if seed % 2 else "left"
        for dx, dy in offsets:
            env.reset(seed=seed, side=side); plan = ScriptedExpert(env, side).plan(); x, y, yaw = env.object_init
            env.reset(seed=seed, side=side, object_pose=(x + dx, y + dy, yaw))
            for i, (vec, _) in enumerate(plan):
                env.execute(vec)
                if i == 4: tilts.append(env.data.xmat[env.obj_body].reshape(3,3)[2,2])
            env.settle(1.0); succ += env.success()
    print(f"gz={gz:.3f} place=+{pz:.3f} {pn}: {succ}/{4*len(offsets)}  mean up-cos after lift {np.mean(tilts):.3f} min {np.min(tilts):.2f}", flush=True)
