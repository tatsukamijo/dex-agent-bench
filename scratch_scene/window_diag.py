import numpy as np, mujoco
from dexicl.env import SharpaBimanualEnv
from dexicl.scripted import ScriptedExpert
np.set_printoptions(precision=3, suppress=True)
env = SharpaBimanualEnv(render=False)
names = ["hover", "descend", "advance", "close", "lift", "carry", "lower", "open", "retreat"]
for seed in (1, 2):
    side = "right" if seed % 2 else "left"
    for (dx, dy) in [(0, 0), (0, 0.01), (0, -0.01), (0, 0.02), (0, -0.02), (0.02, 0), (-0.02, 0)]:
        env.reset(seed=seed, side=side); plan = ScriptedExpert(env, side).plan(); x, y, yaw = env.object_init
        env.reset(seed=seed, side=side, object_pose=(x + dx, y + dy, yaw))
        o0 = env.object_pos().copy(); log = []
        for (vec, _), nm in zip(plan, names):
            env.execute(vec)
            o = env.object_pos(); st = env.state_dict(); tips = st[f"{side}_fingertip_force"]
            log.append(f"{nm}:d=({(o[0]-o0[0])*100:+.1f},{(o[1]-o0[1])*100:+.1f},{o[2]*100:.1f}cm) F={sum(tips.values()):.0f}N")
        env.settle(1.0)
        print(f"seed {seed} {side} dx={dx:+.2f} dy={dy:+.2f} success={env.success()} | " + " ".join(log[:6]))
