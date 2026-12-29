import numpy as np, mujoco, sys
from dexicl.env import SharpaBimanualEnv
from dexicl.scripted import ScriptedExpert
np.set_printoptions(precision=3, suppress=True)
env = SharpaBimanualEnv(render=False)
names = ["hover", "descend", "advance", "close", "lift", "carry", "lower", "open", "retreat"]
cases = [(1, 0, 0), (1, 0, 0.01), (1, -0.03, -0.01), (1, 0.02, -0.02), (2, 0, -0.01), (2, -0.01, 0.04), (3, 0.0, 0.0), (3, 0.01, -0.02), (4, 0.0, 0.0), (4, -0.02, 0.0)]
for seed, dx, dy in cases:
    side = "right" if seed % 2 else "left"
    env.reset(seed=seed, side=side); plan = ScriptedExpert(env, side).plan(); x, y, yaw = env.object_init
    env.reset(seed=seed, side=side, object_pose=(x + dx, y + dy, yaw))
    o0 = env.object_pos().copy(); log = []
    for (vec, _), nm in zip(plan, names):
        env.execute(vec)
        o = env.object_pos(); st = env.state_dict(); tips = st[f"{side}_fingertip_force"]
        up = env.data.xmat[env.obj_body].reshape(3,3)[2,2]
        log.append(f"{nm}:({(o[0]-o0[0])*100:+.1f},{(o[1]-o0[1])*100:+.1f},{o[2]*100:.1f})F={sum(tips.values()):.0f}u={up:.2f}")
    env.settle(1.0); m = env.metrics()
    print(f"seed {seed} {side} dx={dx:+.2f} dy={dy:+.2f} ok={m['success']} dist={m['dist_to_target']:.3f} rel={m['released']} up={m['upright']} | " + " ".join(log))
