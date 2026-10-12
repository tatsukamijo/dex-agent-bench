"""Positional tolerance of the scripted grasp: plan for the nominal can position, then shift the can by (dx, dy)."""
import numpy as np, mujoco
from dexicl.env import SharpaBimanualEnv
from dexicl.scripted import ScriptedExpert
from dexicl import actions as A
env = SharpaBimanualEnv(render=False)
offsets = [-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04]
print("rows: dx (approach axis, +x forward); cols: dy (lateral). cell = successes over 4 seeds")
for dx in offsets:
    row = []
    for dy in offsets:
        succ = 0
        for seed in (1, 2, 3, 4):
            side = "right" if seed % 2 else "left"
            env.reset(seed=seed, side=side)
            plan = ScriptedExpert(env, side).plan()          # planned for the nominal init
            x, y, yaw = env.object_init
            env.reset(seed=seed, side=side, object_pose=(x + dx, y + dy, yaw))
            for vec, _ in plan:
                env.execute(vec)
            env.settle(1.0)
            succ += env.success()
        row.append(f"{succ}/4")
    print(f"dx={dx:+.2f}: " + "  ".join(row))
