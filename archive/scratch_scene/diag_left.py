import numpy as np, mujoco, mink, sys
from dexicl.env import SharpaBimanualEnv, eef_to_pose
from dexicl.scripted import ScriptedExpert
from dexicl import actions as A
np.set_printoptions(precision=2, suppress=True)
env = SharpaBimanualEnv(render=False)
m = env.model
def limit_margin(side):
    q = env.ik.q[env.arm_qadr[side]]; lo = m.jnt_range[env.arm_jnt[side]][:,0]; hi = m.jnt_range[env.arm_jnt[side]][:,1]
    return np.minimum(q - lo, hi - q).round(2)
for seed in (2, 3):
    for iters in (3,):
        import dexicl.env as E
        obs = env.reset(seed=seed, side="left")
        print(f"seed {seed} iters={iters}: start q_left {env.ik.q[env.arm_qadr['left']].round(2)} margins {limit_margin('left')}")
        ex = ScriptedExpert(env, "left")
        orig = env._solve_ik
        env._solve_ik = lambda t, iters_=iters, **kw: orig(t, iters=iters_)
        for i, (vec, note) in enumerate(ex.plan()):
            rep = env.execute(vec)
            err = env.frame_tasks["left"].compute_error(env.ik)
            print(f"  step {i}: ik_resid pos {np.linalg.norm(err[:3])*100:.1f}cm rot {np.linalg.norm(err[3:]):.2f} | phys_err {np.linalg.norm(env.eef_state('left')[:3]-vec[:3])*100:.1f}cm | q {env.ik.q[env.arm_qadr['left']].round(2)} margins {limit_margin('left')} obj z={env.object_pos()[2]:.3f}")
        env._solve_ik = orig
