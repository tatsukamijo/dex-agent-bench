import numpy as np, mujoco, time
from dexicl.env import SharpaBimanualEnv, SUBSTEPS
from dexicl import actions as A
from dexicl.scene import ARM_BASE
np.set_printoptions(precision=3, suppress=True)
env = SharpaBimanualEnv(render=False)
obs = env.reset(seed=1, side="right")
print("start q right", env.data.qpos[env.arm_qadr["right"]].round(2))
i0 = A.DIM_INDEX["right_x"]
targets = [[0.45, -0.10, 0.12, 0, 0, 0], [0.45, -0.10, 0.03, 0, 0, 0], [0.60, 0.17, 0.15, 0.5, 0, 0], [0.60, 0.17, 0.03, 0.5, 0, 0], [0.30, 0.0, 0.25, 0, 0.3, 0.3]]
for t in targets:
    tgt = env.cmd.copy(); tgt[i0:i0+6] = t
    t0 = time.time(); rep = env.execute(tgt); dt = time.time()-t0
    e_end = env.eef_state("right"); 
    for _ in range(2*SUBSTEPS): mujoco.mj_step(env.model, env.data)
    e_settled = env.eef_state("right")
    q = env.data.qpos[env.arm_qadr["right"]]
    print(f"target {np.array(t)} n={rep['n_steps']} ({dt:.2f}s wall) | err_end pos {np.linalg.norm(e_end[:3]-t[:3])*100:.1f}cm rot {np.abs(e_end[3:]-t[3:]).max():.3f} | err_settled pos {np.linalg.norm(e_settled[:3]-t[:3])*100:.1f}cm rot {np.abs(e_settled[3:]-t[3:]).max():.3f} | q {q.round(2)} | ik_err {np.linalg.norm(env.ik.q[env.arm_qadr['right']]-q):.3f}")
