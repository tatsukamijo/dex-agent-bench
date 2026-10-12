import numpy as np, mujoco, mink, itertools
from dexicl.env import SharpaBimanualEnv, eef_to_pose
from dexicl import actions as A
np.set_printoptions(precision=2, suppress=True)
env = SharpaBimanualEnv(render=False)
m = env.model
def ik_from(q_seed_arm, side, eef, iters=200, posture=None):
    q = env.data.qpos.copy(); q[env.arm_qadr[side]] = q_seed_arm
    env.ik.update(q)
    env.posture.set_target(q if posture is None else posture)
    p, R = eef_to_pose(side, eef)
    env.frame_tasks[side].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
    other = "left" if side == "right" else "right"
    env.frame_tasks[other].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(env.data.site_xmat[env.grasp_site[other]].reshape(3,3)), env.data.site_xpos[env.grasp_site[other]]))
    tasks = [env.frame_tasks[side], env.frame_tasks[other], env.posture]
    for _ in range(iters):
        v = mink.solve_ik(env.ik, tasks, 0.05, solver="daqp", damping=1e-6, limits=env.limits, constraints=[env.freeze])
        env.ik.integrate_inplace(v, 0.05)
    err = env.frame_tasks[side].compute_error(env.ik)
    return env.ik.q[env.arm_qadr[side]].copy(), np.linalg.norm(err[:3]), np.linalg.norm(err[3:])
mujoco.mj_resetData(m, env.data)
seeds = {"home": np.array([0, -0.4, 0, -2.3, 0, 1.9, 0.785]), "ready": np.array([0, 0.3, 0, -2.0, 0, 2.3, 0.785]), "ready2": np.array([0, 0.6, 0, -1.8, 0, 2.4, 0.785])}
for name, qs in seeds.items():
    # FK of seed: where is the grasp site?
    env.data.qpos[env.arm_qadr["right"]] = qs; mujoco.mj_forward(m, env.data)
    print(f"seed {name}: grasp site (base frame) {(env.data.site_xpos[env.grasp_site['right']] - np.array([0,-0.35,0])).round(3)}, eef {env.eef_state('right').round(2)}")
print("--- reachability (pos err cm / rot err rad) from seed 'ready', palm-down ---")
for z in (0.03, 0.15, 0.30):
    for x in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        row = []
        for y in (-0.3, -0.15, 0.0, 0.15, 0.3):
            q, pe, re = ik_from(seeds["ready"], "right", [x, y, z, 0, 0, 0])
            row.append(f"{pe*100:4.1f}/{re:.2f}")
        print(f"z={z:.2f} x={x:.2f}: " + "  ".join(row))
print("--- same with yaw=0.5, and pitch 0.3 at a few points ---")
for eef in ([0.45,-0.1,0.03,0.5,0,0],[0.6,0.17,0.03,0.5,0,0],[0.45,0,0.1,0,0.3,0],[0.45,0,0.1,0,0,0.3],[0.45,0,0.1,0,-0.3,0]):
    q, pe, re = ik_from(seeds["ready"], "right", eef); print(eef, f"{pe*100:.1f}cm {re:.3f}rad q={q}")
