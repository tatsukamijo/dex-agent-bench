"""IK reach + arm/table collision for can grasp heights, with multi-seed restarts; base at table level vs raised."""
import numpy as np, mujoco, mink
import dexicl.scene as S, dexicl.env as E
from dexicl.env import SharpaBimanualEnv, eef_to_pose
np.set_printoptions(precision=2, suppress=True)
SEEDS = [np.array([0, 0.3, 0, -2.0, 0, 2.3, 0.785]), np.array([0, 0.0, 0, -2.5, 0, 2.5, 0.785]), np.array([0, 0.6, 0, -1.6, 0, 2.2, 0.785]), np.array([0.3, 0.4, -0.3, -2.2, 0.3, 2.6, 0.5]), np.array([-0.3, 0.4, 0.3, -2.2, -0.3, 2.6, 1.1]), np.array([0, 0.8, 0, -1.2, 0, 2.0, 0.785])]
def solve(env, side, eef, seed, iters=300):
    d = env.data
    q = d.qpos.copy(); q[env.arm_qadr[side]] = seed; env.ik.update(q); env.posture.set_target(q)
    p, R = eef_to_pose(side, eef)
    env.frame_tasks[side].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
    other = "left" if side == "right" else "right"
    env.frame_tasks[other].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(d.site_xmat[env.grasp_site[other]].reshape(3,3)), d.site_xpos[env.grasp_site[other]]))
    tasks = [env.frame_tasks[side], env.frame_tasks[other], env.posture]
    for _ in range(iters):
        v = mink.solve_ik(env.ik, tasks, 0.05, solver="daqp", damping=1e-6, limits=env.limits, constraints=[env.freeze]); env.ik.integrate_inplace(v, 0.05)
    err = env.frame_tasks[side].compute_error(env.ik)
    return env.ik.q.copy(), np.linalg.norm(err[:3]), np.linalg.norm(err[3:])
for base_z in (0.0, 0.10):
    S.ARM_BASE = {"left": np.array([0.0, 0.35, base_z]), "right": np.array([0.0, -0.35, base_z])}; E.ARM_BASE = S.ARM_BASE
    env = SharpaBimanualEnv(render=False); m, d = env.model, env.data
    table_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    arm_geoms = set(g for g in range(m.ngeom) if (n := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])) and n.startswith("right_arm/") and (m.geom_contype[g] or m.geom_conaffinity[g]))
    print(f"=== base_z={base_z} (targets given in WORLD z, converted to base frame) ===")
    for pitch in (0.0, 0.3, 0.5):
        rows = []
        for (x, y, zw) in [(0.35, -0.12, 0.06), (0.45, 0.0, 0.06), (0.50, 0.12, 0.06), (0.60, 0.17, 0.06), (0.45, 0.0, 0.20), (0.60, 0.17, 0.22), (0.40, 0.0, 0.20)]:
            best = None
            for sd in SEEDS:
                q, pe, re = solve(env, "right", np.array([x, y, zw - base_z, 0, pitch, 0]), sd)
                if best is None or pe + 0.1*re < best[1] + 0.1*best[2]: best = (q, pe, re)
            d.qpos[:] = best[0]; mujoco.mj_forward(m, d)
            ncol = sum(1 for i in range(d.ncon) if {d.contact[i].geom1, d.contact[i].geom2} & arm_geoms and table_gid in (d.contact[i].geom1, d.contact[i].geom2))
            # min z of arm collision geoms
            zmin = min(d.geom_xpos[g][2] - m.geom_rbound[g] for g in arm_geoms)
            rows.append(f"({x:.2f},{y:+.2f},z_w={zw:.2f}): {best[1]*100:4.1f}cm/{best[2]:.2f} col={ncol} zmin={zmin - base_z + base_z:.3f} q={d.qpos[env.arm_qadr['right']].round(2)}")
        print(f" pitch={pitch}:\n   " + "\n   ".join(rows))
