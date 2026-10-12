"""IK reachability + table-collision check for palm-forward side grasp vs base height and palm pitch."""
import numpy as np, mujoco, mink, itertools
import dexicl.scene as S
from dexicl.env import SharpaBimanualEnv, eef_to_pose, rotz, roty
from dexicl import actions as A
np.set_printoptions(precision=2, suppress=True)
def run(base_z, pitch_list, targets):
    S.ARM_BASE = {"left": np.array([0.0, 0.35, base_z]), "right": np.array([0.0, -0.35, base_z])}
    import dexicl.env as E; E.ARM_BASE = S.ARM_BASE
    env = SharpaBimanualEnv(render=False)
    m, d = env.model, env.data
    table_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    arm_geoms = [g for g in range(m.ngeom) if (n := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)) and n.startswith("right_arm/") and m.geom_contype[g]]
    seed = np.array([0, 0.3, 0, -2.0, 0, 2.3, 0.785])
    for pitch in pitch_list:
        rows = []
        for (x, y, z) in targets:
            eef = np.array([x, y, z, 0.0, pitch, 0.0])
            q = d.qpos.copy(); q[env.arm_qadr["right"]] = seed; env.ik.update(q); env.posture.set_target(q)
            p, R = eef_to_pose("right", eef)
            env.frame_tasks["right"].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
            env.frame_tasks["left"].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(d.site_xmat[env.grasp_site["left"]].reshape(3,3)), d.site_xpos[env.grasp_site["left"]]))
            tasks = [env.frame_tasks["right"], env.frame_tasks["left"], env.posture]
            for _ in range(300):
                v = mink.solve_ik(env.ik, tasks, 0.05, solver="daqp", damping=1e-6, limits=env.limits, constraints=[env.freeze]); env.ik.integrate_inplace(v, 0.05)
            err = env.frame_tasks["right"].compute_error(env.ik)
            # collision check: set qpos and look for arm-table contacts
            d.qpos[:] = env.ik.q; mujoco.mj_forward(m, d)
            ncol = sum(1 for i in range(d.ncon) if ((d.contact[i].geom1 == table_gid and d.contact[i].geom2 in arm_geoms) or (d.contact[i].geom2 == table_gid and d.contact[i].geom1 in arm_geoms)))
            rows.append(f"({x:.2f},{y:+.2f},{z:.2f}): {np.linalg.norm(err[:3])*100:4.1f}cm/{np.linalg.norm(err[3:]):.2f} col={ncol}")
        print(f"base_z={base_z:.2f} pitch={pitch:.2f}:\n   " + "\n   ".join(rows))
targets = [(0.35, -0.1, 0.035), (0.45, 0.0, 0.035), (0.50, 0.15, 0.035), (0.60, 0.17, 0.045), (0.45, 0.0, 0.07), (0.45, 0.0, 0.16), (0.60, 0.17, 0.20)]
for bz in (0.0, 0.15, 0.30):
    run(bz, [0.0, 0.5, 0.8], targets)
