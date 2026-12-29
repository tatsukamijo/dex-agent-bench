"""Random-restart IK + arm/table collision comparison across arms, pitches and base heights."""
import numpy as np, mujoco, mink, sys
import dexicl.scene as S, dexicl.env as E
from dexicl.env import SharpaBimanualEnv, eef_to_pose
np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)
TARGETS = [(0.35, -0.12, 0.06), (0.45, 0.0, 0.06), (0.50, 0.12, 0.06), (0.60, 0.17, 0.06), (0.33, 0.08, 0.06), (0.45, 0.0, 0.20), (0.60, 0.17, 0.22), (0.40, 0.0, 0.20), (0.48, -0.1, 0.20)]
def solve(env, side, eef, seed, iters=150):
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
arms = sys.argv[1:] or ["panda", "ur5e", "xarm7"]
for arm in arms:
    for base_z in (0.0, 0.10):
        env = SharpaBimanualEnv(render=False, arm=arm, base_z=base_z); m, d = env.model, env.data
        table_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        arm_geoms = set(g for g in range(m.ngeom) if (n := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])) and n.startswith("right_arm/") and (m.geom_contype[g] or m.geom_conaffinity[g]))
        lo, hi = m.jnt_range[env.arm_jnt["right"]][:, 0], m.jnt_range[env.arm_jnt["right"]][:, 1]
        lo = np.where(np.isfinite(lo) & (hi > lo), lo, -3.0); hi = np.where(np.isfinite(hi) & (hi > lo), hi, 3.0)
        seeds = [env.home_q] + [rng.uniform(np.maximum(lo, -3.0), np.minimum(hi, 3.0)) for _ in range(24)]
        for pitch in (0.0, 0.3, 0.5):
            summary = []
            for (x, y, zw) in TARGETS:
                best = None
                for sd in seeds:
                    q, pe, re = solve(env, "right", np.array([x, y, zw - base_z, 0, pitch, 0]), sd)
                    d.qpos[:] = q; mujoco.mj_forward(m, d)
                    ncol = sum(1 for i in range(d.ncon) if {d.contact[i].geom1, d.contact[i].geom2} & arm_geoms and table_gid in (d.contact[i].geom1, d.contact[i].geom2))
                    score = pe + 0.1 * re + 0.05 * ncol
                    if best is None or score < best[0]: best = (score, pe, re, ncol, q[env.arm_qadr["right"]].copy())
                summary.append(f"{best[1]*100:.1f}cm/{best[2]:.2f}/c{best[3]}")
            n_ok = sum(1 for s_ in summary if s_.startswith("0.") and s_.endswith("c0"))
            print(f"{arm:6s} base_z={base_z:.2f} pitch={pitch:.1f}: ok {n_ok}/{len(TARGETS)} | " + " ".join(summary))
