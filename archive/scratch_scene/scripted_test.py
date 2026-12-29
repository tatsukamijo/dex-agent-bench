import sys, numpy as np, mujoco, imageio, json, time
from PIL import Image, ImageDraw
from dexicl.env import SharpaBimanualEnv, CAMERAS
from dexicl.scripted import ScriptedExpert
from dexicl import actions as A
np.set_printoptions(precision=3, suppress=True)
env = SharpaBimanualEnv()
m = env.model
print("left ranges equal to right?", all(np.allclose(m.jnt_range[j], m.jnt_range[k]) for j, k in zip(env.hand_jnt["left"], env.hand_jnt["right"])))
for j, k in zip(env.hand_jnt["left"], env.hand_jnt["right"]):
    if not np.allclose(m.jnt_range[j], m.jnt_range[k]): print("  differs:", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), m.jnt_range[j], m.jnt_range[k])
seeds = [int(a) for a in sys.argv[1:]] or [1]
for seed in seeds:
    for side in ("right", "left"):
        obs = env.reset(seed=seed, side=side)
        ex = ScriptedExpert(env, side)
        frames = []
        t0 = time.time()
        for i, (vec, note) in enumerate(ex.plan()):
            rep = env.execute(vec)
            st = env.state_dict()
            frames.append(np.concatenate([env.render(c) for c in CAMERAS], 1))
            print(f"seed {seed} {side} step {i}: n={rep['n_steps']} appr={rep['approver']} eef_err={np.linalg.norm(env.eef_state(side)[:3]-vec[A.DIM_INDEX[side+'_x']:A.DIM_INDEX[side+'_x']+3])*100:.1f}cm obj={env.object_pos().round(3)} tips={st[side+'_fingertip_force']}")
        env.settle(1.0)
        print(f"seed {seed} {side}: SUCCESS={env.success()} metrics={env.metrics()} ({time.time()-t0:.1f}s)")
        imageio.mimsave(f"archive/scratch_scene/scripted_{seed}_{side}.gif", frames, duration=0.6)
        imageio.imwrite(f"archive/scratch_scene/scripted_{seed}_{side}_strip.png", np.concatenate(frames[2:6], 0))
env.renderer.close()
