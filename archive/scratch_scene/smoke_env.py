import numpy as np, mujoco, imageio, time
from PIL import Image, ImageDraw
from dexicl.env import SharpaBimanualEnv, CAMERAS
from dexicl import actions as A
np.set_printoptions(precision=3, suppress=True)
t0 = time.time()
env = SharpaBimanualEnv()
print("build+renderer", round(time.time()-t0, 2), "s; nq", env.model.nq)
print("fingertip geoms right:", {f: [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in gs] for f, gs in env.fingertip_geoms["right"].items()})
obs = env.reset(seed=1, side="right")
print("object init", env.object_init)
print(obs["text"])
for s in A.SIDES:
    print(s, "grasp site world", env.data.site_xpos[env.grasp_site[s]].round(3), "eef", env.eef_state(s).round(3))
tiles = [np.array(obs["images"][c]) for c in CAMERAS]
imageio.imwrite("archive/scratch_scene/smoke_reset.png", np.concatenate(tiles, 1))
# move right hand above the object, descend, then close fingers; check tracking
x, y, yaw = env.object_init
tgt = env.cmd.copy()
i0 = A.DIM_INDEX["right_x"]
from dexicl.scene import ARM_BASE
tgt[i0:i0+3] = np.array([x, y, 0.12]) - ARM_BASE["right"]
rep = env.execute(tgt); print("hover:", rep, "eef", env.eef_state("right").round(3), "err", (env.data.site_xpos[env.grasp_site["right"]] - np.array([x,y,0.12])).round(4))
tgt[i0+2] = 0.03 - 0.0
rep = env.execute(tgt); print("descend:", rep, "eef", env.eef_state("right").round(3), "obj", env.object_pos().round(3))
obs = env.observe()
tiles = [np.array(obs["images"][c]) for c in CAMERAS]
imageio.imwrite("archive/scratch_scene/smoke_descend.png", np.concatenate(tiles, 1))
print(obs["text"].split("\n")[-4:])
env.renderer.close()
