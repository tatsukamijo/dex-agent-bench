import numpy as np, mujoco, imageio
from PIL import Image, ImageDraw
from dexicl.env import SharpaBimanualEnv, SUBSTEPS
from dexicl.scripted import ScriptedExpert
from dexicl import actions as A
from dexicl.scene import TARGET_POS
np.set_printoptions(precision=3, suppress=True)
env = SharpaBimanualEnv()
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
rows = []
for side in ("right", "left"):
    env.reset(seed=2, side=side)
    ex = ScriptedExpert(env, side)
    tiles = []
    for i, (vec, note) in enumerate(ex.plan()):
        rep = env.execute(vec)
        if i >= 5:
            tgt = TARGET_POS[side]
            cam.lookat[:] = [tgt[0], tgt[1], 0.08]; cam.distance = 0.5; cam.elevation = -15; cam.azimuth = 180 if side == "right" else 180
            env.renderer.update_scene(env.data, camera=cam); im = Image.fromarray(env.renderer.render())
            ImageDraw.Draw(im).text((3,3), f"{side} step{i} obj=({env.object_pos()[0]:.3f},{env.object_pos()[1]:.3f},{env.object_pos()[2]:.3f})", fill=(255,255,0))
            tiles.append(np.array(im))
            # side view from +y side
            cam.azimuth = 90; env.renderer.update_scene(env.data, camera=cam); im2 = Image.fromarray(env.renderer.render()); tiles.append(np.array(im2))
            st = env.state_dict()
            print(side, i, "obj", env.object_pos().round(3), "eef", env.eef_state(side).round(3), "tips", st[f"{side}_fingertip_force"], "hand q[:5]", np.round(st[f"{side}_hand_joint_pos"][:5],2))
    rows.append(np.concatenate(tiles, 1))
imageio.imwrite("archive/scratch_scene/diag_release.png", np.concatenate(rows, 0))
# settle check for left seed 3
env.reset(seed=3, side="left"); ex = ScriptedExpert(env, "left")
for vec, note in ex.plan(): env.execute(vec)
print("left seed3 immediately:", env.metrics())
for _ in range(10*SUBSTEPS): mujoco.mj_step(env.model, env.data)
print("left seed3 after 1s settle:", env.metrics())
env.renderer.close()
