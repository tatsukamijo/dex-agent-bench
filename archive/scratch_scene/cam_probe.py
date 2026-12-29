import numpy as np, mujoco, imageio, sys
from PIL import Image, ImageDraw
import dexicl.scene as S
from dexicl.env import SharpaBimanualEnv
from dexicl import actions as A
cands = {
 "A(-0.10,0,-0.02)v48": dict(pos=[-0.10,0,-0.02], xyaxes=[0,-1,0,-0.69,0,0.72], fovy=90),
 "B(-0.08,0,-0.06)v55": dict(pos=[-0.08,0,-0.06], xyaxes=[0,-1,0,-0.57,0,0.82], fovy=90),
 "C(-0.06,-0.08,-0.03)v50": dict(pos=[-0.06,-0.08,-0.03], xyaxes=[0,-1,0,-0.64,0,0.77], fovy=90),
 "D(-0.12,0,0.02)v45": dict(pos=[-0.12,0,0.02], xyaxes=[0,-1,0,-0.71,0,0.71], fovy=75),
}
tiles = []
for name, cfg in cands.items():
    S.WRIST_CAM = cfg
    env = SharpaBimanualEnv()
    obs = env.reset(seed=1, side="right")
    x, y, yaw = env.object_init
    tgt = env.cmd.copy(); i0 = A.DIM_INDEX["right_x"]
    tgt[i0:i0+3] = np.array([x, y, 0.10]) - S.ARM_BASE["right"]
    env.execute(tgt)
    im = Image.fromarray(env.render("right_cam")); ImageDraw.Draw(im).text((3,3), name, fill=(255,255,0)); tiles.append(np.array(im))
    tgt[i0+2] = 0.03; env.execute(tgt)
    im = Image.fromarray(env.render("right_cam")); ImageDraw.Draw(im).text((3,3), name+" low", fill=(255,255,0)); tiles.append(np.array(im))
    if name.startswith("A"):
        top = Image.fromarray(env.render("top_cam")); ImageDraw.Draw(top).text((3,3), "top", fill=(255,255,0)); tiles.append(np.array(top))
    env.renderer.close()
rows = [np.concatenate(tiles[i:i+3],1) for i in range(0,9,3)]
imageio.imwrite("archive/scratch_scene/cam_probe.png", np.concatenate(rows,0))
print("saved")
