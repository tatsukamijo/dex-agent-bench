import mujoco, numpy as np, imageio
from PIL import Image, ImageDraw
MEN = "/home/tatsuya.kamijo/dex_icl_vlm/third_party/mujoco_menagerie"
# Render the bare right hand from several directions to learn palm orientation.
spec = mujoco.MjSpec.from_file(f"{MEN}/sharpa_wave/right_hand.xml")
spec.worldbody.add_light(pos=[0,0,1], dir=[0,0,-1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
spec.worldbody.add_light(pos=[1,1,1], dir=[-1,-1,-1])
# axis markers at wrist: x red, y green, z blue
for ax, rgba in zip(np.eye(3), [[1,0,0,1],[0,1,0,1],[0,0,1,1]]):
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.r_[0,0,0, 0.08*ax], size=[0.003,0,0], rgba=rgba, contype=0, conaffinity=0)
views = {"from_+x": ([0.6,0,0.1],[-1,0,0]), "from_-x": ([-0.6,0,0.1],[1,0,0]), "from_+y": ([0,0.6,0.1],[0,-1,0]), "from_+z": ([0,0,0.7],[0,0,-1])}
for name,(pos,d) in views.items():
    d = np.array(d, float); d/=np.linalg.norm(d)
    # camera looks along -z of its frame; build frame with zaxis = -d
    z = -d; up = np.array([0,0,1.0]) if abs(d[2])<0.9 else np.array([1.0,0,0])
    x = np.cross(up, z); x/=np.linalg.norm(x); y = np.cross(z, x)
    spec.worldbody.add_camera(name=name, pos=pos, xyaxes=np.r_[x,y], fovy=45)
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m,d)
r = mujoco.Renderer(m, 320, 320)
tiles = []
for name in views:
    r.update_scene(d, camera=name); im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((5,5), name+" (x red, y green, z blue)", fill=(255,255,0)); tiles.append(np.array(im))
# also flexed
d.qpos[:] = m.jnt_range[:,1]; mujoco.mj_forward(m,d)
for name in ["from_+x","from_-x"]:
    r.update_scene(d, camera=name); im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((5,5), name+" FLEXED", fill=(255,255,0)); tiles.append(np.array(im))
grid = np.concatenate([np.concatenate(tiles[:3],1), np.concatenate(tiles[3:],1)],0)
imageio.imwrite("hand_views.png", grid)
print("saved hand_views.png", grid.shape)
