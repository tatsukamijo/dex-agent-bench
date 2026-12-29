"""Assemble: table + two Panda (nohand) arms + Sharpa Wave hands + cube + target. Render probe views."""
import mujoco, numpy as np, imageio
from PIL import Image, ImageDraw
MEN = "/home/tatsuya.kamijo/dex_icl_vlm/third_party/mujoco_menagerie"

def quat_from_axis_angle(axis, ang):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    return np.r_[np.cos(ang/2), np.sin(ang/2)*axis]
def qmul(a, b):
    w1,x1,y1,z1 = a; w2,x2,y2,z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])

BASE_XML = """
<mujoco model="sharpa_bimanual">
  <option timestep="0.002" integrator="implicitfast" impratio="10" cone="elliptic" noslip_iterations="3"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.85 0.85 0.85" rgb2="0.75 0.75 0.75" width="256" height="256" mark="edge" markrgb="0.6 0.6 0.6"/>
    <material name="table_mat" texture="grid" texrepeat="8 8" texuniform="true" reflectance="0.05"/>
    <material name="floor_mat" rgba="0.35 0.38 0.42 1"/>
    <material name="cube_mat" rgba="0.9 0.15 0.1 1"/>
    <material name="target_mat" rgba="0.1 0.4 0.9 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true" diffuse="0.7 0.7 0.7"/>
    <light pos="1 -1 2" dir="-0.5 0.5 -1" diffuse="0.4 0.4 0.4" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="floor_mat" pos="0 0 -0.75"/>
    <geom name="table" type="box" size="0.45 0.6 0.02" pos="0.45 0 -0.02" material="table_mat" friction="1.0 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""
spec = mujoco.MjSpec.from_string(BASE_XML)
wb = spec.worldbody
# arm bases: on a rear rail, left arm at +y, right arm at -y; bases face +x
ARM_Y = 0.35
for side, ysign in (("left", +1), ("right", -1)):
    arm = mujoco.MjSpec.from_file(f"{MEN}/franka_emika_panda/panda_nohand.xml")
    # remove panda keyframe to avoid qpos size conflicts
    for k in list(arm.keys): arm.delete(k)
    base = wb.add_body(name=f"{side}_base", pos=[0.0, ysign*ARM_Y, 0.0])
    fr = base.add_frame()
    arm_frame = spec.attach(arm, prefix=f"{side}_arm/", frame=fr)
    hand = mujoco.MjSpec.from_file(f"{MEN}/sharpa_wave/{side}_hand.xml")
    for k in list(hand.keys): hand.delete(k)
    # find attachment site in the attached arm
    att = spec.site(f"{side}_arm/attachment_site")
    # Sharpa wrist frame: +z along fingers, palm faces +x (per probe render). Panda attachment: +z out of flange.
    # mount so fingers point along flange +z; rotate about z so palm faces a chosen direction later via yaw.
    hand_frame = spec.attach(hand, prefix=f"{side}_hand/", site=att)
m = spec.compile()
print("nq", m.nq, "nu", m.nu, "nbody", m.nbody)
print("joints:", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)][:12], "...")
print("actuators:", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in range(m.nu)][:10], "...")
d = mujoco.MjData(m)
# home pose for both arms
home = np.array([0, -0.3, 0, -2.2, 0, 1.9, 0.785])
for side in ("left","right"):
    for i in range(7):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_arm/joint{i+1}")
        d.qpos[m.jnt_qposadr[jid]] = home[i]
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_arm/actuator{i+1}")
        d.ctrl[aid] = home[i]
mujoco.mj_forward(m, d)
for side in ("left","right"):
    ws = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_hand/wrist_site")
    print(side, "wrist_site pos", d.site_xpos[ws].round(3), "z-axis(fingers)", d.site_xmat[ws].reshape(3,3)[:,2].round(2), "x-axis(palm normal)", d.site_xmat[ws].reshape(3,3)[:,0].round(2))
spec_xml = spec.to_xml()
open("scene_probe.xml","w").write(spec_xml)
# render probe views
r = mujoco.Renderer(m, 480, 640)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
views = [("front", 120, -25, 1.8, [0.45,0,0.1]), ("side", 200, -20, 1.8, [0.45,0,0.1]), ("top", 90, -89, 1.6, [0.45,0,0])]
tiles=[]
for name, az, el, dist, look in views:
    cam.azimuth=az; cam.elevation=el; cam.distance=dist; cam.lookat[:]=look
    r.update_scene(d, camera=cam); im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((5,5), name, fill=(255,255,0)); tiles.append(np.array(im))
imageio.imwrite("scene_probe.png", np.concatenate(tiles,1)); r.close()
print("saved scene_probe.png")
