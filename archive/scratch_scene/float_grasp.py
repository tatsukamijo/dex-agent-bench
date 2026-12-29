"""Floating (mocap-welded) right hand: test closed postures for the side power grasp on a cube, then lift."""
import numpy as np, mujoco, imageio, itertools
from PIL import Image, ImageDraw
import dexicl.scene as S
from dexicl.scripted import posture, OPEN
from dexicl import actions as A
MEN = S.MEN
def build(cube_half=0.0275):
    xml = f"""
<mujoco model="float">
  <option timestep="0.002" integrator="implicitfast" impratio="10" cone="elliptic" noslip_iterations="3"/>
  <visual><global offwidth="640" offheight="480"/><headlight diffuse="0.4 0.4 0.4" ambient="0.3 0.3 0.3"/></visual>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="table" type="box" size="0.5 0.5 0.02" pos="0 0 -0.02" rgba="0.8 0.8 0.8 1" friction="1.0 0.005 0.0001"/>
    <body name="object" pos="0 0 {cube_half}"><freejoint name="object_joint"/>
      <geom name="object_geom" type="box" size="{cube_half} {cube_half} {cube_half}" rgba="0.85 0.12 0.08 1" mass="0.08" friction="1.2 0.01 0.001" condim="4" solref="0.005 1" priority="1"/></body>
    <body name="mocap" mocap="true" pos="0 0 0.3"><geom type="sphere" size="0.005" contype="0" conaffinity="0" rgba="0 1 0 0.3"/></body>
    <body name="carrier" pos="0 0 0.3"><freejoint/><inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/><site name="carrier_site"/></body>
    <camera name="cam" pos="0.45 -0.45 0.35" xyaxes="0.707 0.707 0 -0.4 0.4 0.82" fovy="50"/>
    <camera name="cam2" pos="-0.45 -0.45 0.35" xyaxes="0.707 -0.707 0 0.4 0.4 0.82" fovy="50"/>
  </worldbody>
  <equality><weld body1="mocap" body2="carrier"/></equality>
</mujoco>"""
    spec = mujoco.MjSpec.from_string(xml)
    hand = mujoco.MjSpec.from_file(str(MEN / "sharpa_wave" / "right_hand.xml"))
    for k in list(hand.keys): hand.delete(k)
    car = spec.body("carrier")
    fr = car.add_frame(pos=[0,0,0], quat=[1,0,0,0])
    spec.attach(hand, prefix="h/", frame=fr)
    m = spec.compile(); return m
def quat_from_R(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten()); return q
def trial(closed, cube_half=0.0275, grasp_local=S.GRASP_SITE_LOCAL, R=S.R0["right"], save=None, verbose=False):
    m = build(cube_half); d = mujoco.MjData(m)
    hand_act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"h/right_{j}") for j in A.HAND_JOINTS]
    mocap_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mocap") - 0
    mid = m.body_mocapid[mocap_id]
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    car = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "carrier")
    # place hand so that the grasp point (hand frame grasp_local) coincides with the cube centre
    cube_c = np.array([0, 0, cube_half])
    def set_mocap(p_grasp_world):
        wrist = p_grasp_world - R @ grasp_local
        d.mocap_pos[mid] = wrist; d.mocap_quat[mid] = quat_from_R(R)
    # start 10 cm behind along -x, open
    set_mocap(cube_c + np.array([-0.10, 0, 0.0]))
    # initialise carrier qpos to the mocap pose to avoid a jump
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "carrier"); 
    qadr = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_bodyid[j] == car][0]
    d.qpos[qadr:qadr+3] = d.mocap_pos[mid]; d.qpos[qadr+3:qadr+7] = d.mocap_quat[mid]
    d.ctrl[hand_act] = posture(**OPEN)
    r = mujoco.Renderer(m, 240, 320); frames = []
    def snap(tag):
        if save:
            r.update_scene(d, camera="cam"); a = r.render(); r.update_scene(d, camera="cam2"); b = r.render()
            im = Image.fromarray(np.concatenate([a, b], 1)); ImageDraw.Draw(im).text((3,3), tag, fill=(255,255,0)); frames.append(np.array(im))
    def go(p, steps=50):
        p0 = d.mocap_pos[mid].copy()
        for k in range(1, steps+1):
            d.mocap_pos[mid] = p0 + (p - p0) * k / steps
            for _ in range(10): mujoco.mj_step(m, d)
    for _ in range(200): mujoco.mj_step(m, d)
    snap("start")
    wrist_target = cube_c - R @ grasp_local
    go(wrist_target, 60); snap("advanced")
    adv_obj = d.xpos[obj].copy()
    d.ctrl[hand_act] = closed
    for _ in range(400): mujoco.mj_step(m, d)
    snap("closed")
    tips = {}
    f6 = np.zeros(6)
    for f in ("thumb","index","middle","ring","pinky"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"h/right_{f}_fingertip_collision")
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == g or c.geom2 == g:
                og = c.geom2 if c.geom1 == g else c.geom1
                mujoco.mj_contactForce(m, d, i, f6); tot += abs(f6[0])
        tips[f] = round(tot, 1)
    obj_contacts = set()
    og_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 == og_id or c.geom2 == og_id:
            other = c.geom2 if c.geom1 == og_id else c.geom1
            obj_contacts.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other))
    go(wrist_target + np.array([0, 0, 0.15]), 80)
    for _ in range(200): mujoco.mj_step(m, d)
    snap("lifted")
    lifted = d.xpos[obj][2] > 0.10
    # shake: move sideways
    go(wrist_target + np.array([0.15, 0.1, 0.15]), 60); 
    for _ in range(200): mujoco.mj_step(m, d)
    held = d.xpos[obj][2] > 0.10
    snap("moved")
    if save: imageio.imwrite(save, np.concatenate(frames, 0))
    r.close()
    return dict(lifted=bool(lifted), held=bool(held), obj_z=round(float(d.xpos[obj][2]),3), tips=tips, obj_push=np.round(adv_obj - cube_c, 3).tolist(), contacts=sorted(obj_contacts))
if __name__ == "__main__":
    cands = {
      "c1": dict(thumb=(1.3, 0.0, 0.9, 0.0, 0.7), fingers=(1.0, 1.4, 0.8), pinky_cmc=0.1),
      "c2": dict(thumb=(1.0, 0.3, 0.6, 0.0, 0.5), fingers=(0.9, 1.3, 0.6)),
      "c3": dict(thumb=(0.8, 0.3, 0.8, 0.2, 0.8), fingers=(1.2, 1.2, 0.5)),
      "c4": dict(thumb=(1.5, 0.0, 1.2, 0.0, 1.0), fingers=(0.7, 1.5, 1.0)),
      "c5": dict(thumb=(0.0, 0.0, 0.0, 0.0, 0.0), fingers=(1.0, 1.4, 0.8)),
      "c6": dict(thumb=(1.2, -0.3, 0.8, -0.2, 0.6), fingers=(1.0, 1.4, 0.8)),
    }
    for name, c in cands.items():
        res = trial(posture(**c), save=f"archive/scratch_scene/float_{name}.png")
        print(name, c, "->", res)
