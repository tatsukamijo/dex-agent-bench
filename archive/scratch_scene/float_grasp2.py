"""Floating right hand: scan grasp offsets / postures for an upright cylinder, palm pitched down by `pitch`."""
import numpy as np, mujoco, imageio, itertools, sys
from PIL import Image, ImageDraw
import dexicl.scene as S
from dexicl.scripted import posture, OPEN
from dexicl.env import roty
from dexicl import actions as A
MEN = S.MEN
CYL_R, CYL_H = 0.026, 0.10
def build():
    xml = f"""
<mujoco model="float">
  <option timestep="0.002" integrator="implicitfast" impratio="10" cone="elliptic" noslip_iterations="3"/>
  <visual><global offwidth="640" offheight="480"/><headlight diffuse="0.4 0.4 0.4" ambient="0.3 0.3 0.3"/></visual>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="table" type="box" size="0.5 0.5 0.02" pos="0 0 -0.02" rgba="0.8 0.8 0.8 1" friction="1.0 0.005 0.0001"/>
    <body name="object" pos="0 0 {CYL_H/2}"><freejoint name="object_joint"/>
      <geom name="object_geom" type="cylinder" size="{CYL_R} {CYL_H/2}" rgba="0.85 0.12 0.08 1" mass="0.1" friction="1.2 0.01 0.001" condim="4" solref="0.005 1" priority="1"/></body>
    <body name="mocap" mocap="true" pos="0 0 0.3"><geom type="sphere" size="0.005" contype="0" conaffinity="0" rgba="0 1 0 0.3"/></body>
    <body name="carrier" pos="0 0 0.3"><freejoint name="carrier"/><inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/></body>
    <camera name="cam" pos="0.45 -0.45 0.35" xyaxes="0.707 0.707 0 -0.4 0.4 0.82" fovy="50"/>
    <camera name="cam2" pos="-0.45 -0.45 0.35" xyaxes="0.707 -0.707 0 0.4 0.4 0.82" fovy="50"/>
  </worldbody>
  <equality><weld body1="mocap" body2="carrier"/></equality>
</mujoco>"""
    spec = mujoco.MjSpec.from_string(xml)
    hand = mujoco.MjSpec.from_file(str(MEN / "sharpa_wave" / "right_hand.xml"))
    for k in list(hand.keys): hand.delete(k)
    spec.attach(hand, prefix="h/", frame=spec.body("carrier").add_frame(pos=[0,0,0], quat=[1,0,0,0]))
    return spec.compile()
M = build()
def quat_from_R(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten()); return q
def trial(closed, grasp_local, pitch=0.3, save=None):
    m = M; d = mujoco.MjData(m)
    R = roty(pitch) @ S.R0["right"]
    hand_act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"h/right_{j}") for j in A.HAND_JOINTS]
    mid = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mocap")]
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "carrier")]
    cyl_c = np.array([0, 0, CYL_H/2])
    def set_mocap(p_grasp_world):
        d.mocap_pos[mid] = p_grasp_world - R @ grasp_local; d.mocap_quat[mid] = quat_from_R(R)
    n = R @ np.array([1.0, 0, 0])  # palm normal in world
    set_mocap(cyl_c - 0.12 * np.array([n[0], n[1], 0]) / np.linalg.norm(n[:2]))
    d.qpos[qadr:qadr+3] = d.mocap_pos[mid]; d.qpos[qadr+3:qadr+7] = d.mocap_quat[mid]
    d.ctrl[hand_act] = posture(**OPEN)
    frames = []
    r = mujoco.Renderer(m, 240, 320) if save else None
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
    wrist_target = cyl_c - R @ grasp_local
    go(wrist_target, 60); snap("advanced")
    push = d.xpos[obj] - cyl_c
    d.ctrl[hand_act] = closed
    for _ in range(400): mujoco.mj_step(m, d)
    snap("closed")
    og_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
    contacts = sorted({(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, (c.geom2 if c.geom1 == og_id else c.geom1)) or f"geom{(c.geom2 if c.geom1 == og_id else c.geom1)}").replace("h/right_","") for c in [d.contact[i] for i in range(d.ncon)] if c.geom1 == og_id or c.geom2 == og_id})
    go(wrist_target + np.array([0, 0, 0.15]), 80)
    for _ in range(200): mujoco.mj_step(m, d)
    lifted = d.xpos[obj][2] > CYL_H/2 + 0.08
    snap("lifted")
    go(wrist_target + np.array([0.15, 0.1, 0.15]), 60)
    for _ in range(300): mujoco.mj_step(m, d)
    held = d.xpos[obj][2] > CYL_H/2 + 0.08
    snap("moved")
    # place back down and open
    go(wrist_target + np.array([0.15, 0.1, 0.003]), 60)
    d.ctrl[hand_act] = posture(**OPEN)
    for _ in range(300): mujoco.mj_step(m, d)
    go(wrist_target + np.array([0.15, 0.1, 0.003]) - 0.12*np.array([n[0], n[1], 0]) / np.linalg.norm(n[:2]), 60)
    for _ in range(200): mujoco.mj_step(m, d)
    upright = abs(d.xmat[obj].reshape(3,3)[2,2]) > 0.9
    snap("released")
    if save: imageio.imwrite(save, np.concatenate(frames, 0)); r.close()
    return dict(lifted=bool(lifted), held=bool(held), upright_after=bool(upright), push=np.round(push,3).tolist(), contacts=contacts)
if __name__ == "__main__":
    postures = {
      "p1": dict(thumb=(1.3, 0.0, 0.9, 0.0, 0.7), fingers=(1.0, 1.4, 0.8), pinky_cmc=0.1),
      "p2": dict(thumb=(1.5, 0.0, 1.2, 0.0, 1.0), fingers=(1.2, 1.5, 1.0), pinky_cmc=0.2),
      "p3": dict(thumb=(1.0, 0.3, 0.8, 0.2, 0.8), fingers=(1.4, 1.6, 1.2), pinky_cmc=0.2),
    }
    results = []
    for pitch in (0.5, 0.6):
        for gz in (0.08,):
            for gx in (0.05,):
                for pn, p in postures.items():
                    res = trial(posture(**p), np.array([gx, 0.0, gz]), pitch=pitch)
                    results.append((pitch, gz, gx, pn, res))
                    print(f"pitch={pitch} gz={gz} gx={gx} {pn}: lifted={res['lifted']} held={res['held']} upright={res['upright_after']} push={res['push']} contacts={res['contacts']}")
    good = [r for r in results if r[4]['held']]
    print("HELD:", [(r[0], r[1], r[2], r[3]) for r in good])
    if good:
        pitch, gz, gx, pn, _ = good[0]
        trial(posture(**postures[pn]), np.array([gx, 0.0, gz]), pitch=pitch, save="archive/scratch_scene/float_pitch05.png")
