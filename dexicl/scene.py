"""Build the bimanual Panda + Sharpa Wave MuJoCo model with MjSpec."""
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
MEN = ROOT / "third_party" / "mujoco_menagerie"

TABLE_HALF = (0.45, 0.6, 0.02)          # table top at z = 0, spans x in [0, 0.9], y in [-0.6, 0.6]
TABLE_CENTER = (0.45, 0.0)
ARM_SPECS = {
    "panda": {"file": "franka_emika_panda/panda_nohand.xml"},
    "ur5e": {"file": "universal_robots_ur5e/ur5e.xml"},
    "xarm7": {"file": "ufactory_xarm7/xarm7_nohand.xml"},
}
DEFAULT_ARM = "xarm7"
BASE_Y = 0.35
BASE_Z = 0.0
ARM_BASE = {"left": np.array([0.0, BASE_Y, BASE_Z]), "right": np.array([0.0, -BASE_Y, BASE_Z])}


def set_base_height(z):
    global BASE_Z
    BASE_Z = z
    ARM_BASE["left"] = np.array([0.0, BASE_Y, z])
    ARM_BASE["right"] = np.array([0.0, -BASE_Y, z])
# Grasp point in the hand (wrist_site) frame: in front of the palm (palm faces +x), where an enclosed
# object's centre sits (palm surface at x=0.025, plus half an object), between the wrist and the finger MCPs.
GRASP_SITE_LOCAL = np.array([0.05, 0.0, 0.09])
# Bracket mount: hand x (palm normal) -> flange z, hand y -> flange y, hand z (fingers) -> -flange x.
# That is a -90 deg rotation about the flange y axis; it puts "palm down, fingers forward" at Panda's natural joint-7 angle.
HAND_MOUNT_QUAT = np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0])
# World orientation of each hand at the nominal start pose (yaw=pitch=roll=0): palm facing forward (+x),
# fingers pointing outward (right hand -> -y, left hand -> +y), thumb up. Columns = world images of hand x,y,z.
R0 = {"right": np.array([[1.0, 0.0, 0.0],
                         [0.0, 0.0, -1.0],
                         [0.0, 1.0, 0.0]]),
      "left": np.array([[1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, -1.0, 0.0]])}
OBJECT_RADIUS = 0.026
OBJECT_HEIGHT = 0.10
OBJECT_HALF_H = OBJECT_HEIGHT / 2
OBJECT_MASS = 0.10
TARGET_POS = {"left": np.array([0.60, 0.18, 0.0]), "right": np.array([0.60, -0.18, 0.0])}
TARGET_RADIUS = 0.05
OBJECT_SPAWN = {"x": (0.33, 0.52), "y_abs": (0.27, 0.46), "yaw_deg": (-180.0, 180.0)}
GRASP_PITCH = 0.3   # downward tilt of the palm used by the scripted expert (rad)
ARM_HOME_Q = np.array([0.0, 0.3, 0.0, -2.0, 0.0, 2.3, 0.785])
IMG = 224
WRIST_CAM = {"pos": [-0.06, 0.15, 0.03], "look_at": [0.05, 0.0, 0.08], "up": [0.0, 1.0, 0.0], "fovy": 70}   # right hand frame; mirrored (y -> -y) for the left


def camera_xyaxes(pos, look_at, up):
    """MuJoCo camera xyaxes (image right, image up) for a camera at `pos` looking at `look_at`."""
    pos, look_at, up = (np.asarray(v, float) for v in (pos, look_at, up))
    d = look_at - pos
    d /= np.linalg.norm(d)
    z = -d
    y = up - np.dot(up, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.r_[x, y].tolist()

BASE_XML = """
<mujoco model="sharpa_bimanual">
  <option timestep="0.002" integrator="implicitfast" impratio="10" cone="elliptic" noslip_iterations="3"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.25 0.25 0.25" ambient="0.2 0.2 0.2" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.80 0.78" rgb2="0.62 0.62 0.60" width="512" height="512" mark="edge" markrgb="0.55 0.55 0.55"/>
    <material name="table_mat" texture="grid" texrepeat="9 12" texuniform="false" reflectance="0.0"/>
    <material name="floor_mat" rgba="0.35 0.38 0.42 1"/>
    <material name="cube_mat" rgba="0.85 0.12 0.08 1"/>
    <material name="target_mat" rgba="0.1 0.35 0.9 1"/>
    <material name="rail_mat" rgba="0.3 0.3 0.32 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 0 2.5" dir="0 0 -1" directional="true" diffuse="0.35 0.35 0.35" castshadow="true"/>
    <light pos="1.2 -1.0 1.8" dir="-0.5 0.5 -1" diffuse="0.2 0.2 0.2" castshadow="false"/>
    <light pos="1.2 1.0 1.8" dir="-0.5 -0.5 -1" diffuse="0.2 0.2 0.2" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor_mat" pos="0 0 -0.75"/>
    <geom name="table" type="box" size="0.45 0.6 0.02" pos="0.45 0 -0.02" material="table_mat" friction="0.4 0.005 0.0001"/>
    <geom name="rail" type="box" size="0.08 0.6 0.02" pos="-0.08 0 -0.02" material="rail_mat"/>
    <camera name="top_cam" pos="0.45 0 1.25" xyaxes="0 -1 0 1 0 0" fovy="55"/>
    <body name="object" pos="0.45 -0.35 0.05">
      <freejoint name="object_joint"/>
      <geom name="object_geom" type="cylinder" size="0.026 0.05" material="cube_mat" mass="0.10" friction="0.4 0.005 0.0001" condim="4" solref="0.005 1"/>
      <geom name="object_stripe" type="cylinder" size="0.0262 0.006" pos="0 0 0.03" rgba="1 1 1 1" contype="0" conaffinity="0" mass="0"/>
    </body>
    <geom name="target_left" type="box" size="0.06 0.06 0.0005" pos="0.60 0.18 0.0005" material="target_mat" contype="0" conaffinity="0"/>
    <geom name="target_right" type="box" size="0.06 0.06 0.0005" pos="0.60 -0.18 0.0005" material="target_mat" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>
"""


def build_spec(arm_name=None):
    arm_name = arm_name or DEFAULT_ARM
    spec = mujoco.MjSpec.from_string(BASE_XML)
    wb = spec.worldbody
    info = {"arm": arm_name}
    for side in ("left", "right"):
        arm = mujoco.MjSpec.from_file(str(MEN / ARM_SPECS[arm_name]["file"]))
        info["joints"] = [j.name for j in arm.joints]
        info["actuators"] = [a.name for a in arm.actuators]
        home = [k for k in arm.keys if k.name == "home"]
        info["home_q"] = np.array(home[0].qpos) if home else np.zeros(len(info["joints"]))
        for k in list(arm.keys):
            arm.delete(k)
        base = wb.add_body(name=f"{side}_base", pos=ARM_BASE[side].tolist())
        if BASE_Z > 0:
            base.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.08, BASE_Z / 2, 0], pos=[0, 0, -BASE_Z / 2],
                          rgba=[0.3, 0.3, 0.32, 1], contype=0, conaffinity=0)
        spec.attach(arm, prefix=f"{side}_arm/", frame=base.add_frame())
        hand = mujoco.MjSpec.from_file(str(MEN / "sharpa_wave" / f"{side}_hand.xml"))
        for k in list(hand.keys):
            hand.delete(k)
        # High-friction, torsional-friction contacts on the hand's collision geometry (object/table friction is lower,
        # so pushed objects slide instead of tipping while grasps stay firm; MuJoCo takes the max over the pair).
        for g in hand.geoms:
            if g.contype != 0 or g.conaffinity != 0:
                g.friction = [1.5, 0.01, 0.0001]
                g.condim = 4
        # Bracket: rotate the hand root relative to the arm's attachment site, then attach at that site.
        hand.body(f"{side}_hand_C_MC").quat = HAND_MOUNT_QUAT.tolist()
        spec.attach(hand, prefix=f"{side}_hand/", site=spec.site(f"{side}_arm/attachment_site"))
        palm = spec.body(f"{side}_hand/{side}_hand_C_MC")
        palm.add_site(name=f"{side}_hand/grasp_site", pos=GRASP_SITE_LOCAL.tolist(), size=[0.006, 0.006, 0.006],
                      rgba=[1, 1, 0, 0.0], group=5)
        # Wrist camera on the back of the hand, looking along the fingers and tilted toward the palm side.
        mirror = np.array([1.0, -1.0, 1.0]) if side == "left" else np.array([1.0, 1.0, 1.0])
        cam_pos = np.array(WRIST_CAM["pos"]) * mirror
        palm.add_camera(name=f"{side}_cam", pos=cam_pos.tolist(), fovy=WRIST_CAM["fovy"],
                        xyaxes=camera_xyaxes(cam_pos, np.array(WRIST_CAM["look_at"]) * mirror, np.array(WRIST_CAM["up"]) * mirror))
    return spec, info


def build_model(arm_name=None):
    spec, info = build_spec(arm_name)
    model = spec.compile()
    return model, spec, info


if __name__ == "__main__":
    m, s, info = build_model()
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "ngeom", m.ngeom)
    Path(ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "sharpa_bimanual.xml").write_text(s.to_xml())
    print("wrote data/sharpa_bimanual.xml")
