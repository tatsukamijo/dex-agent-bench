"""Build the description of one I2RT YAM arm carrying a Sharpa Wave hand (22 joints) in place of its parallel gripper.

    python tools/yam_sharpa_urdf.py --yam <yam_arena/assets/yam> --sharpa <sharpa-urdf-usd-xml/wave_01> --out data/yam_sharpa

Writes <out>/yam_sharpa_left.urdf and <out>/yam_sharpa_right.urdf (plain Python, no simulator). What it does:

- the arm is yam_arm.urdf as it is up to joint6. The link that joint6 turns keeps its name `gripper` (the wrist camera
  is mounted on it and the kinematics refer to it), but the gripper body, its two finger carriages and joints 7 and 8
  are removed; an adapter plate (MOUNT_MASS, MOUNT_RADIUS x MOUNT_T) stands in for the mounting hardware;
- the hand is Sharpa's own `<side>_sharpa_wave_with_flange.urdf`, bolted to the plate by a fixed joint. The hand's
  frame has +z along the fingers and the palm facing +x; MOUNT_YAW turns it about z so that the palm faces the
  `gripper` link's +y: down and forward in the arm's ready pose (the benchmark's wrist camera, on the link's -y side, would
  be behind the back of the hand: dex_agent_bench/yam_sharpa.py moves it to the palm side). The other way round the palm would face up, and joint6 (+-120 deg) could not turn it down;
- link and joint names lose their `left_` / `right_` prefix, so both arms have the same names;
- mesh paths become absolute.
"""
import argparse, copy, math
import xml.etree.ElementTree as ET
from pathlib import Path

MOUNT_T = 0.012                    # adapter plate thickness (m): the hand's flange sits this far along the wrist axis
MOUNT_RADIUS = 0.032
MOUNT_MASS = 0.08
MOUNT_YAW = math.pi / 2            # hand frame about the wrist axis: its +x (palm normal) goes to the `gripper` link's +y
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND_JOINTS = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
               "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
               "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
               "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
               "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"]


def _plate():
    link = ET.Element("link", name="gripper")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=f"0 0 {MOUNT_T / 2}", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(MOUNT_MASS))
    ixx = MOUNT_MASS * (3 * MOUNT_RADIUS ** 2 + MOUNT_T ** 2) / 12
    ET.SubElement(inertial, "inertia", ixx=f"{ixx:.3e}", ixy="0", ixz="0", iyy=f"{ixx:.3e}", iyz="0", izz=f"{MOUNT_MASS * MOUNT_RADIUS ** 2 / 2:.3e}")
    for tag in ("visual", "collision"):
        el = ET.SubElement(link, tag)
        ET.SubElement(el, "origin", xyz=f"0 0 {MOUNT_T / 2}", rpy="0 0 0")
        ET.SubElement(ET.SubElement(el, "geometry"), "cylinder", radius=str(MOUNT_RADIUS), length=str(MOUNT_T))
        if tag == "visual":
            ET.SubElement(ET.SubElement(el, "material", name="mount"), "color", rgba="0.2 0.2 0.22 1")
    return link


def build(side, yam_dir, sharpa_dir, check_meshes=True):
    yam_dir, sharpa_dir = Path(yam_dir).resolve(), Path(sharpa_dir).resolve()
    arm = ET.parse(yam_dir / "yam_arm.urdf").getroot()
    hand = ET.parse(sharpa_dir / f"{side}_sharpa_wave" / f"{side}_sharpa_wave_with_flange.urdf").getroot()
    out = ET.Element("robot", name=f"yam_sharpa_{side}")
    for el in arm:
        if el.tag == "link" and el.get("name") in ("tip_left", "tip_right"):
            continue
        if el.tag == "joint" and el.get("name") in ("joint7", "joint8"):
            continue
        if el.tag == "link" and el.get("name") == "gripper":
            out.append(_plate()); continue
        el = copy.deepcopy(el)
        for mesh in el.iter("mesh"):
            mesh.set("filename", str(yam_dir / mesh.get("filename")))
        out.append(el)
    pre = f"{side}_"
    strip = lambda n: n[len(pre):] if n.startswith(pre) else n
    mount = ET.SubElement(out, "joint", name="hand_mount", type="fixed")
    ET.SubElement(mount, "origin", xyz=f"0 0 {MOUNT_T}", rpy=f"0 0 {MOUNT_YAW}")
    ET.SubElement(mount, "parent", link="gripper"); ET.SubElement(mount, "child", link="hand_flange")
    for el in hand:
        if el.tag not in ("link", "joint"):
            continue
        el = copy.deepcopy(el)
        el.set("name", strip(el.get("name")))
        for tag in ("parent", "child"):
            for t in el.iter(tag):
                t.set("link", strip(t.get("link")))
        for mesh in el.iter("mesh"):
            name = mesh.get("filename").split("/meshes/")[-1]
            mesh.set("filename", str(sharpa_dir / f"{side}_sharpa_wave" / "meshes" / name))
        out.append(el)
    names = [j.get("name") for j in out.iter("joint") if j.get("type") != "fixed"]
    assert names == [f"joint{i}" for i in range(1, 7)] + HAND_JOINTS, names
    for mesh in out.iter("mesh"):
        assert not check_meshes or Path(mesh.get("filename")).is_file(), mesh.get("filename")
    ET.indent(out)
    return ET.ElementTree(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yam", required=True); ap.add_argument("--sharpa", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-mesh-check", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        p = Path(a.out) / f"yam_sharpa_{side}.urdf"
        build(side, a.yam, a.sharpa, not a.no_mesh_check).write(p, encoding="utf-8", xml_declaration=True)
        print("wrote", p)
