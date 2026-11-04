"""Two door-opening tasks on the DexJoCo bimanual Panda + Sharpa Wave scene (new tasks, not part of DexJoCo).

door     (DEXICL_TASK=door): a robosuite-style latched door (after robosuite's Door task, objects/door_lock.xml): a wooden
         door in a white frame stands on the far side of the table, facing the robot, hinged on its left edge (robot's
         left). A lever handle near its right edge holds a latch: the door only swings while the lever is pressed down
         (>= LEVER_UNLATCH); released, the lever springs back. The door opens toward the robot (pull).
cabinet  (DEXICL_TASK=cabinet): a tall dark wooden cabinet (after the image of a robot opening a filing cabinet): a fixed
         drawer above and below a middle compartment closed by a side-hinged door with a vertical bar handle near its
         left edge. The door is hinged on its right edge and opens toward the robot; a magnetic catch holds it shut until
         pulled firmly (high joint friction within CATCH_ANGLE of closed).

Same rig, task frame, executor, cameras and observation text as the other DexJoCo tasks (dexicl.mw_env.RigEnv); the scene is
the Sharpa microwave scene with the microwave and hot dog removed, as in dexicl.bottle_env. See docs/DOORS.md.
"""
import math
import xml.etree.ElementTree as ET
import numpy as np

from .mw_env import RigEnv, TASK_XML, ROOT, FRAME_ORIGIN, TABLE_DH, IMG, patch_rig
from .pick_env import _prune_assets

DOOR_XML = ROOT / "data" / "dexjoco" / "door_sharpa.xml"
CABINET_XML = ROOT / "data" / "dexjoco" / "cabinet_sharpa.xml"

WOOD_DARK, WOOD_MID, WHITE, METAL = "0.36 0.2 0.11 1", "0.55 0.33 0.18 1", "0.93 0.93 0.93 1", "0.78 0.78 0.8 1"

# ---- door (robosuite-style) ----
DOOR_W, DOOR_H, DOOR_T = 0.36, 0.44, 0.03      # panel width (y), height (z), thickness (x)
DOOR_Z0 = 0.03                                  # panel bottom above the table
POST_R, POST_H = 0.022, 0.52
LEVER_Z = 0.22                                  # lever pivot height above the table
LEVER_IN = 0.05                                 # lever pivot distance from the panel's free (right) edge
LEVER_LEN = 0.12                                # lever arm, pointing toward the hinge
LEVER_UNLATCH = math.radians(35)                # lever pressed this far down -> latch released
LEVER_MAX = math.radians(70)
DOOR_OPEN_MAX = math.radians(100)
DOOR_GOAL = math.radians(45)
DOOR_SPAWN_X, DOOR_SPAWN_Y = (0.88, 0.98), (0.01, 0.07)       # task frame, door plane (x) and panel centre (y)
DOOR_INSTRUCTION = ("Open the door: press its lever handle down to release the latch and pull the door open toward you "
                    "by at least 45 degrees. The door stays latched shut unless the lever is held down.")

# ---- cabinet ----
CAB_W, CAB_D, CAB_H, CAB_WALL = 0.34, 0.28, 0.52, 0.015
CAB_MID = (0.18, 0.34)                          # middle compartment, z from the table
CDOOR_T = 0.018
CATCH_ANGLE = math.radians(4)                   # magnetic catch range
CATCH_FRICTION, FREE_FRICTION = 0.6, 0.04       # hinge friction (N m) inside / outside the catch range
CDOOR_OPEN_MAX = math.radians(115)
CDOOR_GOAL = math.radians(60)
CAB_SPAWN_X, CAB_SPAWN_Y = (0.92, 1.0), (0.01, 0.07)          # task frame, cabinet centre
CABINET_INSTRUCTION = ("Open the cabinet: pull the door of the cabinet's middle compartment open by at least 60 degrees "
                       "using its bar handle. A magnetic catch holds the door shut until it is pulled firmly.")
SIDE_LABEL = "bimanual"


def _scene_root():
    """Sharpa microwave scene with the rig patches and the microwave / hot dog removed (as dexicl.bottle_env)."""
    tree = ET.parse(TASK_XML); root = tree.getroot()
    patch_rig(root)
    wb = root.find("worldbody")
    for child in list(wb):
        if child.tag == "body" and ({b.get("name") for b in child.iter("body")} & {"hot_dog", "microwave_object"}):
            wb.remove(child)
    bodies = {b.get("name") for b in root.iter("body")}
    joints = {j.get("name") for j in root.iter("joint")}
    for sec in ("sensor", "equality", "contact"):
        s = root.find(sec)
        if s is None:
            continue
        for el in list(s):
            refs = [el.get(k) for k in ("joint", "joint1", "joint2", "body", "body1", "body2", "objname") if el.get(k)]
            if any(r not in bodies and r not in joints for r in refs):
                s.remove(el)
    return tree, root, wb


def _box(parent, name, size, pos, rgba, **kw):
    return ET.SubElement(parent, "geom", {"name": name, "type": "box", "size": " ".join(f"{v:.4f}" for v in size),
                                          "pos": " ".join(f"{v:.4f}" for v in pos), "rgba": rgba, **kw})


def _cyl(parent, name, r, fromto, rgba, **kw):
    return ET.SubElement(parent, "geom", {"name": name, "type": "cylinder", "size": f"{r:.4f}",
                                          "fromto": " ".join(f"{v:.4f}" for v in fromto), "rgba": rgba, **kw})


def door_xml():
    """Scene + robosuite-style latched door. Frame body origin: centre of the door opening's bottom edge, on the table,
    door plane at x = 0 (the robot side is -x). Cached under data/."""
    tree, root, wb = _scene_root()
    f = ET.SubElement(wb, "body", {"name": "door_frame", "pos": "-0.4 0 1.0"})
    yl, yr = DOOR_W / 2 + POST_R + 0.004, -(DOOR_W / 2 + POST_R + 0.004)
    _box(f, "frame_base", (0.08, DOOR_W / 2 + 0.06, 0.01), (0.03, 0, 0.01), WHITE)
    _cyl(f, "frame_post_l", POST_R, (0, yl, 0.0, 0, yl, POST_H), WHITE)
    _cyl(f, "frame_post_r", POST_R, (0, yr, 0.0, 0, yr, POST_H), WHITE)
    _box(f, "frame_top", (POST_R, DOOR_W / 2 + POST_R + 0.004, 0.012), (0, 0, POST_H), WHITE)
    _box(f, "frame_stop", (0.006, 0.012, DOOR_H / 2 - 0.02), (DOOR_T / 2 + 0.006, -DOOR_W / 2 + 0.006, DOOR_Z0 + DOOR_H / 2), WHITE)   # door can't swing away from the robot
    d = ET.SubElement(f, "body", {"name": "door", "pos": f"0 {DOOR_W / 2:.4f} 0"})          # hinge line on the left edge
    ET.SubElement(d, "joint", {"name": "door_hinge", "type": "hinge", "axis": "0 0 -1", "limited": "true",
                               "range": f"0 {DOOR_OPEN_MAX:.4f}", "damping": "0.4", "frictionloss": "0.15", "armature": "0.01"})
    _box(d, "door_panel", (DOOR_T / 2, DOOR_W / 2 - 0.002, DOOR_H / 2), (0, -DOOR_W / 2, DOOR_Z0 + DOOR_H / 2), WOOD_DARK,
         mass="0.8", friction="1 0.005 0.0001")
    for i, z in enumerate((0.1, 0.3)):   # inset panels: visual only
        _box(d, f"door_inset{i}", (0.002, DOOR_W / 2 - 0.05, 0.075), (-DOOR_T / 2 - 0.001, -DOOR_W / 2, DOOR_Z0 + z + 0.02), WOOD_MID,
             contype="0", conaffinity="0", mass="0")
    py = -DOOR_W + LEVER_IN
    lv = ET.SubElement(d, "body", {"name": "lever", "pos": f"{-DOOR_T / 2:.4f} {py:.4f} {LEVER_Z:.4f}"})
    ET.SubElement(lv, "joint", {"name": "lever_joint", "type": "hinge", "axis": "-1 0 0", "limited": "true",
                                "range": f"0 {LEVER_MAX:.4f}", "stiffness": "0.25", "springref": "0", "damping": "0.01", "frictionloss": "0.01"})
    _cyl(lv, "lever_rose", 0.022, (0, 0, 0, -0.008, 0, 0), METAL, mass="0.02")
    _cyl(lv, "lever_stem", 0.011, (-0.008, 0, 0, -0.055, 0, 0), METAL, mass="0.02")
    _box(lv, "lever_arm", (0.011, LEVER_LEN / 2, 0.011), (-0.055, LEVER_LEN / 2 - 0.005, 0), METAL, mass="0.03", friction="1.2 0.005 0.0001")
    _box(lv, "lever_mark", (0.0015, 0.008, 0.008), (-0.067, LEVER_LEN - 0.012, 0), "1 0.45 0.05 1", contype="0", conaffinity="0", mass="0")
    _box(d, "keyhole", (0.0015, 0.006, 0.012), (-DOOR_T / 2 - 0.001, py, LEVER_Z - 0.06), "0.15 0.15 0.15 1", contype="0", conaffinity="0", mass="0")
    _prune_assets(root)
    DOOR_XML.parent.mkdir(parents=True, exist_ok=True)
    tree.write(DOOR_XML)
    return DOOR_XML


def cabinet_xml():
    """Scene + cabinet. Cabinet body origin: centre of its footprint on the table, front face at x = -CAB_D/2."""
    tree, root, wb = _scene_root()
    c = ET.SubElement(wb, "body", {"name": "cabinet", "pos": "-0.4 0 1.0"})
    fx, w2, d2, t = -CAB_D / 2, CAB_W / 2, CAB_D / 2, CAB_WALL
    _box(c, "cab_side_l", (d2, t / 2, CAB_H / 2), (0, w2 - t / 2, CAB_H / 2), WOOD_DARK)
    _box(c, "cab_side_r", (d2, t / 2, CAB_H / 2), (0, -w2 + t / 2, CAB_H / 2), WOOD_DARK)
    _box(c, "cab_back", (t / 2, w2, CAB_H / 2), (d2 - t / 2, 0, CAB_H / 2), WOOD_DARK)
    _box(c, "cab_top", (d2, w2, t / 2), (0, 0, CAB_H - t / 2), "0.18 0.17 0.17 1")
    _box(c, "cab_bottom", (d2, w2, t / 2), (0, 0, t / 2), WOOD_DARK)
    z0, z1 = CAB_MID
    for i, z in enumerate((z0, z1)):
        _box(c, f"cab_shelf{i}", (d2, w2 - t, t / 2), (0, 0, z), WOOD_DARK)
    # fixed drawers above and below the middle compartment: fronts with horizontal bar handles
    for i, (za, zb) in enumerate(((t, z0 - t / 2), (z1 + t / 2, CAB_H - t))):
        zc = (za + zb) / 2
        _box(c, f"drawer_front{i}", (0.009, w2 - t - 0.003, (zb - za) / 2 - 0.004), (fx + 0.009, 0, zc), WOOD_MID)
        _cyl(c, f"drawer_bar{i}", 0.006, (fx - 0.03, -0.06, zc, fx - 0.03, 0.06, zc), METAL)
        for s in (-1, 1):
            _cyl(c, f"drawer_post{i}{'lr'[s > 0]}", 0.005, (fx, 0.055 * s, zc, fx - 0.03, 0.055 * s, zc), METAL)
    _box(c, "cab_mid_back_mark", (0.002, 0.04, 0.03), (d2 - t - 0.002, 0, (z0 + z1) / 2), "0.85 0.8 0.65 1", contype="0", conaffinity="0")
    # middle door: hinged on its right edge (-y), bar handle near its left edge (+y)
    dw, dh = CAB_W - 2 * t - 0.004, (z1 - z0) - t - 0.004
    door = ET.SubElement(c, "body", {"name": "cab_door", "pos": f"{fx + CDOOR_T / 2:.4f} {-w2 + t + 0.002:.4f} {(z0 + z1) / 2:.4f}"})
    ET.SubElement(door, "joint", {"name": "cab_door_hinge", "type": "hinge", "axis": "0 0 1", "limited": "true",
                                  "range": f"0 {CDOOR_OPEN_MAX:.4f}", "damping": "0.15", "frictionloss": str(CATCH_FRICTION), "armature": "0.005"})
    _box(door, "cab_door_panel", (CDOOR_T / 2, dw / 2, dh / 2), (0, dw / 2, 0), WOOD_MID, mass="0.4", friction="1 0.005 0.0001")
    hy = dw - 0.035
    _cyl(door, "cab_door_bar", 0.0075, (-CDOOR_T / 2 - 0.035, hy, -0.05, -CDOOR_T / 2 - 0.035, hy, 0.05), METAL, mass="0.02", friction="1.2 0.005 0.0001")
    for s in (-1, 1):
        _cyl(door, f"cab_door_post{'lr'[s > 0]}", 0.005, (-CDOOR_T / 2, hy, 0.045 * s, -CDOOR_T / 2 - 0.035, hy, 0.045 * s), METAL, mass="0.005")
    _box(door, "cab_door_mark", (0.0015, 0.008, 0.008), (-CDOOR_T / 2 - 0.001, 0.02, dh / 2 - 0.02), "1 0.45 0.05 1", contype="0", conaffinity="0", mass="0")
    _prune_assets(root)
    CABINET_XML.parent.mkdir(parents=True, exist_ok=True)
    tree.write(CABINET_XML)
    return CABINET_XML


class _HingedDoorEnv(RigEnv):
    """Common part: one fixed body (frame / cabinet) placed per layout, one door hinge, opening angle metrics."""
    SIDE_LABEL = SIDE_LABEL
    BODY = HINGE = DOOR_BODY = HANDLE_BODY = None
    GOAL = 0.0
    SPAWN_X = SPAWN_Y = (0.0, 0.0)

    def __init__(self, xml, render=True, img_size=IMG):
        super().__init__(xml, render, img_size)
        m = self.model
        self.base = m.body(self.BODY).id
        self.base_pos0 = m.body_pos[self.base].copy()
        self.door, self.handle = m.body(self.DOOR_BODY).id, m.body(self.HANDLE_BODY).id
        self.hinge = m.joint(self.HINGE).id
        self.hinge_qadr, self.hinge_dof = m.jnt_qposadr[self.hinge], m.jnt_dofadr[self.hinge]
        self.angle_max = 0.0

    def sample_layout(self, seed):
        rng = np.random.default_rng(int(seed))
        return {"table_dh": float(rng.uniform(*TABLE_DH)), "xy": [float(rng.uniform(*self.SPAWN_X)), float(rng.uniform(*self.SPAWN_Y))]}

    def _place_objects(self, lay):
        x, y = lay["xy"]
        self.model.body_pos[self.base] = [FRAME_ORIGIN[0] + x, FRAME_ORIGIN[1] + y, FRAME_ORIGIN[2] + self.table_top_z()]
        self.data.qpos[self.hinge_qadr] = 0.0

    def reset(self, seed=0, side=SIDE_LABEL, layout=None):
        self.side = SIDE_LABEL
        lay = layout or self.sample_layout(seed)
        self.object_init = (lay["xy"][0], lay["xy"][1], lay["table_dh"])
        self.angle_max = 0.0
        self._reset_extra()
        return self._reset_rig(lay)

    def _reset_extra(self):
        pass

    def opening(self):
        """Door opening angle (rad, 0 = closed, positive = swung toward the robot)."""
        return float(self.data.qpos[self.hinge_qadr])

    def _on_step(self):
        self.angle_max = max(self.angle_max, self.opening())

    def object_pos(self):
        """Handle position in the task frame."""
        return self.data.xpos[self.handle] - FRAME_ORIGIN

    def success(self):
        return bool(self.opening() >= self.GOAL)

    def door_status(self):
        return {"door_angle_deg": round(math.degrees(self.opening()), 1), "door_angle_max_deg": round(math.degrees(self.angle_max), 1),
                "handle_touched_left": self.hand_body_contact(self.handle, sides=("left",)),
                "handle_touched_right": self.hand_body_contact(self.handle, sides=("right",)),
                "door_touched_left": self.hand_body_contact(self.door, sides=("left",)),
                "door_touched_right": self.hand_body_contact(self.door, sides=("right",)), "opened": self.success()}

    def metrics(self):
        return {"object_pos": self.object_pos().round(4).tolist(), **self.door_status(), "success": self.success(), "steps": self.step_count}

    def _touch_text(self, s):
        return (f"handle touched by left hand={s['handle_touched_left']} right hand={s['handle_touched_right']}; "
                f"door touched by left hand={s['door_touched_left']} right hand={s['door_touched_right']}")


class DoorEnv(_HingedDoorEnv):
    INSTRUCTION = DOOR_INSTRUCTION
    BODY, HINGE, DOOR_BODY, HANDLE_BODY = "door_frame", "door_hinge", "door", "lever"
    GOAL = DOOR_GOAL
    SPAWN_X, SPAWN_Y = DOOR_SPAWN_X, DOOR_SPAWN_Y

    def __init__(self, render=True, img_size=IMG):
        super().__init__(door_xml(), render, img_size)
        m = self.model
        self.lever_qadr = m.jnt_qposadr[m.joint("lever_joint").id]
        self.latched = True

    def _place_objects(self, lay):
        super()._place_objects(lay)
        self.data.qpos[self.lever_qadr] = 0.0
        self._set_latch(True)

    def _reset_extra(self):
        self.latched = True

    def lever(self):
        return float(self.data.qpos[self.lever_qadr])

    def _set_latch(self, latched):
        self.latched = latched
        self.model.jnt_range[self.hinge, 1] = 0.002 if latched else DOOR_OPEN_MAX

    def _on_step(self):
        super()._on_step()
        if self.latched and self.lever() >= LEVER_UNLATCH:
            self._set_latch(False)
        elif not self.latched and self.opening() < 0.01 and self.lever() < 0.5 * LEVER_UNLATCH:
            self._set_latch(True)                       # door back in the frame with the lever up: the latch snaps in

    def door_status(self):
        return {**super().door_status(), "lever_down_deg": round(math.degrees(self.lever()), 1), "latched": self.latched}

    def state_text(self, state=None, approver_msgs=()):
        s = self.door_status()
        status = "OPENED" if s["opened"] else f"{max(0.0, 45.0 - s['door_angle_deg']):.0f} degrees still to go"
        return super().state_text(state, approver_msgs) + (
            f"\nstate[door]: door opened {s['door_angle_deg']:.0f} degrees toward you (goal 45, most so far {s['door_angle_max_deg']:.0f}); "
            f"lever pressed down {s['lever_down_deg']:.0f} degrees (releases the latch from {math.degrees(LEVER_UNLATCH):.0f}); "
            f"{'LATCHED' if s['latched'] else 'unlatched'}; {self._touch_text(s)}; {status}.")


class CabinetEnv(_HingedDoorEnv):
    INSTRUCTION = CABINET_INSTRUCTION
    BODY, HINGE, DOOR_BODY, HANDLE_BODY = "cabinet", "cab_door_hinge", "cab_door", "cab_door"
    GOAL = CDOOR_GOAL
    SPAWN_X, SPAWN_Y = CAB_SPAWN_X, CAB_SPAWN_Y

    def __init__(self, render=True, img_size=IMG):
        super().__init__(cabinet_xml(), render, img_size)

    def object_pos(self):
        """Bar handle centre in the task frame."""
        g = self.model.geom("cab_door_bar").id
        return self.data.geom_xpos[g] - FRAME_ORIGIN

    def _on_step(self):
        super()._on_step()
        self.model.dof_frictionloss[self.hinge_dof] = CATCH_FRICTION if self.opening() < CATCH_ANGLE else FREE_FRICTION

    def door_status(self):
        s = super().door_status()
        bar = {self.model.geom(n).id for n in ("cab_door_bar", "cab_door_postl", "cab_door_postr")}
        d = self.data
        for side in ("left", "right"):
            hand = self.hand_geoms[side]
            s[f"handle_touched_{side}"] = any((c.geom1 in bar and c.geom2 in hand) or (c.geom2 in bar and c.geom1 in hand) for c in d.contact[:d.ncon])
        return s

    def state_text(self, state=None, approver_msgs=()):
        s = self.door_status()
        status = "OPENED" if s["opened"] else f"{max(0.0, 60.0 - s['door_angle_deg']):.0f} degrees still to go"
        return super().state_text(state, approver_msgs) + (
            f"\nstate[cabinet]: middle door opened {s['door_angle_deg']:.0f} degrees toward you (goal 60, most so far "
            f"{s['door_angle_max_deg']:.0f}); {'held by the magnetic catch' if s['door_angle_deg'] < math.degrees(CATCH_ANGLE) else 'free of the catch'}; "
            f"{self._touch_text(s)}; {status}.")
