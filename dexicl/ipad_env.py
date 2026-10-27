"""Unlock-tablet task on the DexJoCo-X bimanual Panda + Sharpa Wave scene (benchmark7_v3_bimanual_unlock_ipad).

A tablet leans on a stand on the table; its screen shows a phone-style keypad of ten digit discs. DexJoCo's task: lift the
tablet off the stand with the left hand and press 1, 2, 3 in order with the right hand's fingertips; the screen unlocks
after the third correct press and a wrong digit fails the episode for good. Two rule variants (DEXICL_IPAD_RULE):
  free     (default) presses count from the fingertips of either hand, but only while the tablet is off its stand, and the
           instruction names no hand (which hand holds and which presses is the agent's choice);
  dexjoco  DexJoCo's rule: right-hand fingertips only, lifting is not checked, DexJoCo's instruction text.
Same rig, task frame, executor, cameras and observation text as the microwave task (dexicl.mw_env.RigEnv); see docs/IPAD.md.
"""
import os
import xml.etree.ElementTree as ET
import numpy as np

from . import actions as A
from .mw_env import (RigEnv, XML_DIR, ROOT, FRAME_ORIGIN, TABLE_DH, IMG, FINGERS, patch_rig, composite,
                     CONTROL_DT, SUBSTEPS, FINGER_PER_STEP, PHYSICS_DT, eef_to_pose, pose_to_eef)   # re-exported like pick_env

TASK_XML = XML_DIR / "benchmark7_v3_bimanual_unlock_ipad_sharpa_wave.xml"
PATCHED_XML = ROOT / "data" / "dexjoco" / "ipad_sharpa_patched.xml"
RULE = os.environ.get("DEXICL_IPAD_RULE", "free")
assert RULE in ("free", "dexjoco"), RULE
SEQUENCE = (1, 2, 3)
# DexJoCo samples the stand's world xy in [-0.35, 0.05] x [-0.30, 0.10] (task-frame x 0.70-1.10). The tablet's centre sits
# over the stand, 15 cm above it (the ipad_body origin is the midpoint of one short edge, 20 cm from the centre). With the
# stand at the near end of DexJoCo's range the digits are already 0.9 m from the right arm base, at the limit of the Panda
# IK's reach, so the stand is sampled 8 cm nearer than DexJoCo's nearest position (task x 0.62-0.74), near the centre line.
STAND_XY = (np.array([-0.43, -0.10]), np.array([-0.31, 0.06]))   # world xy (low, high), like mw_env.HOT_DOG_XY
TOUCH_RADIUS_SCALE = 1.15      # DexJoCo: a fingertip on the screen panel within 1.15 button radii of a digit counts as that digit
LIFT_MIN = 0.02                # m above its rest height (and no stand contact) for the tablet to count as "off the stand"
INSTRUCTION_FREE = ("Unlock the tablet. Lift it off its stand and hold it in the air, then press the digits 1, 2 and 3 on its "
                    "screen in that order with a fingertip. Presses only register while the tablet is off the stand, the "
                    "fingertip must lift off the screen between presses, and pressing a wrong digit locks the tablet for good.")
INSTRUCTION_DEXJOCO = ("First lift the tablet off its stand with the left hand, orient and hold it steadily, then use the "
                       "right hand to press 1, 2, then 3 while maintaining the left-hand grasp.")
SIDE_LABEL = "bimanual"


def sample_layout(seed):
    """Table height and stand position, drawn like DexJoCo's reset (np.random seeded with the scene seed)."""
    np.random.seed(int(seed))
    dh = float(np.random.uniform(*TABLE_DH))
    xy = np.random.uniform(STAND_XY[0], STAND_XY[1])
    return {"table_dh": dh, "stand_xy": [float(xy[0]), float(xy[1])]}


def patched_xml():
    """DexJoCo unlock-iPad XML with the shared rig patches (position actuators, grasp sites, in-hand cameras). Cached under data/."""
    tree = ET.parse(TASK_XML); root = tree.getroot()
    patch_rig(root)
    PATCHED_XML.parent.mkdir(parents=True, exist_ok=True)
    tree.write(PATCHED_XML)
    return PATCHED_XML


class IpadEnv(RigEnv):
    SIDE_LABEL = SIDE_LABEL
    INSTRUCTION = INSTRUCTION_DEXJOCO if RULE == "dexjoco" else INSTRUCTION_FREE

    def __init__(self, render=True, img_size=IMG):
        super().__init__(patched_xml(), render, img_size)
        m = self.model
        self.ipad = m.body("ipad_body").id
        self.ipad_qadr = m.jnt_qposadr[m.joint("ipad_freejoint").id]
        self.stand = m.body("ipad_stand").id
        self.ipad_pos0, self.ipad_quat0 = m.body_pos[self.ipad].copy(), m.body_quat[self.ipad].copy()
        self.stand_pos0 = m.body_pos[self.stand].copy()
        self.ipad_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.ipad and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.panel_geoms = {m.geom(n).id for n in ("ipad_collision_ll", "ipad_collision_lr", "ipad_collision_ul", "ipad_collision_ur")}
        self.stand_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.stand and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.screen_geom = m.geom("ipad_screen").id
        self.buttons = {}                                   # button geom id -> digit
        for g in range(m.ngeom):
            n = m.geom(g).name
            if n.startswith("btn") and n.endswith("_cyl"):
                self.buttons[g] = int(n[3:-4])
        assert sorted(self.buttons.values()) == list(range(10)), self.buttons
        mats = {m.material(i).name: i for i in range(m.nmat)}
        self.mat_digit = {d: mats[f"mat_digit_{d}"] for d in range(10)}
        self.mat_digit_light = {d: mats.get(f"mat_digit_{d}_light", -1) for d in range(10)}
        self.mat_screen_unlocked = mats.get("mat_screen_unlocked", -1)
        self.screen_mat0 = int(m.geom_matid[self.screen_geom])
        self.press_sides = ("right",) if RULE == "dexjoco" else tuple(A.SIDES)
        self.tip_geoms = {g for s in self.press_sides for f in FINGERS for g in self.fingertip_geoms[s][f]}
        self.ipad_z_rest = None
        self._reset_unlock()

    # ---------------- reset ----------------
    def _reset_unlock(self):
        self.unlock_index = 0
        self.failed = ""
        self.pressed_last = set()
        self.release_required = False
        self.pressed_digits = []
        self.unlocked = False
        self.unlocked_step = None
        self.lift_max = 0.0
        self.last_ok_digit = None
        self._pressed_acc, self._pressed_vis, self._sub = set(), set(), 0
        m = self.model
        for g, d in self.buttons.items():
            m.geom_matid[g] = self.mat_digit[d]
            m.geom_rgba[g] = [1.0, 1.0, 1.0, 1.0]
        m.geom_matid[self.screen_geom] = self.screen_mat0

    def _place_objects(self, lay):
        m, d = self.model, self.data
        dxy = np.asarray(lay["stand_xy"]) - self.stand_pos0[:2]
        m.body_pos[self.stand] = [self.stand_pos0[0] + dxy[0], self.stand_pos0[1] + dxy[1], self.stand_pos0[2] + lay["table_dh"]]
        a = self.ipad_qadr
        d.qpos[a:a + 3] = [self.ipad_pos0[0] + dxy[0], self.ipad_pos0[1] + dxy[1], self.ipad_pos0[2] + lay["table_dh"]]
        d.qpos[a + 3:a + 7] = self.ipad_quat0

    def reset(self, seed=0, side=SIDE_LABEL, layout=None):
        self.side = SIDE_LABEL
        lay = layout or sample_layout(seed)
        self.object_init = (lay["stand_xy"][0], lay["stand_xy"][1], lay["table_dh"])
        self.ipad_z_rest = None
        self._reset_unlock()
        obs = self._reset_rig(lay)                          # settles the tablet on its stand
        self.ipad_z_rest = float(self.data.geom_xpos[self.screen_geom, 2])
        obs = self.observe()                                # observation text with the rest height known
        return obs

    # ---------------- tablet state ----------------
    def on_stand(self):
        d = self.data
        return any(((c.geom1 in self.ipad_geoms and c.geom2 in self.stand_geoms) or (c.geom2 in self.ipad_geoms and c.geom1 in self.stand_geoms))
                   for c in d.contact[:d.ncon])

    def lift(self):
        """Tablet centre height above its settled rest height on the stand (m). The centre is the screen geom's position: the
        ipad_body origin is the midpoint of a short edge, which would make the reading depend on the tablet's roll."""
        return 0.0 if self.ipad_z_rest is None else float(self.data.geom_xpos[self.screen_geom, 2] - self.ipad_z_rest)

    def lifted(self):
        return self.lift() >= LIFT_MIN and not self.on_stand()

    def hand_ipad_contact(self, side):
        return self.hand_body_contact(self.ipad, sides=(side,))

    # ---------------- unlock logic (DexJoCo's rising-edge rule, run every physics step) ----------------
    def _pressed_buttons(self):
        """Button geoms touched by an allowed fingertip right now: directly, or through the screen panel within
        TOUCH_RADIUS_SCALE button radii of a password digit (DexJoCo's touch trigger)."""
        d, m = self.data, self.model
        pressed = set()
        normal = d.geom_xmat[self.screen_geom].reshape(3, 3)[:, 2]
        screen_c = d.geom_xpos[self.screen_geom]
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.tip_geoms:
                other = g2
            elif g2 in self.tip_geoms:
                other = g1
            else:
                continue
            if other in self.buttons:
                pressed.add(other)
            elif other in self.panel_geoms:
                if float(np.dot(np.asarray(c.pos) - screen_c, normal)) < -0.005:
                    continue                                # contact on the back or an edge of the slab, not on the screen face
                best, best_d = None, float("inf")
                for g, digit in self.buttons.items():
                    if digit not in SEQUENCE:
                        continue
                    off = np.asarray(c.pos) - d.geom_xpos[g]
                    tang = float(np.linalg.norm(off - np.dot(off, normal) * normal))
                    if tang <= float(m.geom_size[g, 0]) * TOUCH_RADIUS_SCALE and tang < best_d:
                        best, best_d = g, tang
                if best is not None:
                    pressed.add(best)
        return pressed

    def _on_substep(self):
        """Called after every 2 ms physics step. Contacts are accumulated over one IK sub-frame (SUBSTEPS steps = 0.05 s) and the
        press state machine runs once per sub-frame, DexJoCo's 20 Hz sampling rate, so a one-step contact flicker cannot count
        as a release or a new press."""
        if self.unlocked or self.failed:
            return
        pressed = self._pressed_buttons()
        if pressed != self._pressed_vis:                    # light up touched buttons (DexJoCo's visual feedback)
            m = self.model
            for g, dgt in self.buttons.items():
                light = self.mat_digit_light[dgt]
                m.geom_matid[g] = light if (g in pressed and light >= 0) else self.mat_digit[dgt]
            self._pressed_vis = pressed
        self._pressed_acc |= pressed
        self._sub += 1
        if self._sub < SUBSTEPS:
            return
        pressed, self._pressed_acc, self._sub = self._pressed_acc, set(), 0
        if self.release_required:                           # after a correct press the finger must leave the screen first
            if pressed:
                self.pressed_last = pressed
                return
            self.release_required = False
        new = pressed - self.pressed_last
        self.pressed_last = pressed
        for g in sorted(new):
            digit = self.buttons[g]
            if RULE == "free" and not self.lifted():
                continue                                    # presses only count with the tablet off its stand
            expected = SEQUENCE[self.unlock_index]
            if digit == self.last_ok_digit and digit != expected:
                continue                                    # DexJoCo's benchmark guard: re-pressing the digit just accepted is ignored
            self.pressed_digits.append(digit)
            if digit == expected:
                self.unlock_index += 1
                self.release_required = True
                self.last_ok_digit = digit
                if self.unlock_index >= len(SEQUENCE):
                    self.unlocked = True
                    self.unlocked_step = self.step_count
                    self._show_unlocked()
                    return
            else:
                self.failed = f"wrong digit: expected {expected}, got {digit}"
                self.unlock_index = 0
                return

    def _show_unlocked(self):
        m = self.model
        if self.mat_screen_unlocked >= 0:
            m.geom_matid[self.screen_geom] = self.mat_screen_unlocked
        for g in self.buttons:
            m.geom_matid[g] = -1
            m.geom_rgba[g] = [0.0, 0.0, 0.0, 0.0]

    # ---------------- scoring ----------------
    def object_pos(self):
        """Tablet centre (screen geom) in the task frame."""
        return self.data.geom_xpos[self.screen_geom] - FRAME_ORIGIN

    def _on_step(self):
        self.lift_max = max(self.lift_max, self.lift())

    def tablet_status(self):
        return {"lift_cm": round(100.0 * self.lift(), 1), "on_stand": self.on_stand(),
                "held_left": self.hand_ipad_contact("left"), "held_right": self.hand_ipad_contact("right"),
                "pressed": list(self.pressed_digits), "next_digit": None if self.unlocked else SEQUENCE[self.unlock_index],
                "unlocked": self.unlocked, "failed": self.failed}

    def success(self):
        return bool(self.unlocked and not self.failed)

    def metrics(self):
        return {"object_pos": self.object_pos().round(4).tolist(), **self.tablet_status(), "lift_max": round(self.lift_max, 4),
                "unlocked_step": self.unlocked_step, "success": self.success(), "steps": self.step_count, "rule": RULE}

    def state_text(self, state=None, approver_msgs=()):
        t = self.tablet_status()
        where = f"{t['lift_cm']:.1f} cm above its rest height, " + ("OFF the stand" if not t["on_stand"] else "resting on its stand")
        touch = f"touched by left hand={t['held_left']} right hand={t['held_right']}"
        digits = "digits registered so far: " + (", ".join(map(str, t["pressed"])) if t["pressed"] else "none")
        status = ("screen UNLOCKED" if t["unlocked"] else f"tablet LOCKED FOR GOOD ({t['failed']})" if t["failed"]
                  else f"next digit to press: {t['next_digit']}")
        return super().state_text(state, approver_msgs) + f"\nstate[tablet]: {where}; {touch}; {digits}; {status}."
