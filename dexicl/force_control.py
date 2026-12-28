"""Fingertip force tracking for the Sharpa Wave hand on its soft joint position actuators.

The scheme of CARD (Dai et al., "Contact-Anchored Retargeting for Dexterous Manipulation", arXiv:2610.36539, Sec. 3.4):
an integral-dominant admittance loop on each fingertip's force error drives a scalar curl k_f in [0, 1] that closes the
finger along a fixed flexion synergy, on top of the commanded joint targets, and a Jacobian-transpose feedforward torque
is added while the fingertip is in contact:

    e_f      = F_des_f - lowpass_10Hz(F_meas_f)                      (fingertip normal force, N)
    kI_f    += clip(K_I * e_f, +-CURL_RATE_MAX) * dt ;  k_f = clip(kI_f + K_P * e_f, 0, 1)
    q_cmd    = q_target + sum_f k_f * CURL_MAX * psi_f               (psi_f: the finger's flexion joints)
    tau      = Kp (q_cmd - q) - Kd qd + K_FF * J_f^T (F_des_f d_f)   (d_f: contact normal, from the fingertip into the object)

The actuators here are MuJoCo position actuators (tau = kp (ctrl - q) - kd qd), so the feedforward torque is applied
exactly as a control offset tau_ff / kp. Runs at 100 Hz inside the 20 Hz control tick. The structure, K_FF and the 10 Hz
filter follow the paper. The gains and ranges do not: the paper squeezes at most 0.10 rad beyond a retargeted posture
that is already at the contact, on a stiffer hand; here the joint gains are low (3-13 N m/rad) and the tool is also used
to close an open hand, so the curl spans CURL_MAX = 1.6 rad, the integral gain is 0.1 rad per newton-second (set for the
roughly 50-100 N/rad that this hand's fingertip gives per radian of commanded flexion), and a finger with a force target
and no contact yet closes at APPROACH_RATE until it touches something or its curl reaches 1. A fingertip that loses its
contact afterwards holds its posture (the paper freezes the integrator on loss too); set the target again to re-approach.

Deterministic and state-carrying: the robot server and the replay (dexicl.trial_viewer) run the same Tracker through
step_tick with the same targets, so a logged trial replays exactly.
"""
import math

import mujoco
import numpy as np

from . import actions as A

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
JOINTS = {"thumb": range(0, 5), "index": range(5, 9), "middle": range(9, 13), "ring": range(13, 17), "pinky": range(17, 22)}
FLEXION = {"thumb": (0, 2, 4), "index": (5, 7, 8), "middle": (9, 11, 12), "ring": (13, 15, 16), "pinky": (18, 20, 21)}   # indices in A.HAND_JOINTS
RATE_HZ = 100.0
FILTER_HZ = 10.0
CURL_MAX = 1.6            # rad of extra flexion per flexion joint at curl = 1 (joint limits still apply): enough to close an open hand
K_I = 0.1 / CURL_MAX      # curl per (N s): 0.1 rad of flexion per newton-second of force error
K_P = 0.005 / CURL_MAX    # curl per N
K_FF = 0.3
CURL_RATE_MAX = 2.0 / CURL_MAX        # curl per s while in contact (2 rad/s)
APPROACH_RATE = 0.8 / CURL_MAX        # curl per s while the fingertip touches nothing (0.8 rad/s)
TAU_FF_MAX = 0.5          # N m, per joint
FORCE_MAX = 20.0          # N, per finger
CONTACT_ON = 0.05         # N


class Tracker:
    def __init__(self, env):
        self.env = env
        m = env.model
        self.kp = {s: m.actuator_gainprm[env.hand_act[s], 0].copy() for s in A.SIDES}
        self.dofs = {s: np.array([m.jnt_dofadr[j] for j in env.hand_jnt[s]]) for s in A.SIDES}
        self.lo = np.array([A.HAND_JOINT_RANGE[j][0] for j in A.HAND_JOINTS]); self.hi = np.array([A.HAND_JOINT_RANGE[j][1] for j in A.HAND_JOINTS])
        self.psi = {}
        for f in FINGERS:
            v = np.zeros(22); v[list(FLEXION[f])] = 1.0
            self.psi[f] = v
        self.alpha = (1.0 / RATE_HZ) / (1.0 / (2 * math.pi * FILTER_HZ) + 1.0 / RATE_HZ)
        self.reset()

    def reset(self):
        self.target = {s: {} for s in A.SIDES}                              # side -> finger -> desired normal force (N)
        self.kI = {s: {f: 0.0 for f in FINGERS} for s in A.SIDES}
        self.curl = {s: {f: 0.0 for f in FINGERS} for s in A.SIDES}
        self.f_filt = {s: {f: 0.0 for f in FINGERS} for s in A.SIDES}
        self.touched = {s: {f: False for f in FINGERS} for s in A.SIDES}    # the fingertip has met something since its target was set

    def set_targets(self, targets):
        """targets: {side: {finger: newtons}}; a missing side or finger (or 0) releases that finger's force loop."""
        for s in A.SIDES:
            new = {f: min(float(v), FORCE_MAX) for f, v in (targets or {}).get(s, {}).items() if f in FINGERS and v is not None and float(v) > 0}
            for f in FINGERS:
                if f not in new and f in self.target[s]:                    # released: the finger goes back to its commanded posture
                    self.kI[s][f] = self.curl[s][f] = 0.0
                if f not in new or f not in self.target[s]:                 # released or newly set: it has to find contact again
                    self.touched[s][f] = False
            self.target[s] = new

    def active(self):
        return any(self.target[s] for s in A.SIDES)

    def targets(self):
        return {s: dict(self.target[s]) for s in A.SIDES if self.target[s]}

    def status(self, side):
        return {f: {"target_N": round(self.target[side][f], 2), "measured_N": round(self.f_filt[side][f], 2), "curl": round(self.curl[side][f], 3),
                    "contact": "none yet" if not self.touched[side][f] else "yes" if self.f_filt[side][f] >= CONTACT_ON else "lost"}
                for f in self.target[side]}

    def _contact(self, side, finger):
        """Strongest external contact on the fingertip: (normal force, point, unit direction from the fingertip into the other body)."""
        e, m, d = self.env, self.env.model, self.env.data
        gs = e.fingertip_geoms[side][finger]; own = e.hand_geoms[side]
        best, f6 = None, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            a_tip, b_tip = c.geom1 in gs, c.geom2 in gs
            if not (a_tip or b_tip) or (c.geom1 in own and c.geom2 in own):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fn = abs(float(f6[0]))
            if best is None or fn > best[0]:
                n = np.array(c.frame[:3])                                   # points from geom1 to geom2
                best = (fn, np.array(c.pos), n if a_tip else -n, int(m.geom_bodyid[c.geom1 if a_tip else c.geom2]))
        return best

    def update(self, dt):
        """One 100 Hz step: returns {side: (22,) control offsets} for the hands (zeros where no force target is set)."""
        e, m, d = self.env, self.env.model, self.env.data
        out = {}
        jacp = np.zeros((3, m.nv))
        for s in A.SIDES:
            off = np.zeros(22)
            if self.target[s]:
                meas = e.fingertip_forces(s)
                for f, F in self.target[s].items():
                    self.f_filt[s][f] += self.alpha * (meas[f] - self.f_filt[s][f])
                    err = F - self.f_filt[s][f]
                    if meas[f] >= CONTACT_ON or self.f_filt[s][f] >= CONTACT_ON:
                        step = min(CURL_RATE_MAX, max(-CURL_RATE_MAX, K_I * err)); self.touched[s][f] = True
                    elif self.touched[s][f]:                                # contact lost after it was made: hold the finger where it is
                        step = 0.0; err = 0.0                               # (closing on would chase the object out of the hand)
                    else:                                                   # has touched nothing yet: close at a fixed, gentle rate
                        step = APPROACH_RATE
                    self.kI[s][f] = min(1.0, max(0.0, self.kI[s][f] + step * dt))
                    self.curl[s][f] = min(1.0, max(0.0, self.kI[s][f] + K_P * err))
                    off += self.curl[s][f] * CURL_MAX * self.psi[f]
                    if meas[f] >= CONTACT_ON:                               # feedforward only on confirmed contact
                        c = self._contact(s, f)
                        if c is not None:
                            mujoco.mj_jac(m, d, jacp, None, c[1], c[3])
                            idx = list(JOINTS[f])
                            tau = K_FF * jacp[:, self.dofs[s][idx]].T @ (F * c[2])
                            off[idx] += np.clip(tau, -TAU_FF_MAX, TAU_FF_MAX) / self.kp[s][idx]
            out[s] = off
        return out


def step_tick(env, a0, a1, substeps, tracker=None):
    """One control tick toward joint targets a1 (as dexicl.robot_server.step_targets with n = 1), with the force tracker's
    hand offsets refreshed at 100 Hz. Without a tracker, or with no force target set, it is step_targets exactly."""
    d = env.data
    every = max(1, int(round(1.0 / RATE_HZ / env.model.opt.timestep)))
    use = tracker is not None and tracker.active()
    off = None
    for k in range(substeps):
        if use and k % every == 0:
            off = tracker.update(every * env.model.opt.timestep)
        for s in A.SIDES:
            d.ctrl[env.arm_act[s]] = a1[s]["arm"]
            d.ctrl[env.hand_act[s]] = a1[s]["hand"] if off is None else np.clip(a1[s]["hand"] + off[s], tracker.lo, tracker.hi)
        mujoco.mj_step(env.model, d)
        env._on_substep()
    for s in A.SIDES:
        env.q_cmd[s] = a1[s]["arm"]
