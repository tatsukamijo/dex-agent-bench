"""Fingertip force tracking for the Sharpa Wave hand on the Isaac backend (numpy only; no simulator in this file).

The scheme of CARD (Dai et al., "Contact-Anchored Retargeting for Dexterous Manipulation", arXiv:2610.36539, Sec. 3.4,
Eq. 4 and Fig. 5), as dexicl/force_control.py has it for MuJoCo: per finger, an integral-dominant admittance loop on the
fingertip's normal-force error closes the finger along a fixed flexion synergy, on top of the commanded joint targets,
and a Jacobian-transpose feedforward torque is added while the fingertip is in contact:

    e_f     = F_des_f - lowpass(F_meas_f)                               (fingertip normal force, N)
    c_f    += clip(K_I * e_f, +-CURL_RATE) * dt ;  curl_f = clip(c_f + K_P * e_f, 0, CURL_MAX)      (rad)
    q_cmd   = q_target + sum_f curl_f * psi_f                           (psi_f: 1 on the finger's flexion joints)
    tau     = Kp (q_cmd - q) - Kd qd + K_FF * J_f^T (F_des_f d_f)       (d_f: unit vector from the fingertip into the object)

A finger without a force target is not touched: its joints track their position targets exactly as without this file.
What differs from the paper, where the loop only trims a retargeted posture that is already at the contact (a small
curl range): here the agent also uses it to close a finger onto something, so the curl spans CURL_MAX, and a finger with
a force target and no contact yet closes at APPROACH until it touches something or runs out of curl. A fingertip that
loses its contact afterwards holds its posture; setting the target again makes it approach again. The gains were set
from measurements on this hand in the simulator (the server's `forcetest`), not taken from the paper.
"""
import math

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
JOINTS = {"thumb": range(0, 5), "index": range(5, 9), "middle": range(9, 13), "ring": range(13, 17), "pinky": range(17, 22)}
FLEXION = {"thumb": (0, 2, 4), "index": (5, 7, 8), "middle": (9, 11, 12), "ring": (13, 15, 16), "pinky": (18, 20, 21)}   # in HAND_JOINTS order
N_HAND = 22

PARAMS = {
    "filter_hz": 10.0,      # low-pass on the measured force
    "curl_max": 1.6,        # rad of extra flexion per flexion joint (the joint limits still apply)
    "k_i": 0.2,             # rad of curl per newton-second of force error
    "k_p": 0.005,           # rad of curl per newton of force error
    "k_ff": 0.3,            # share of the wanted force applied directly as joint torque
    "curl_rate": 2.0,       # rad/s: fastest curl change while in contact
    "approach": 0.8,        # rad/s: closing rate while the fingertip touches nothing
    "tau_ff_max": 0.15,     # N m: largest feedforward joint torque (the whole vector is scaled down to it)
    "force_max": 5.0,       # N: largest force target per finger
    "contact_on": 0.05,     # N: a fingertip reading at least this is in contact
    "contact_settle": 0.15, # s of unbroken contact before a loss of contact means "hold" (a first touch can bounce)
}


class Tracker:
    """One hand. `update` once per physics step with the five measured fingertip normal forces."""

    def __init__(self, lower, upper, params=None):
        self.lo, self.hi = np.asarray(lower, float), np.asarray(upper, float)
        self.p = dict(PARAMS); self.p.update(params or {})
        self.psi = {}
        for f in FINGERS:
            v = np.zeros(N_HAND); v[list(FLEXION[f])] = 1.0
            self.psi[f] = v
        self.reset()

    def reset(self):
        self.target = {}                                      # finger -> wanted normal force (N)
        self.c = {f: 0.0 for f in FINGERS}                    # integrator (rad)
        self.curl = {f: 0.0 for f in FINGERS}                 # applied curl (rad)
        self.filt = {f: 0.0 for f in FINGERS}
        self.touched = {f: False for f in FINGERS}            # the fingertip has settled on something since its target was set
        self.tc = {f: 0.0 for f in FINGERS}                   # seconds of unbroken contact

    def set_targets(self, forces):
        """forces: {finger: newtons}; a finger that is missing, None or 0 is released (back to its position target)."""
        new = {f: min(float(v), self.p["force_max"]) for f, v in (forces or {}).items() if f in FINGERS and v is not None and float(v) > 0}
        for f in FINGERS:
            if f not in new and f in self.target:
                self.c[f] = self.curl[f] = 0.0
            if f not in new or f not in self.target:
                self.filt[f] = 0.0                            # a new target starts from a fresh reading
            if self.filt[f] < self.p["contact_on"]:           # not in contact now: a (re)set target approaches again
                self.touched[f] = False; self.tc[f] = 0.0
        self.target = new

    def active(self):
        return bool(self.target)

    def status(self):
        on = self.p["contact_on"]
        return {f: {"target_N": round(self.target[f], 2), "measured_N": round(self.filt[f], 2), "curl_rad": round(self.curl[f], 3),
                    "contact": "yes" if self.filt[f] >= on else "lost" if self.touched[f] else "none yet"} for f in self.target}

    def update(self, dt, measured):
        """One step of `dt` seconds. measured: the five fingertip normal forces (N). Returns the (22,) joint offsets (rad)."""
        p, off = self.p, np.zeros(N_HAND)
        if not self.target:
            return off
        alpha = dt / (1.0 / (2 * math.pi * p["filter_hz"]) + dt)
        for i, f in enumerate(FINGERS):
            if f not in self.target:
                continue
            m = max(0.0, float(measured[i]))
            self.filt[f] += alpha * (m - self.filt[f])
            err = self.target[f] - self.filt[f]
            if m >= p["contact_on"] or self.filt[f] >= p["contact_on"]:
                step = min(p["curl_rate"], max(-p["curl_rate"], p["k_i"] * err))
                self.tc[f] += dt; self.touched[f] = self.touched[f] or self.tc[f] >= p["contact_settle"]
            elif self.touched[f]:                             # contact lost after it was made: hold (closing on would chase the object away)
                step, err = 0.0, 0.0
            else:                                             # nothing touched yet, or only a bounce: keep closing
                step = p["approach"]; self.tc[f] = 0.0
            self.c[f] = min(p["curl_max"], max(0.0, self.c[f] + step * dt))
            self.curl[f] = min(p["curl_max"], max(0.0, self.c[f] + p["k_p"] * err))
            off += self.curl[f] * self.psi[f]
        return off

    def in_contact(self, f):
        return f in self.target and self.filt[f] >= self.p["contact_on"]

    def feedforward(self, jac, into):
        """Joint torques (22,) for the fingers that have a force target and are in contact. jac: {finger: (3, 22)
        Jacobian of its fingertip point}; into: {finger: unit vector from the fingertip into the object}, same frame."""
        tau = np.zeros(N_HAND)
        for f in FINGERS:
            if not self.in_contact(f) or f not in jac or f not in into:
                continue
            idx = list(JOINTS[f])
            tau[idx] += self.p["k_ff"] * np.asarray(jac[f], float)[:, idx].T @ (self.target[f] * np.asarray(into[f], float))
        peak = float(np.max(np.abs(tau)))
        return tau if peak <= self.p["tau_ff_max"] else tau * (self.p["tau_ff_max"] / peak)
