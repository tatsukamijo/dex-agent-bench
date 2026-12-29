"""Fingertip positions <-> the 22 Sharpa finger joints, on the hand's URDF (dex_retargeting).

Positions are metres in the hand_C_MC frame, thumb to pinky; joints are in actions.HAND_JOINTS order.
"""
import os
from pathlib import Path

import numpy as np

from . import actions as A

URDF_ROOT = Path(os.environ.get("SHARPA_URDF_ROOT", "/scratch/tk3817/sim/sharpa-urdf-usd-xml/wave_01"))
OPENPOSE_TIP = (4, 8, 12, 16, 20)   # thumb .. pinky tips in the 21-point hand layout the solver takes


class FingertipIK:
    def __init__(self, sides=A.SIDES):
        from dex_retargeting.retargeting_config import RetargetingConfig
        from dex_retargeting.robot_wrapper import RobotWrapper
        self.solver, self.index, self.robot, self.lo, self.hi = {}, {}, {}, {}, {}
        for s in sides:
            urdf = URDF_ROOT / f"{s}_sharpa_wave" / f"{s}_sharpa_wave.urdf"
            RetargetingConfig.set_default_urdf_dir(str(urdf.parent))
            # zero project / escape distance: the solver's finger-to-thumb contact snapping is off
            self.solver[s] = RetargetingConfig.from_dict({
                "type": "DexPilot", "urdf_path": str(urdf), "wrist_link_name": f"{s}_hand_C_MC",
                "finger_tip_link_names": [f"{s}_{f}_fingertip" for f in A.FINGERS],
                "scaling_factor": 1.0, "low_pass_alpha": 1.0, "project_dist": 0.0, "escape_dist": 0.0}).build()
            names = [n[len(s) + 1:] for n in self.solver[s].joint_names]
            self.index[s] = [names.index(j) for j in A.HAND_JOINTS]
            rob = RobotWrapper(str(urdf))
            self.robot[s] = (rob, [rob.dof_joint_names.index(f"{s}_{j}") for j in A.HAND_JOINTS],
                             [rob.get_link_index(f"{s}_{f}_fingertip") for f in A.FINGERS], rob.get_link_index(f"{s}_hand_C_MC"))
            i0 = A.DIM_INDEX[f"{s}_thumb_CMC_FE"]
            self.lo[s], self.hi[s] = A.BOUNDS_LO[i0:i0 + 22], A.BOUNDS_HI[i0:i0 + 22]

    def tips_from_q(self, side, q22):
        """(5,3) fingertip positions of 22 joint angles."""
        rob, order, links, base = self.robot[side]
        q = np.zeros(rob.dof); q[order] = np.asarray(q22, dtype=float)
        rob.compute_forward_kinematics(q)
        inv = np.linalg.inv(rob.get_link_pose(base))
        return np.stack([(inv @ rob.get_link_pose(i))[:3, 3] for i in links])

    def q_from_tips(self, side, tips5, q_init=None):
        """22 joint targets, clipped to the bounds, whose fingertips best match `tips5` (5,3); the solve starts at `q_init`."""
        rt = self.solver[side]
        if q_init is not None:
            full = np.zeros_like(rt.last_qpos)
            full[self.index[side]] = q_init
            rt.last_qpos = full
        kp = np.zeros((21, 3)); kp[list(OPENPOSE_TIP)] = np.asarray(tips5, dtype=float)
        idx = rt.optimizer.target_link_human_indices
        ref = kp[idx] if rt.optimizer.retargeting_type == "POSITION" else kp[idx[1]] - kp[idx[0]]
        return np.clip(np.asarray(rt.retarget(ref))[self.index[side]], self.lo[side], self.hi[side])

    def robot_tips(self, env, side):
        """(5,3) fingertip positions the robot hand has now."""
        return self.tips_from_q(side, env.data.qpos[env.hand_qadr[side]])


def tips_text(ik, env, sides=A.SIDES):
    """One observation line per hand with its measured fingertip positions."""
    return "\n".join(f"state[{s}_fingertips_m]: " + " ".join(f"{f}=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})" for f, p in zip(A.FINGERS, ik.robot_tips(env, s)))
                     for s in sides)
