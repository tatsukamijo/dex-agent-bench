"""Reference policy for the pick task through the agent's own robot API (clients/mujoco/robot.py), nothing privileged.

It shows that the task is solvable with what the coding agent is given, and it exercises the evaluation path
(tools/agent_eval_check.py). Not shown to the agent. Method: find the red can in the fixed camera's depth image, come down
on it palm down with the thumb held out as a post on the near side, curl the fingers over the far side against the
thumb, lift slowly, and check by contact that the can came along; otherwise open, go home, look again and retry.
"""
import numpy as np

from robot import project, unproject  # noqa: F401  (clients/mujoco on PYTHONPATH)

CAN_H = 0.10
TOP_DX = 0.03                      # grasp point this far past the can axis


def posture(thumb, fingers, pinky_cmc=0.0, side="right"):
    v = np.zeros(22)
    v[0:5] = thumb
    for base in (5, 9, 13):
        v[base] = fingers[0]; v[base + 2] = fingers[1]; v[base + 3] = fingers[2]
    v[17] = pinky_cmc; v[18] = fingers[0]; v[20] = fingers[1]; v[21] = fingers[2]
    if side == "left":
        v[[1, 3, 6, 10, 14, 19]] *= -1
    return v


def locate(robot, spec):
    """Centre (x, y) of the can's top face and its height z, from the fixed camera's depth; None if it is not in view."""
    obs = robot.observe(depth=True)
    im = obs.images["front_cam"].astype(int)
    mask = (im[..., 0] > 130) & (im[..., 1] < 80) & (im[..., 2] < 80)
    if mask.sum() < 30:
        return None
    v, u = np.nonzero(mask)
    pts = unproject(np.stack([u + 0.5, v + 0.5], 1), obs.depth["front_cam"][v, u], spec["camera_intrinsics"]["front_cam"], obs.state["camera_poses"]["front_cam"])
    ztop = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] > ztop - 0.006]
    return float(np.median(top[:, 0])), float(np.median(top[:, 1])), ztop


def holding(robot, side):
    return any(c["side"] == side and c["touching"] == "object" for c in robot.observe(images=False).state["contacts"])


def run(robot):
    spec = robot.spec()
    side = spec["side"] if spec["side"] in ("left", "right") else "right"
    sy = 1.0 if side == "right" else -1.0                 # the thumb is on the hand frame's +y side on the right hand, -y on the left
    home = spec["arm_home_q"][side]
    opened = np.zeros(22)
    open_tips = robot.joints_to_tips(side, opened)
    pre_tips = open_tips.copy(); pre_tips[0] = [0.11, 0.02 * sy, 0.04]            # thumb straight out of the palm: a post beside the can
    pre = np.asarray(robot.tips_to_joints(side, pre_tips)["hand_q"])
    grip_tips = np.asarray(robot.joints_to_tips(side, pre)).copy()
    for f in (1, 2, 3, 4):
        grip_tips[f] = [0.075, open_tips[f][1], 0.07]                             # fingers curled over the far side, past the surface
    grip = np.asarray(robot.tips_to_joints(side, grip_tips)["hand_q"])
    rpy = (0.0, 0.1, 0.0)
    for attempt in range(1, 4):
        found = locate(robot, spec)
        if found is None:
            robot.note("the can is not visible from the fixed camera"); return
        x, y, ztop = found
        centre = np.array([x, y, ztop - CAN_H / 2]); ztab = ztop - CAN_H
        sol = robot.ik(side, centre + [0, 0, 0.15], rpy)
        _, R = robot.fk(side, sol["arm_q"], matrix=True)
        site = centre + R @ (np.array([0.05, 0.0, 0.06]) - np.array([0.075, 0.008 * sy, 0.078]))   # can centre at this point of the hand
        robot.move_cartesian(side, site + [0, 0, 0.13], rpy, 3.0, hand=pre,
                             note=f"attempt {attempt}: can top at ({x:.3f}, {y:.3f}, {ztop:.3f}); hand above it, palm down, thumb out as a post")
        o = robot.move_cartesian(side, site, rpy, 2.5, note="lowering until the can is between the thumb and the fingers",
                                 stop_on={"fingertip_force": {side: {"thumb": 3.0}}})
        if o.stopped:
            g = o.state[f"{side}_grasp_site"]
            robot.move_cartesian(side, [g[0], g[1], g[2] + 0.015], rpy, 0.5, note="the thumb met the table: raising 1.5 cm")
        o = robot.command({f"{side}_hand": grip}, 1.2, note="curling the fingers over the far side of the can against the thumb")
        g = o.state[f"{side}_grasp_site"]
        robot.move_cartesian(side, [g[0], g[1], ztab + 0.30], rpy, 4.0, note="lifting slowly")
        if holding(robot, side):
            robot.note("the hand is in contact with the can after the lift: holding it"); return
        robot.command({f"{side}_hand": opened}, 0.6, note="the can did not come along: opening the hand")
        robot.command({f"{side}_arm": home}, 3.0, note="back to the home pose to look at the table again")
