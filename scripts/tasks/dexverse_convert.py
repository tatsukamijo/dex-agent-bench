"""Convert DexVerse human teleop demos (floating Sharpa Wave right hand, Isaac Lab) to this repo's robot: the right
I2RT YAM arm with the same Sharpa Wave hand, in the station scene of the Robocurve tasks.

    python scripts/tasks/dexverse_convert.py stack-cube            # writes tasks_dexverse/dv-stack-cube/{layouts.json,demos/}

Source: DexVerse release, collection cross_20 (20 human teleop demos per task and hand, recorded separately for each
hand with the project's XR hand-tracking teleoperation; CC BY 4.0;
https://huggingface.co/datasets/dexverse/DexVerse_release, code https://github.com/ycyao216/DexVerse, BSD-3).
What is kept from a demo: the wrist path, the 22 finger joint angles (measured and commanded) and the object poses, all
re-expressed in our world frame by one fixed shift of the whole scene per task (PLACE). What is new: the arm joints, by
inverse kinematics on the wrist path (the source hand floats; it has no arm). Recorded at 60 Hz, kept at 20 Hz.

Per demo, demos/demo_NN.npz holds (T frames at 20 Hz, world frame of the task files: x away from the arm bases, y left,
z up, metres, radians):
    t (T,)                       seconds
    tcp_pos (T,3), tcp_rot (T,3,3)   the right tool point and the hand's axes, as r.observe()["right_tcp"] / move_cartesian(rot=)
    hand (T,22)                  measured finger joints, in the order of dex_agent_bench.yam_sharpa.HAND_JOINTS
    hand_cmd (T,22)              the finger joint targets the teleoperator's hand commanded
    fingertips (T,5,3)           thumb, index, middle, ring, pinky fingertip points
    arm (T,6), reachable (T,)    YAM arm joints following tcp_pos/tcp_rot, and whether they reach it within 10 mm and 5 deg
    obj_<name>_pos (T,3), obj_<name>_quat (T,4 xyzw)   every task object
demos/demo_NN.steps.jsonl is the same motion as joint-target commands for yam_server's replay op (left arm untouched).
"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/projects/work/yang-lab/users/tk3817/robocurve/yam-isaac-lab-arena"); sys.path.insert(0, str(REPO))
SRC = Path("/projects/work/yang-lab/users/tk3817/sim/dexverse")
CROSS = SRC / "hf/demonstrations/cross_20/v0"
# task -> (source folder, shift of the source scene (m) that puts it on our table inside the right arm's reach, objects kept)
TABLE_TOP, SRC_TABLE_TOP = 0.7475, 0.600
# objects: source name -> our name; None keeps every rigid object and articulation of the source scene under its own name
TASKS = {
    "stack-cube": ("grasping/Dexverse-StackCube-v0", (0.40, 0.0), {"object": "cube", "base_cube": "base_cube"}),
    "push-t": ("non_prehensile/Dexverse-PushT-v0", (0.60, -0.10), None),
    "pour-can": ("functional/Dexverse-FunctionalPourCan-v0", (0.50, -0.20), None),
    "grasp-bleach": ("functional/Dexverse-GraspBleach-v0", (0.35, 0.00), None),
    "hammer-strike": ("functional/Dexverse-FunctionalHammerStrike-v0", (0.50, -0.15), None),
    "insert-pen": ("contact_rich/Dexverse-InsertPen-v0", (0.50, -0.20), None),
    "open-faucet": ("articulation/Dexverse-OpenFaucet-v0", (0.30, 0.10), None),
}
RIGHT_BASE = np.array([0.0, -0.305, 0.75])
# Isaac's joint order of the floating hand (breadth-first), as the files with an action_layout list it.
SRC_JOINTS = ["x", "y", "z", "roll", "pitch", "yaw", "index_MCP_FE", "middle_MCP_FE", "pinky_CMC", "ring_MCP_FE", "thumb_CMC_FE", "index_MCP_AA",
              "middle_MCP_AA", "pinky_MCP_FE", "ring_MCP_AA", "thumb_CMC_AA", "index_PIP", "middle_PIP", "pinky_MCP_AA", "ring_PIP", "thumb_MCP_FE",
              "index_DIP", "middle_DIP", "pinky_PIP", "ring_DIP", "thumb_MCP_AA", "pinky_DIP", "thumb_IP"]
# Order of the 22 finger targets in the recorded action (after 3 translation + 3 rotation): finger by finger, alphabetical.
ACT_JOINTS = ["index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP", "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
              "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP", "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
              "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"]
# Our `gripper` link frame from the source hand's root link (right_hand_C_MC): p_gripper = R p_root + T. Fitted on the two
# hand descriptions (fingertip-link origins agree to < 0.001 mm over random poses), see main().
R_GC = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]); T_GC = np.array([0.0, 0.0, 0.0415])


def quat_wxyz_matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_rot(a, v):
    c, s = np.cos(v), np.sin(v)
    return {0: np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), 1: np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), 2: np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[a]


def check_hand(H):
    from yam_arena.urdf import forward_kinematics
    u = SRC / "agents/sharpa/retarget/sharpa_wave_right/sharpa_wave_right.urdf"
    rng, (lo, hi), worst = np.random.default_rng(0), H.limits("right"), 0.0
    for _ in range(20):
        q = lo + rng.random(22) * (hi - lo)
        a = forward_kinematics(u, {"right_" + n: float(v) for n, v in zip(H.HAND_JOINTS, q)}, root="right_hand_C_MC")
        b = forward_kinematics(H.urdf("right"), {n: float(v) for n, v in zip(H.HAND_JOINTS, q)}, root="gripper")
        worst = max(worst, max(np.linalg.norm(R_GC @ a[f"right_{f}_DP"][:3, 3] + T_GC - b[f + "_DP"][:3, 3]) for f in H.FINGERS))
    assert worst < 1e-5, f"the source hand is not ours: fingertip links differ by {worst * 1000:.2f} mm"
    return worst


def main(task):
    from dex_agent_bench import yam_sharpa as H
    from yam_arena import ik
    ik.TCP_OFFSET = H.TOOL_OFFSET
    print("hand check: worst fingertip-link difference %.4f mm" % (1000 * check_hand(H)))
    folder, (dx, dy), names = TASKS[task]
    shift = np.array([dx, dy, TABLE_TOP - SRC_TABLE_TOP])
    out = Path(os.environ.get("DEXVERSE_OUT", REPO / "tasks_dexverse")) / f"dv-{task}"; (out / "demos").mkdir(parents=True, exist_ok=True)   # DEXVERSE_OUT: write elsewhere first
    lo, hi = H.limits("right")
    si = [SRC_JOINTS.index(n) for n in H.HAND_JOINTS]; ai = [6 + ACT_JOINTS.index(n) for n in H.HAND_JOINTS]
    layouts, summary, k = [], [], 0
    for part in sorted((CROSS / folder / "floating_sharpa_right").glob("part_*.pkl")):
        o = pickle.load(open(part, "rb"))
        if "action_layout" in o:
            assert [n.replace("right_", "").replace("_joint", "") for n in o["action_layout"]["robot_joint_names"]] == SRC_JOINTS
        for e in o["episodes"]:
            S = e["states"]; J = np.array([s["articulation"]["robot"]["joint_position"][0] for s in S], float); A = np.asarray(e["actions"], float)
            cmd_all = np.vstack([A[:1, ai], A[:, ai]])                       # the target in force while state i was reached
            # A finger held against an object stays behind its target, so the order is checked on each joint's best-tracked
            # fifth of the frames (free motion), where target and measurement agree if the columns are matched.
            err = np.percentile(np.abs(cmd_all - J[:, si]), 20, axis=0)
            assert np.median(err) < 0.01 and err.max() < 0.2, f"finger action order looks wrong: free-motion |target - measured| median {np.median(err):.3f}, worst {err.max():.2f} rad"
            root = np.asarray(S[0]["articulation"]["robot"]["root_pose"][0], float); Rr, pr = quat_wxyz_matrix(root[3:]), root[:3]
            idx = np.arange(0, len(S), 3)                                     # 60 Hz -> 20 Hz
            T = len(idx); d = {"t": np.arange(T) / 20.0}
            pos, rot, tips, arm, ok = [], [], [], [], []
            q = None
            for i in idx:
                j = J[i]
                Rc = Rr @ axis_rot(0, j[3]) @ axis_rot(1, j[4]) @ axis_rot(2, j[5]); pc = pr + Rr @ j[:3]
                Rg = Rc @ R_GC.T; p = pc - Rg @ T_GC + Rg @ np.array(H.TOOL_OFFSET) + shift
                q, pe, re = ik.solve(p, ik.matrix_to_quat_xyzw(Rg), q_init=q, base_pos=RIGHT_BASE, iters=300 if q is None else 40)
                pos.append(p); rot.append(Rg); arm.append(q.copy()); ok.append(pe < 0.01 and re < np.radians(5))
                tips.append(H.tips_tool("right", j[si]) @ Rg.T + p)
            d.update(tcp_pos=np.array(pos), tcp_rot=np.array(rot), hand=J[idx][:, si], hand_cmd=np.clip(cmd_all[idx], lo, hi), fingertips=np.array(tips),
                     arm=np.array(arm), reachable=np.array(ok))
            lay = {}
            if names is None:
                names = {n: n for n in S[0]["rigid_object"] if not n.startswith("table")}
            for src, name in names.items():
                P = np.array([s["rigid_object"][src]["root_pose"][0] for s in S], float)[idx]
                d[f"obj_{name}_pos"] = P[:, :3] + shift; d[f"obj_{name}_quat"] = P[:, [4, 5, 6, 3]]
                w, x, y, z = P[0, 3:]
                lay[name] = {"pos": [round(float(v), 4) for v in P[0, :3] + shift], "quat_xyzw": [round(float(v), 5) for v in (x, y, z, w)],
                             "yaw": round(float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), 4)}
            for name, a0 in S[0]["articulation"].items():                    # jointed objects: root pose and joint positions
                if name == "robot":
                    continue
                P = np.array([s["articulation"][name]["root_pose"][0] for s in S], float)[idx]
                Q = np.array([s["articulation"][name]["joint_position"][0] for s in S], float)[idx]
                d[f"obj_{name}_pos"] = P[:, :3] + shift; d[f"obj_{name}_quat"] = P[:, [4, 5, 6, 3]]; d[f"obj_{name}_joints"] = Q
                w, x, y, z = P[0, 3:]
                lay[name] = {"pos": [round(float(v), 4) for v in P[0, :3] + shift], "quat_xyzw": [round(float(v), 5) for v in (x, y, z, w)],
                             "yaw": round(float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), 4), "joints": [round(float(v), 5) for v in Q[0]]}
            np.savez_compressed(out / "demos" / f"demo_{k:02d}.npz", **d)
            with open(out / "demos" / f"demo_{k:02d}.steps.jsonl", "w") as f:   # left side NaN: replay leaves it where it is
                nan = [float("nan")] * 28
                for n, i in enumerate(range(T)):
                    f.write(json.dumps({"episode": 1, "cmd": nan + d["arm"][i].tolist() + d["hand_cmd"][i].tolist(), "ticks": 60 if n == 0 else 1,
                                        "note": f"DexVerse demo {k} frame {i}"}) + "\n")
                # the source episode stops at its first success frame; ours asks for the success to hold for 1 s
                f.write(json.dumps({"episode": 1, "cmd": nan + d["arm"][-1].tolist() + d["hand_cmd"][-1].tolist(), "ticks": 40, "note": f"DexVerse demo {k} hold"}) + "\n")
            layouts.append(lay)
            summary.append({"demo": k, "source": f"{part.parent.parent.name}/{part.name} {e['episode_name']}", "frames": T, "seconds": round(T / 20, 2),
                            "source_success": bool(e["success"]), "reachable_share": round(float(np.mean(ok)), 3)})
            print(summary[-1]); k += 1
    (out / "layouts.json").write_text(json.dumps(layouts, indent=1))
    (out / "demos" / "index.json").write_text(json.dumps({"task": task, "source": "DexVerse cross_20 (CC BY 4.0), floating Sharpa Wave right hand, human XR hand-tracking teleoperation",
                                                         "scene_shift_m": shift.round(4).tolist(), "demos": summary}, indent=1))
    print(f"{k} demos -> {out}")


if __name__ == "__main__":
    [main(t) for t in (sys.argv[1:] or ["stack-cube"])]
