"""No-GPU check of the YAM + Sharpa Wave backend: dex_agent_bench/yam_server.py in stub mode with DEXICL_YAM_HAND=sharpa, driven
through clients/yam_sharpa/robot.py, plus the self-test path. Needs data/yam_sharpa/yam_sharpa_<side>.urdf
(tools/yam_sharpa_urdf.py) and the Isaac environment's Python for the server (Isaac Sim is not started).

    python tools/yam_sharpa_check.py <benchmark-tasks>/tasks/<task>
"""
import json, os, secrets, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "clients" / "yam_sharpa"))
os.environ.setdefault("DEXICL_TASK", "pick")
import numpy as np
from dexicl import agent_prompt as AP
from dex_agent_bench import yam_agent_trial as YT


def server(task_dir, out, extra):
    token, key = secrets.token_hex(8), secrets.token_hex(8)
    env = {**os.environ, "DEXICL_TRIAL_DIR": str(out), "DEXICL_INSTRUCTION": "check", "DEXICL_EPISODE_SIM_TIME": "40", "DEXICL_AGENT_TOKEN": token,
           "DEXICL_RUNNER_KEY": key, "DEXICL_YAM_STUB": "1", "DEXICL_YAM_DEPTH": "1", "DEXICL_YAM_TASK": str(task_dir / "task.py"),
           "DEXICL_YAM_HAND": "sharpa", "DEXICL_YAM_SHARPA_DIR": str(ROOT / "data" / "yam_sharpa"), **extra}
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    srv, port, _ = YT.start_server(out, env, wait_s=120)
    return srv, port, token, key


def main(task_dir):
    task_dir = Path(task_dir).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="yamsharpa_", dir=os.environ.get("TMPDIR", "/scratch/tk3817/claude_tmp")))
    from robot import Robot, palm_down, fingers_down
    for R in (palm_down(0.3), fingers_down(-0.7)):
        assert np.allclose(R @ R.T, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-9
    assert np.allclose(palm_down()[:, 1], [0, 0, -1]) and np.allclose(palm_down()[:, 2], [1, 0, 0]) and np.allclose(fingers_down()[:, 2], [0, 0, -1])
    p = AP.zero_shot_prompt("Do the thing.", 60, 1200, robot=AP.YAM_SHARPA)
    assert "five-fingered" in p and "gripper" not in p
    out = tmp / "client"; out.mkdir()
    srv, port, token, key = server(task_dir, out, {})
    try:
        r = Robot(port=port, token=token)
        spec = r.spec()
        names = spec["hand_joint_names"]
        assert len(names) == 22 and len(spec["hand_joint_lower"]) == 22 and "gripper_range" not in spec and "hand" in spec["robot"], spec["robot"]
        o = r.observe(depth=True)
        assert len(o.state["left_hand"]) == 22 and np.allclose(o.state["left_hand"], 0) and np.shape(o.state["left_fingertips"]) == (5, 3)
        # the tool frame: the open fingers point along +z, the thumb is on -x of the right hand and +x of the left
        tr, tl = np.array(spec["open_hand_fingertips"]["right"]), np.array(spec["open_hand_fingertips"]["left"])
        assert tr[2, 2] > 0.1 and abs(tr[2, 0]) < 0.02 and tr[0, 0] < -0.08 and tl[0, 0] > 0.08, (tr, tl)
        assert np.allclose(r.joints_to_tips("right", np.zeros(22)), tr, atol=1e-4)
        # the in-hand cameras keep all five fingertips in their picture, hand open, half closed and closed
        import dex_agent_bench.yam_sharpa as YS
        from dex_agent_bench.yam_force import FLEXION
        d = np.subtract(YS.PALM_CAM_LOOK_AT, YS.PALM_CAM_POS); d = d / np.linalg.norm(d)
        dn = np.array([0.0, 1.0, 0.0]); dn = dn - (dn @ d) * d; dn /= np.linalg.norm(dn)
        Rc = np.column_stack([np.cross(dn, d), dn, d])
        for side in ("left", "right"):
            for curl in (0.0, 0.5, 1.0):
                q = np.zeros(22); q[[j for v in FLEXION.values() for j in v]] = curl
                c = (np.asarray(r.joints_to_tips(side, q)) + np.asarray(YS.TOOL_OFFSET) - np.asarray(YS.PALM_CAM_POS)) @ Rc
                u, v = 390.666 * c[:, 0] / c[:, 2] + 317.526, 390.162 * c[:, 1] / c[:, 2] + 176.146
                assert np.all(c[:, 2] > 0) and np.all((u > 20) & (u < 620) & (v > 20) & (v < 340)), (side, curl, u, v)
        # closing the knuckles moves the fingertips out of the palm side (+y)
        q = np.zeros(22); q[names.index("index_MCP_FE")] = 0.8
        assert r.joints_to_tips("right", q)[1, 1] > tr[1, 1] + 0.03
        # fingertip targets -> joints -> fingertips
        want = [None, (tr[1] + [0, 0.04, -0.03]).tolist(), None, None, None]
        s = r.tips_to_joints("right", want)
        assert s["error_m"][1] < 2e-3 and s["error_m"][0] is None, s["error_m"]
        assert np.allclose(np.array(s["hand_q"])[[i for i, n in enumerate(names) if not n.startswith("index")]], 0)
        # fingertips in the world are the tool pose applied to the tool-frame points
        p0, R0 = np.array(o.state["right_tcp"]["pos"]), np.array(o.state["right_tcp"]["R"])
        assert np.allclose(o.state["right_fingertips"], p0 + tr @ R0.T, atol=1e-4)
        fp, fR = r.fk("right", o.state["right_arm"]); assert np.allclose(fp, p0, atol=1e-4)
        # motion
        o = r.command({"right_hand": s["hand_q"]}, duration=0.5, note="curl the index finger")
        assert o.completed and np.allclose(o.state["right_hand"], s["hand_q"], atol=1e-4) and abs(o.budget["sim_time_used"] - 0.5) < 1e-6
        tgt = [0.35, -0.25, spec["table_top_z"] + 0.20]
        k = r.ik("right", tgt, palm_down())
        print("palm-down reach at", tgt, "->", {a: round(k[a], 4) for a in ("position_error_m", "orientation_error_rad")}, "reachable", k["reachable"])
        o = r.move_cartesian("right", [p0[0] + 0.03, p0[1], p0[2] + 0.02], duration=1.0, hand=np.zeros(22), note="shift")
        assert o.completed and np.allclose(o.state["right_hand"], 0, atol=1e-4) and np.allclose(o.state["right_tcp"]["pos"], [p0[0] + 0.03, p0[1], p0[2] + 0.02], atol=3e-3)
        for bad in (lambda: r.command({"right_gripper": 0.5}, 1.0), lambda: r.command({"right_hand": [0] * 21}, 1.0),
                    lambda: r._call({"op": "move_cartesian", "side": "right", "pos": [0.3, 0, 1.0], "gripper": 0.5}),
                    lambda: r._call({"op": "selftest", "key": key}), lambda: r._call({"op": "demo", "key": key})):
            try:
                bad(); raise AssertionError("accepted")
            except RuntimeError:
                pass
        o = r.done("checked", "nothing")
        assert o.episode_over
        r._call({"op": "finalize", "key": key})
    finally:
        YT.stop_server(srv)
    res = json.loads((out / "result.json").read_text()); info = json.loads((out / "server_info.json").read_text())
    assert "hand" in res["robot"] and info["hand"] == "sharpa" and (out / "rollout.mp4").stat().st_size > 1000
    log = [json.loads(l) for l in open(out / "steps.jsonl")]
    assert len([e for e in log if "cmd" in e][0]["cmd"]) == 56
    # 2. the self-test path
    out2 = tmp / "selftest"; out2.mkdir()
    srv, port, token, key = server(task_dir, out2, {"DEXICL_YAM_ALLOW_DEMO": "1"})
    try:
        r = Robot(port=port, token=token)
        a = r._call({"op": "selftest", "key": key})
        assert a["result"]["reason"] == "done" and set(a["selftest"]) >= {"ready", "pose", "fist", "back"}, a
        assert a["selftest"]["pose"]["hand_tracking_rad"] < 1e-6
        r._call({"op": "finalize", "key": key})
    finally:
        YT.stop_server(srv)
    assert (out2 / "selftest.json").exists() and (out2 / "selftest_fist.png").exists()
    print("YAM_SHARPA_OK", tmp)


if __name__ == "__main__":
    main(sys.argv[1])
