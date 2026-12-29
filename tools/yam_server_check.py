"""No-GPU check of the Robocurve/YAM backend: dex_agent_bench/yam_server.py in stub mode (kinematics only, grey cameras) driven
through clients/yam/robot.py, plus the scripted-demo path. Needs the Isaac environment's Python for the server
(yam_arena is imported, Isaac Sim is not started).

    python tools/yam_server_check.py <benchmark-tasks>/tasks/<task>
"""
import json, os, secrets, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "clients" / "yam"))
os.environ.setdefault("DEXICL_TASK", "pick")
import numpy as np
from dexicl import run_agent_trial as RT
from dex_agent_bench import yam_agent_trial as YT


def main(task_dir):
    task_dir = Path(task_dir).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="yamcheck_", dir=os.environ.get("TMPDIR", "/scratch/tk3817/claude_tmp")))
    # 1. the client against a stub server
    out = tmp / "client"; out.mkdir()
    token, key = secrets.token_hex(8), secrets.token_hex(8)
    env = {**os.environ, "DEXICL_TRIAL_DIR": str(out), "DEXICL_INSTRUCTION": "check", "DEXICL_EPISODE_SIM_TIME": "40", "DEXICL_AGENT_TOKEN": token,
           "DEXICL_RUNNER_KEY": key, "DEXICL_YAM_STUB": "1", "DEXICL_YAM_DEPTH": "1", "DEXICL_YAM_TASK": str(task_dir / "task.py")}
    assert YT.step_limit({"run_limit": "2,400 control steps (2 minutes at 20 Hz)"}) == 2400 and YT.step_limit({"run_limit": 800}) == 800 and YT.step_limit({}) is None
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    srv, port, _ = YT.start_server(out, env, wait_s=120)
    try:
        from robot import Robot, down_grip, project, unproject, pixel_ray
        r = Robot(port=port, token=token)
        spec = r.spec()
        assert spec["sim_time_per_episode"] == 40 and len(spec["arm_joint_lower"]) == 6 and spec["table_top_z"] > 0.7, spec
        o = r.observe(depth=True)
        assert o.images["top_cam"].shape == (360, 640, 3) and o.depth["top_cam"].shape == (360, 640) and o.composite is not None
        intr, pose = spec["camera_intrinsics"]["top_cam"], o.state["camera_poses"]["top_cam"]
        pt = unproject([[100, 200]], [0.5], intr, pose); uv, z = project(pt, intr, pose)
        assert np.allclose(uv, [[100, 200]], atol=1e-6) and abs(z[0] - 0.5) < 1e-9
        assert abs(np.linalg.norm(pixel_ray([320, 180], intr, pose)[1]) - 1) < 1e-9
        p0 = np.array(o.state["left_tcp"]["pos"])
        fp, fR = r.fk("left", o.state["left_arm"]); assert np.allclose(fp, p0, atol=1e-4)
        tgt = [0.35, 0.20, spec["table_top_z"] + 0.12]
        s = r.ik("left", tgt, down_grip()); assert s["reachable"], s
        o = r.command({"left_arm": s["arm_q"], "left_gripper": 0.2}, duration=1.0, note="to hover")
        assert o.completed and abs(o.budget["sim_time_used"] - 1.0) < 1e-6 and np.allclose(o.state["left_tcp"]["pos"], tgt, atol=3e-3), (o.budget, o.state["left_tcp"])
        assert abs(o.state["left_gripper"] - 0.2) < 1e-6
        o = r.move_cartesian("left", [0.35, 0.20, spec["table_top_z"] + 0.05], down_grip(), duration=1.0, gripper=1.0, note="descend")
        assert o.completed and np.allclose(o.state["left_tcp"]["pos"][2], spec["table_top_z"] + 0.05, atol=3e-3), o.state["left_tcp"]
        o = r.move_cartesian("left", [1.6, 0.2, 1.0], duration=1.0); assert not o.completed and o.stopped, o.stopped
        try:
            r.command({"left_arm": [0] * 7}, 1.0); raise AssertionError("7 values accepted")
        except RuntimeError:
            pass
        for bad in (lambda: r.move_cartesian("left", [float("nan"), 0.2, 0.9]), lambda: r.ik("left", [0.3, float("inf"), 0.9]),
                    lambda: r._call({"op": "demo", "key": key}), lambda: r._call({"op": "finalize"})):
            try:
                bad(); raise AssertionError("accepted")
            except RuntimeError:
                pass
        r.conn.send("not a dict"); assert "error" in r.conn.recv()
        assert np.all(np.isfinite(r.observe(images=False).state["left_arm_target"]))
        r.note("a note")
        o = r.done("did it", "nothing"); assert o.ended and "score" in o.message, o.message
        o = r.command({"left_gripper": 0.0}, 0.5); assert o.episode_over and o.completed is False
        assert "ok" in RT.server_call(port, token, {"op": "finalize", "key": key})   # while the first client is still connected
        r.close()
    finally:
        try:
            srv.wait(timeout=20)
        except Exception:
            srv.kill()
    res = json.loads((out / "result.json").read_text()); steps = [json.loads(l) for l in open(out / "steps.jsonl")]
    hold = json.loads((out / "server_info.json").read_text())["done_hold_s"]
    assert res["reason"] == "done" and not res["success"] and abs(res["sim_time"] - (2.0 + hold)) < 0.11, (res, hold)     # two 1 s motions, then done holds the pose
    moves = [s for s in steps if "cmd" in s]
    assert len(moves) >= 2 and all(s["v1"] >= s["v0"] and len(s["cmd"]) == 14 for s in moves) and abs(moves[0]["v1"] - moves[0]["v0"] - 1.0) < 1e-6, moves[0]
    assert (out / "rollout.mp4").stat().st_size > 2000 and (out / "server_info.json").exists()
    print("client path ok:", {k: res[k] for k in ("reason", "score", "sim_time", "steps", "commands")})
    # 2. the runner's demo mode (stub): the task file's demo() through the server, trial.json written
    s = YT.run(task_dir, tmp / "demo", demo=True, stub=True, jitter=0)
    assert s["model"] == "scripted demo" and s["episode_results"] and (tmp / "demo" / "rollout.mp4").exists() and s["episode_sim_time"][0] > 1, s
    assert (tmp / "demo" / "ws" / "home").is_dir() and not list((tmp / "demo").rglob("auth.json")), "workspace not moved into the run folder"
    print("demo path ok:", {k: s[k] for k in ("task", "score", "episode_sim_time", "sim_time_per_episode", "step_limit", "simulator_startup_s")})
    print("YAM_SERVER_OK", tmp)


if __name__ == "__main__":
    main(sys.argv[1])
