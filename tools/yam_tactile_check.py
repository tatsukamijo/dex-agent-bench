"""No-GPU check of the touch and fingertip-force additions to the YAM + Sharpa Wave backend:

1. dex_agent_bench/yam_force.py on a spring: a finger that meets a surface after 0.3 rad of curl settles at its force target,
   a finger without a target is not moved, a lost contact holds, the feedforward torque is bounded;
2. the client folder each condition is given (no touch / touch / touch + force control): what it must and must not name;
3. the server in stub mode in both touch modes, through the client.

    python tools/yam_tactile_check.py <benchmark-tasks>/tasks/<task>
"""
import importlib, json, os, secrets, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DEXICL_TASK", "pick")
import numpy as np
from dexicl import agent_prompt as AP
from dex_agent_bench import yam_agent_trial as YT, yam_force as YF


def spring():
    lo, hi = np.full(22, -0.3), np.full(22, 1.7)
    tr = YF.Tracker(lo, hi)
    assert not tr.active() and np.all(tr.update(1 / 240, np.zeros(5)) == 0)
    tr.set_targets({"index": 2.0, "ring": 99.0, "pinky": 0})
    assert set(tr.target) == {"index", "ring"} and tr.target["ring"] == tr.p["force_max"]
    K, touch_at, f = 25.0, 0.3, np.zeros(5)          # N per rad of curl beyond the surface
    for k in range(240 * 6):
        off = tr.update(1 / 240, f)
        f = np.zeros(5); f[1] = max(0.0, K * (off[5] - touch_at))
        assert np.all(off[[6, 9, 10, 11, 12]] == 0) and off[5] == off[7] == off[8]      # only the flexion joints of fingers with a target
    st = tr.status()
    assert abs(st["index"]["measured_N"] - 2.0) < 0.1 and st["index"]["contact"] == "yes", st
    assert st["ring"]["contact"] == "none yet" and abs(st["ring"]["curl_rad"] - tr.p["curl_max"]) < 1e-9, st
    J = {"index": np.zeros((3, 22))}; J["index"][2, 5:9] = [0.1, 0.0, 0.06, 0.03]
    tau = tr.feedforward(J, {"index": np.array([0.0, 0.0, -1.0])})
    assert np.max(np.abs(tau)) <= tr.p["tau_ff_max"] + 1e-12 and tau[5] < 0 and np.all(tau[9:] == 0), tau
    curl = tr.curl["index"]
    for k in range(240):                              # the surface goes away: hold
        tr.update(1 / 240, np.zeros(5))
    assert abs(tr.curl["index"] - curl) < 0.05 and tr.status()["index"]["contact"] == "lost", tr.status()
    held = tr.curl["index"]
    tr.set_targets({"index": 2.0, "ring": 99.0})      # the same target set again: it closes again
    for k in range(24):
        tr.update(1 / 240, np.zeros(5))
    assert tr.status()["index"]["contact"] == "none yet" and tr.curl["index"] > held + 0.05, tr.status()
    tr.set_targets({})
    assert np.all(tr.update(1 / 240, np.zeros(5)) == 0) and not tr.active()
    tb = YF.Tracker(lo, hi); tb.set_targets({"index": 1.0})         # a first touch that bounces off (0.05 s of contact) must not stop the closing
    for k in range(240):
        off = tb.update(1 / 240, [0, 1.0 if 24 <= k < 36 else 0.0, 0, 0, 0])
    assert tb.status()["index"]["contact"] == "none yet" and off[5] > 0.6, (tb.status(), off[5])
    print("force loop on a spring: ok", st["index"])


def clients(tmp):
    src = ROOT / "clients" / "yam_sharpa"
    base, touch, force = (YT.build_client(src, tmp / n, f) for n, f in (("c0", ()), ("c1", ("tactile",)), ("c2", ("tactile", "force"))))
    txt = {d.name: (d / "robot.py").read_text() + (d / "README.md").read_text() for d in (base, touch, force)}
    for name, t in txt.items():
        assert "[tactile" not in t and "[force" not in t and "tactile]" not in t and "force]" not in t, name
        compile((tmp / name / "robot.py").read_text(), "robot.py", "exec")
    assert "fingertip_force" not in txt["c0"] and "force_control" not in txt["c0"]
    assert "fingertip_force_N" in txt["c1"] and "set_fingertip_force" not in txt["c1"] and "force_control" not in txt["c1"] and "Fingertip force control" not in txt["c1"]
    assert "set_fingertip_force" in txt["c2"] and "fingertip_force_N" in txt["c2"]
    p0, p1, p2 = (AP.zero_shot_prompt("Do the thing.", 60, 1200, robot=r) for r in (AP.YAM_SHARPA, AP.YAM_SHARPA_TOUCH, AP.YAM_SHARPA_FORCE))
    assert "force" not in p0 and "contact force" in p1 and "force to hold" not in p1 and "force to hold" in p2
    return touch, force


def server(task_dir, out, mode, extra=None):
    token, key = secrets.token_hex(8), secrets.token_hex(8)
    env = {**os.environ, "DEXICL_TRIAL_DIR": str(out), "DEXICL_INSTRUCTION": "check", "DEXICL_EPISODE_SIM_TIME": "90", "DEXICL_AGENT_TOKEN": token,
           "DEXICL_RUNNER_KEY": key, "DEXICL_YAM_STUB": "1", "DEXICL_YAM_DEPTH": "1", "DEXICL_YAM_TASK": str(task_dir / "task.py"),
           "DEXICL_YAM_HAND": "sharpa", "DEXICL_YAM_SHARPA_DIR": str(ROOT / "data" / "yam_sharpa"), "DEXICL_YAM_TACTILE": mode, **(extra or {})}
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    srv, port, _ = YT.start_server(out, env, wait_s=120)
    return srv, port, token, key


def robot_from(client):
    sys.path.insert(0, str(client)); sys.modules.pop("robot", None)
    mod = importlib.import_module("robot"); sys.path.pop(0)
    return mod


def main(task_dir):
    task_dir = Path(task_dir).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="yamtac_", dir=os.environ.get("TMPDIR", "/scratch/tk3817/claude_tmp")))
    spring()
    touch, force = clients(tmp)
    # touch only
    out = tmp / "obs"; out.mkdir()
    srv, port, token, key = server(task_dir, out, "obs")
    try:
        R = robot_from(touch); r = R.Robot(port=port, token=token)
        assert not hasattr(r, "set_fingertip_force")
        spec = r.spec(); assert spec["fingertip_force_sensing"] is True and "fingertip_force_max_N" not in spec
        o = r.command({"right_hand": np.full(22, 0.2)}, duration=0.5)
        st = o.state
        assert set(st["right_fingertip_force_N"]) == set(spec["fingers"]) and len(st["left_fingertip_force_vec"]["index"]) == 3 and "right_fingertip_force_peak_N" in st
        assert "right_force_control" not in st and "fingertip force (N)" in o.text
        try:
            r._call({"op": "set_fingertip_force", "side": "right", "forces": {"index": 1.0}}); raise AssertionError("accepted")
        except RuntimeError as e:
            assert "unknown op" in str(e)
        r.done("x", "y"); r._call({"op": "finalize", "key": key})
    finally:
        YT.stop_server(srv)
    log = [json.loads(l) for l in open(out / "steps.jsonl")]
    cmd = [e for e in log if "cmd" in e][0]
    assert len(cmd["touch"]["per_tick_N"]) == 10 and len(cmd["touch"]["per_tick_N"][0]) == 10 and "force_targets" not in cmd
    assert json.loads((out / "server_info.json").read_text())["tactile"] == "obs" and json.loads((out / "result.json").read_text())["tactile"] == "obs"
    # touch + force control
    out = tmp / "force"; out.mkdir()
    srv, port, token, key = server(task_dir, out, "force")
    try:
        R = robot_from(force); r = R.Robot(port=port, token=token)
        spec = r.spec(); assert spec["fingertip_force_max_N"] > 0
        o = r.command({"right_hand": np.full(22, 0.1)}, duration=0.5)
        assert np.allclose(o.state["right_hand"], 0.1, atol=1e-4)                      # no force target: the positions, exactly
        a = r.set_fingertip_force("right", {"index": 2.0, "thumb": 50.0})
        assert a["targets_N"] == {"index": 2.0, "thumb": spec["fingertip_force_max_N"]}
        o = r.command({}, duration=1.0)
        q, names = np.array(o.state["right_hand"]), spec["hand_joint_names"]
        fc = o.state["right_force_control"]
        assert fc["index"]["contact"] == "none yet" and fc["index"]["curl_rad"] > 0.5, fc
        assert q[names.index("index_PIP")] > 0.5 and abs(q[names.index("middle_PIP")] - 0.1) < 1e-4 and np.allclose(o.state["left_hand"], 0, atol=1e-4)
        assert np.allclose(o.state["right_hand_target"], 0.1, atol=1e-4)               # the joint targets themselves are untouched
        r.set_fingertip_force("right", None)
        o = r.command({}, duration=0.2)
        assert np.allclose(o.state["right_hand"], 0.1, atol=1e-4) and "right_force_control" not in o.state
        for bad in ({"index": -1}, {"elbow": 1.0}):
            try:
                r.set_fingertip_force("right", bad); raise AssertionError("accepted")
            except RuntimeError:
                pass
        r.done("x", "y"); r._call({"op": "finalize", "key": key})
    finally:
        YT.stop_server(srv)
    log = [json.loads(l) for l in open(out / "steps.jsonl")]
    assert any("set_fingertip_force" in e for e in log) and any(e.get("force_targets") for e in log if "cmd" in e)
    # the force test's path (no contact in the stub: it must report the failure, not crash)
    out = tmp / "ft"; out.mkdir()
    srv, port, token, key = server(task_dir, out, "force", {"DEXICL_YAM_ALLOW_DEMO": "1", "DEXICL_YAM_FORCE_SWEEP": "0.1,0.2"})
    try:
        r = R.Robot(port=port, token=token)
        a = r._call({"op": "forcetest", "key": key})
        ft = a["forcetest"]
        assert ft["free_air_peak_N"] == 0 and ft["press_pose"] and ft["pass"] is False and any("never read a force" in f for f in ft["failures"]), ft
        assert "five_fingers" in ft and ft["five_fingers"]["after_release_tracking_rad"] < 1e-6
        r._call({"op": "finalize", "key": key})
    finally:
        YT.stop_server(srv)
    assert (out / "forcetest.json").exists()
    # three episodes in one session: the scene comes back, the session ends after the third
    out = tmp / "ep"; out.mkdir()
    srv, port, token, key = server(task_dir, out, "force", {"DEXICL_YAM_EPISODES": "3"})
    try:
        r = R.Robot(port=port, token=token)
        assert r.budget()["episode"] == 1 and r.budget()["n_test_episodes"] == 3
        r._call({"op": "set_fingertip_force", "side": "right", "forces": {"index": 1.0}})
        o = r.command({"right_hand": np.full(22, 0.2)}, duration=0.5)
        o = r.give_up("a", "b")
        assert o.episode_over and not o.ended and "Episode 2 of 3 starts now" in o.message and o.budget["episode"] == 2 and o.budget["sim_time_used"] == 0, (o.message, o.budget)
        assert np.allclose(o.state["right_hand"], 0, atol=1e-4) and "right_force_control" not in o.state and o.images, (np.round(o.state["right_hand"], 3), "right_force_control" in o.state, len(o.images))     # back at the start, force targets off
        o = r.command({"right_hand": np.full(22, 0.1)}, duration=0.5)
        assert not o.episode_over and np.allclose(o.state["right_hand"], 0.1, atol=1e-4)
        o = r.done("a", "b"); assert o.episode_over and not o.ended and o.budget["episode"] == 3
        o = r.done("a", "b"); assert o.episode_over and o.ended and "finished" in o.message, o.message
        o = r.command({"right_hand": np.full(22, 0.3)}, duration=0.5); assert o.ended
        r._call({"op": "finalize", "key": key})
    finally:
        YT.stop_server(srv)
    res = json.loads((out / "result.json").read_text())
    assert res["n_episodes"] == 3 and res["episodes_run"] == 3 and res["episode_reason"] == ["give_up", "done", "done"] and len(res["episode_score"]) == 3, res
    assert all((out / f"result_e0{k}.json").exists() for k in (1, 2, 3))
    eps = [json.loads(l).get("episode") for l in open(out / "steps.jsonl")]
    assert set(eps) == {1, 2, 3}, set(eps)
    # a session cut short: the episodes not begun are not counted as run
    out = tmp / "ep2"; out.mkdir()
    srv, port, token, key = server(task_dir, out, "obs", {"DEXICL_YAM_EPISODES": "3"})
    try:
        r = R.Robot(port=port, token=token); r.give_up("a", "b"); r._call({"op": "finalize", "key": key})
    finally:
        YT.stop_server(srv)
    res = json.loads((out / "result.json").read_text())
    assert res["episodes_run"] == 2 and res["episode_reason"] == ["give_up", "session_ended"] and res["success"] is False, res
    c3 = YT.build_client(ROOT / "clients" / "yam_sharpa", tmp / "c3", ("tactile", "episodes"))
    assert "several episodes" in (c3 / "README.md").read_text() and "several episodes" not in (tmp / "c1" / "README.md").read_text() and "[episodes" not in (c3 / "README.md").read_text()
    p10 = AP.zero_shot_prompt("x", 60, 3600, episodes=10, robot=AP.YAM_SHARPA_TOUCH, same_scene=True)
    assert "10 episodes" in p10 and "same starting state" in p10 and "new object layout" not in p10
    print("YAM_TACTILE_OK", tmp)


if __name__ == "__main__":
    main(sys.argv[1])
