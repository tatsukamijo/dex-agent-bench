"""Single-process check of the coding-agent robot server (dexicl.robot_server, protocol 2) on the pick task.

Calls the service in-process (no sockets, no agent): camera calibration against the simulator's ground truth, depth,
frame conventions, guarded and straight-line motions, IK, contacts, the practice / test phases, survival of scoring and
reset errors, and exact replay of the step log. Prints the rig facts the agent prompt states so they can be compared.

    DEXICL_TASK=pick MUJOCO_GL=egl python tools/agent_harness_check.py OUT_DIR
"""
import json, os, sys
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    if f.is_file(): f.unlink()
os.environ.setdefault("DEXICL_TASK", "pick")
os.environ.update({"DEXICL_TRIAL_DIR": str(out), "DEXICL_SIDE": "right", "DEXICL_PRACTICE_SIM_TIME": "60", "DEXICL_PRACTICE_SEEDS": "201,203",
                   "DEXICL_EPISODE_SEEDS": "1", "DEXICL_EPISODE_SIM_TIME": "20"})
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients" / "mujoco"))
import numpy as np
from PIL import Image
import mujoco
from dexicl import robot_server as RS
from dexicl import actions as A
from robot import Observation, project, unproject

svc = RS.RobotService()
env = svc.env


def call(**req):
    r = svc.handle(req)
    assert "error" not in r, (req.get("op"), r)
    return r


def err(**req):
    r = svc.handle(req)
    assert "error" in r, (req.get("op"), "expected an error")
    return r["error"]


np.set_printoptions(precision=4, suppress=True)
spec = call(op="spec")
print("spec:", {k: spec[k] for k in ("protocol_version", "task", "phase", "image_size", "depth", "feedback", "arm_torque_limit", "sim_time_left")})
intr = spec["camera_intrinsics"]; print("intrinsics front_cam:", intr["front_cam"])

# 1. camera calibration and depth against ground truth
o = Observation(call(op="observe", images=True, depth=True))
for c, im in o.images.items():
    Image.fromarray(im).save(out / f"start_{c}.png")
poses = o.state["camera_poses"]
obj = env.object_pos()                                            # privileged, for the check only
uv, z = project([obj], intr["front_cam"], poses["front_cam"])
u, v = int(uv[0, 0]), int(uv[0, 1])
rgb = o.images["front_cam"][v, u]
print(f"can centre {obj.round(3)} projects to front_cam pixel ({u}, {v}), colour there {rgb.tolist()}, depth image {o.depth['front_cam'][v, u]:.3f} m vs {z[0] - 0.026:.3f} m expected at the can surface")
im = o.images["front_cam"].astype(int)
mask = (im[..., 0] > 130) & (im[..., 1] < 80) & (im[..., 2] < 80)
vv, uu = np.nonzero(mask)
print(f"red pixels span u {uu.min()}..{uu.max()}, v {vv.min()}..{vv.max()}")
assert uu.min() - 2 <= u <= uu.max() + 2 and vv.min() - 2 <= v <= vv.max() + 2, "the projected can centre is not on the red can"   # the centre ray lands on the white stripe
pts = unproject(np.stack([uu + 0.5, vv + 0.5], 1), o.depth["front_cam"][vv, uu], intr["front_cam"], poses["front_cam"])
est = np.array([np.median(pts[:, 0]), np.median(pts[:, 1])])
print(f"red pixels: {mask.sum()}, unprojected median xy {est.round(3)} (true {obj[:2].round(3)}), top z {pts[:, 2].max():.3f} (true {obj[2] + 0.05:.3f})")
assert np.linalg.norm(pts[:, :2].mean(0) - obj[:2]) < 0.03 and abs(pts[:, 2].max() - (obj[2] + 0.05)) < 0.01, "depth unprojection is off"
gs = np.array(o.state["right_grasp_site"][:3])
uvh, zh = project([gs], intr["right_cam"], poses["right_cam"])
print(f"right grasp site projects to right_cam pixel {uvh[0].round(1)} at depth {zh[0]:.3f} m")
assert zh[0] > 0 and 0 <= uvh[0, 0] < RS.IMG and 0 <= uvh[0, 1] < RS.IMG, "the grasp site is not in view of its hand camera"

# 2. frame conventions (facts stated in the prompt)
R = np.array(o.state["right_hand_R"])
print("start hand_R columns (palm normal, +y, finger direction):", R[:, 0].round(2), R[:, 1].round(2), R[:, 2].round(2))
for name, rpy in (("yaw +0.5", (0.5, 0, 0)), ("pitch +0.5", (0, 0.5, 0)), ("roll +1.2", (0, 0, 1.2)), ("roll -1.2", (0, 0, -1.2))):
    Rr = np.array(call(op="fk", side="right", arm_q=call(op="ik", side="right", pos=[0.6, -0.2, 0.3], rpy=rpy)["arm_q"])["hand_R"])
    print(f"  {name}: palm normal {Rr[:, 0].round(2)}, +y axis {Rr[:, 1].round(2)}, fingers {Rr[:, 2].round(2)}")
tips = np.array(o.state["right_fingertips_m"])
print("open-hand fingertips (hand frame):", tips.round(3).tolist())
m, d = env.model, env.data
hb = env.hand_body["right"]; Rb = d.xmat[hb].reshape(3, 3); pb = d.xpos[hb]
site_local = Rb.T @ (d.site_xpos[env.grasp_site["right"]] - pb)
tip_body = m.body("benchhand_right_native_right_index_DP").id
print("grasp site in the MuJoCo hand body frame:", site_local.round(4), "| index distal link origin there:", (Rb.T @ (d.xpos[tip_body] - pb)).round(4),
      "| index tip in the fingertip frame:", tips[1].round(4))
try:
    hm = svc._fp().rt.hmap["right"]; print("fingertip-frame offset from the MuJoCo hand body frame (off_mj):", np.round(np.asarray(hm.off_mj, float), 4))
except Exception as e:
    print("off_mj not available:", e)
cam = m.camera(svc.mod.CAM_NAMES["right_cam"]).id
print("right_cam position in the hand body frame:", (Rb.T @ (d.cam_xpos[cam] - pb)).round(4), "| table top z:", round(env.table_top_z(), 4))

# 3. IK, straight-line move, guarded descent onto the table
sol = call(op="ik", side="right", pos=[0.55, -0.25, 0.30], rpy=[0, 0, 0]); print("ik:", {k: v for k, v in sol.items() if k != "arm_q"})
assert sol["reachable"]
r = call(op="move_cartesian", side="right", pos=[0.55, -0.25, 0.30], rpy=[0, 0, 0], duration=2.0, note="check: straight line"); print("move_cartesian:", r["report"], r["grasp_site"])
assert r["completed"] and np.linalg.norm(np.array(r["grasp_site"][:3]) - [0.55, -0.25, 0.30]) < 0.02
r = call(op="move_cartesian", side="right", pos=[0.55, -0.25, -0.15], rpy=[0, 0.6, 0], duration=6.0, note="check: guarded descent",
         stop_on={"fingertip_force": {"right": 1.0}})
print("guarded descent:", r["report"], "| site z", r["grasp_site"][2], "| contacts:", [c for c in svc.contacts()])
assert r["stopped"] and "fingertip force" in r["stopped"], "the guarded move did not stop on contact"
assert any(c["touching"].startswith("table") for c in svc.contacts()), "no named contact with the table"
r = call(op="move_cartesian", side="right", pos=[0.55, -0.25, 0.30], rpy=[0, 0, 0], duration=2.0)
r = call(op="move_cartesian", side="right", pos=[1.6, -0.25, 0.30], rpy=[0, 0, 0], duration=3.0); print("unreachable line:", r["report"])
assert r["stopped"] and "not reachable" in r["stopped"]
r = call(op="command", targets={"right_hand": [0.3] * 22}, duration=100.0); print("long command:", r["report"])
assert any("duration limited" in c for c in r["clamped"])
print("bad stop_on ->", err(op="command", targets={}, duration=0.1, stop_on={"nope": 1}))
far = call(op="ik", side="right", pos=[0.45, 0.25, 0.45], rpy=[1.2, 0.3, 0.0], q0=[2.5, 1.5, 2.5, -0.2, 2.5, 3.5, 2.5]); print("ik from a bad start:", {k: v for k, v in far.items() if k != "arm_q"})

# 4. exact replay of the step log (the viewer's procedure) for the first practice episode
q_live = d.qpos.copy()
entries = [json.loads(l) for l in open(out / "steps.jsonl")]
from dexicl import force_control as FC
env2 = RS.make_env(render=False); env2.reset(seed=201, side="right")
trk2 = FC.Tracker(env2)
tg = {s: {"arm": env2.data.qpos[env2.arm_qadr[s]].copy(), "hand": np.zeros(22)} for s in A.SIDES}
for e in entries:
    if "force_targets" in e: trk2.set_targets(e["force_targets"])
    if "cmd" not in e: continue
    goal = {s: {"arm": np.asarray(e["cmd"][f"{s}_arm"], float), "hand": np.asarray(e["cmd"][f"{s}_hand"], float)} for s in A.SIDES}
    n = int(e["ticks"])
    for i in range(n):
        a0 = {s: {k: tg[s][k] + (i / n) * (goal[s][k] - tg[s][k]) for k in ("arm", "hand")} for s in A.SIDES}
        a1 = {s: {k: tg[s][k] + ((i + 1) / n) * (goal[s][k] - tg[s][k]) for k in ("arm", "hand")} for s in A.SIDES}
        FC.step_tick(env2, a0, a1, svc.substeps, trk2)
    tg = goal
dev = float(np.abs(env2.data.qpos - q_live).max()); print(f"replay of {sum('cmd' in e for e in entries)} logged motions: max |qpos difference| = {dev:.2e}")
assert dev < 1e-6, "the step log does not replay exactly"
del env2, q_live, trk2
import gc; gc.collect()

# 5. phases, feedback, survival of errors
print("score:", call(op="score")["feedback"])
r = call(op="reset"); print("reset ->", r["message"].replace("\n", " | ")); assert r["phase"] == "practice" and r["episode"] == 2
orig_metrics = env.metrics
env.metrics = lambda: (_ for _ in ()).throw(RuntimeError("injected scoring failure"))
r = call(op="done", summary="check", hindsight=""); print("done with a failing scorer ->", r["message"].replace("\n", " | ")[:200]); assert r["episode"] == 3
svc.env.metrics = orig_metrics
orig_reset = svc.env.reset; state = {"n": 0}
def bad_reset(*a, **k):
    state["n"] += 1
    raise RuntimeError("injected reset failure")
svc.env.reset = bad_reset
old_id = id(env)
if env.renderer is not None: env.renderer.close()
del env, m, d, orig_metrics, orig_reset; gc.collect()               # the login node's memory cap: do not hold two scenes
r = call(op="reset", same=True); print("reset with a failing simulator ->", r["message"].replace("\n", " | ")[:160], "| scene rebuilt:", id(svc.env) != old_id)
assert state["n"] == 1 and id(svc.env) != old_id and r["episode"] == 4
r = call(op="start_test"); print("start_test ->", r["message"].replace("\n", " | ")); assert r["phase"] == "test" and r["test_episode"] == 1
print("reset in test ->", err(op="reset")); print("score in test ->", err(op="score"))
r = call(op="command", targets={"right_hand": [0.2] * 22}, duration=30.0)
r = call(op="command", targets={"right_hand": [0.0] * 22}, duration=30.0); print("time budget ->", r.get("message", r["report"]).replace("\n", " | ")[:200])
assert r["ended"], "the test episode did not end when its time ran out"
print("after the end ->", err(op="command", targets={}, duration=0.1))
res = json.loads((out / "result.json").read_text())
print("result.json:", {k: res[k] for k in ("episode_seeds", "episode_phase", "episode_reason", "episode_success", "test_seeds", "test_success", "practice_sim_time", "episode_wall_s", "success")})
assert res["episode_phase"] == ["practice"] * 4 + ["test"] and res["test_seeds"] == [1]
print("AGENT_HARNESS_OK")
