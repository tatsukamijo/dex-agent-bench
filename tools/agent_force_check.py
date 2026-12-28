"""Check of the fingertip force controller (dexicl.force_control) on the pick task, in one process, no agent.

Brings the right hand over the can with the thumb out as a post (the reference grasp), then closes the fingers by force
target instead of by joint target, prints how the measured fingertip forces follow 3 N and then 6 N targets, lifts, and
replays the log to confirm it is exact with the force loop running.

    DEXICL_TASK=pick MUJOCO_GL=egl python tools/agent_force_check.py OUT_DIR
"""
import json, os, sys
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    if f.is_file(): f.unlink()
os.environ.setdefault("DEXICL_TASK", "pick")
os.environ.update({"DEXICL_TRIAL_DIR": str(out), "DEXICL_SIDE": "right", "DEXICL_PRACTICE_SIM_TIME": "0", "DEXICL_EPISODE_SEEDS": "3", "DEXICL_EPISODE_SIM_TIME": "120"})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from dexicl import robot_server as RS, force_control as FC, actions as A

svc = RS.RobotService(); env = svc.env
np.set_printoptions(precision=2, suppress=True)


def call(**req):
    r = svc.handle(req); assert "error" not in r, (req.get("op"), r); return r


side = "right"; rpy = (0.0, 0.1, 0.0)
c = env.object_pos().copy()                                   # privileged can centre: this check is about the controller, not perception
open_tips = np.array(call(op="joints_to_tips", side=side, hand_q=[0.0] * 22)["fingertips_m"])
pre_tips = open_tips.copy(); pre_tips[0] = [0.11, 0.02, 0.04]
pre = call(op="tips_to_joints", side=side, tips=pre_tips.tolist())["hand_q"]
R = np.array(call(op="fk", side=side, arm_q=call(op="ik", side=side, pos=(c + [0, 0, 0.15]).tolist(), rpy=rpy)["arm_q"])["hand_R"])
site = c + R @ (np.array([0.05, 0.0, 0.06]) - np.array([0.075, 0.008, 0.078]))
call(op="move_cartesian", side=side, pos=(site + [0, 0, 0.13]).tolist(), rpy=rpy, duration=5.0, hand=pre)
r = call(op="move_cartesian", side=side, pos=site.tolist(), rpy=rpy, duration=4.0, stop_on={"fingertip_force": {side: {"thumb": 3.0}}})
if r["stopped"]:
    g = r["grasp_site"]; call(op="move_cartesian", side=side, pos=[g[0], g[1], g[2] + 0.015], rpy=rpy, duration=1.0)
print("hand placed; can at", env.object_pos().round(3), "forces", {k: round(v, 1) for k, v in env.fingertip_forces(side).items()})

rows = []
for target in (3.0, 6.0):
    call(op="set_fingertip_force", side=side, forces={"index": target, "middle": target, "ring": target})
    for k in range(50):                                       # 5 s in 0.1 s pieces
        call(op="command", targets={}, duration=0.1)
        st = svc.tracker.status(side); raw = env.fingertip_forces(side)
        rows.append((target, [raw[f] for f in ("index", "middle", "ring")], [st[f]["curl"] for f in ("index", "middle", "ring")]))
        if k in (4, 9, 14, 19, 24, 29, 39, 49):
            print(f"target {target:.0f} N  t={0.1 * (k + 1):.1f} s  measured index/middle/ring {np.round(rows[-1][1], 2)}  curl {np.round(rows[-1][2], 2)}  thumb {raw['thumb']:.1f} N  can {env.object_pos().round(3)}")
    tail = np.array([r_[1] for r_ in rows[-10:]])
    print(f"  last 1 s: mean {tail.mean(0).round(2)}  std {tail.std(0).round(2)}  (target {target:.0f} N)")
    assert np.all(np.abs(tail.mean(0) - target) < 0.35 * target), "the fingertip forces did not settle near the target"
print("state entry:", svc.state()[f"{side}_force_control"])
# a balanced grip for the lift: the thumb pad opposing the three fingers (the thumb closes until its pad meets the can)
call(op="set_fingertip_force", side=side, forces={"thumb": 9.0, "index": 3.0, "middle": 3.0, "ring": 3.0})
for k in range(6):
    call(op="command", targets={}, duration=0.5)
st = svc.tracker.status(side); print("balanced grip:", {f: (st[f]["measured_N"], st[f]["curl"], st[f]["contact"]) for f in st}, "can", env.object_pos().round(3))
g = env.eef_state(side)
for k in range(1, 11):                                        # lift 20 cm in ten pieces, watching the grip
    call(op="move_cartesian", side=side, pos=[g[0], g[1], g[2] + 0.02 * k], rpy=rpy, duration=0.5, note="lift with the force loop holding the grip" if k == 1 else "")
    st = svc.tracker.status(side)
    print(f"  lift {2 * k:2d} cm: measured {[st[f]['measured_N'] for f in st]} curl {[st[f]['curl'] for f in st]} can z {env.object_pos()[2]:.3f} contacts",
          sorted({(c['link'], c['touching']) for c in svc.contacts() if c['side'] == side}))
m = env.metrics(); st = svc.tracker.status(side)
print("after the lift:", {k: m[k] for k in ("clearance", "held", "success")}, "| forces", {f: st[f]["measured_N"] for f in st})
assert m["success"], "the can was not held through the lift"

# exact replay with the force loop
q_live = env.data.qpos.copy()
env2 = RS.make_env(render=False); env2.reset(seed=3, side=side); trk = FC.Tracker(env2)
tg = {s: {"arm": env2.data.qpos[env2.arm_qadr[s]].copy(), "hand": np.zeros(22)} for s in A.SIDES}
for e in (json.loads(l) for l in open(out / "steps.jsonl")):
    if "force_targets" in e: trk.set_targets(e["force_targets"])
    if "cmd" not in e: continue
    goal = {s: {"arm": np.asarray(e["cmd"][f"{s}_arm"], float), "hand": np.asarray(e["cmd"][f"{s}_hand"], float)} for s in A.SIDES}
    n = int(e["ticks"])
    for i in range(n):
        a1 = {s: {k: tg[s][k] + ((i + 1) / n) * (goal[s][k] - tg[s][k]) for k in ("arm", "hand")} for s in A.SIDES}
        FC.step_tick(env2, None, a1, svc.substeps, trk)
    tg = goal
dev = float(np.abs(env2.data.qpos - q_live).max()); print(f"replay with the force loop: max |qpos difference| = {dev:.2e}")
assert dev < 1e-6
call(op="set_fingertip_force", side=side, forces=None); call(op="command", targets={}, duration=0.5)
print("released: forces", {k: round(v, 1) for k, v in env.fingertip_forces(side).items()}, "held", env.metrics()["held"])
print("AGENT_FORCE_OK")
