"""Checks of dexicl.dexsuite_env on one DexSuite task: pose calibration, finger order, timing, and one episode through
the MCP tools. Usage: DEXICL_TASK=ds_open_safe python tools/dexsuite_check.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DEXICL_TRIAL_DIR", str(out / "trial"))
from dexicl import actions as A
from dexicl.tasks import make_env

t = time.time(); e = make_env(); print("BUILD", round(time.time() - t, 1), flush=True)
t = time.time(); obs = e.reset(seed=1); print("RESET", round(time.time() - t, 1), flush=True)
Image.fromarray(obs["composite"]).save(out / "reset.png"); print(obs["text"], flush=True)
print("calib slide_offset", e.slide_offset.round(4), "mount\n", e.mount.round(3), flush=True)

# 1. pose tracking: (dx, dy, dz, yaw, pitch, roll) relative to the start command
res = []
for k, d in enumerate([(0.05, 0, -0.05, 0, 0, 0), (0, 0.1, 0, 0.6, 0, 0), (0, 0, 0, 0, 0.8, 0), (0, 0, 0, 0, 0, 1.2),
                       (0, 0, -0.1, 0.5, 0.6, -0.8), (0, 0, 0, 0, 1.5, 0)]):
    tgt = e.cmd.copy(); tgt[:6] = e.cmd[:6] if k == 0 else tgt[:6]
    base = e.cmd.copy()
    tgt[:3] = base[:3] + np.array(d[:3]); tgt[3:6] = np.array(d[3:])
    t = time.time(); rep = e.execute(tgt); dt = time.time() - t
    e.settle(0.5); m = e.eef_state()
    ep = np.linalg.norm(m[:3] - e.cmd[:3]) * 100; ea = np.abs(m[3:6] - e.cmd[3:6]).max()
    res.append(dict(target=np.round(e.cmd[:6], 3).tolist(), measured=np.round(m, 3).tolist(), pos_err_cm=round(ep, 2), ang_err_rad=round(float(ea), 3),
                    s_per_harness_step=round(dt / rep["n_steps"], 3), approver=rep["approver"]))
    print("POSE", res[-1], "|", e.hand_pose_words(), flush=True)
    Image.fromarray(e.observe()["composite"]).save(out / f"pose{k}.png")

# 2. finger order: raise one harness joint at a time and see which measured joint follows
e.reset(seed=1)
for j in ("thumb_CMC_FE", "index_PIP", "ring_MCP_FE", "pinky_CMC", "thumb_IP"):
    i = A.HAND_JOINTS.index(j); tgt = e.cmd.copy(); tgt[6:] = 0; tgt[6 + i] = min(1.0, A.HAND_JOINT_RANGE[j][1])
    e.execute(tgt); e.settle(0.5); q = e._finger_q()
    print("FINGER", j, "-> largest measured:", A.HAND_JOINTS[int(np.argmax(np.abs(q)))], round(float(q[i]), 3), flush=True)
Image.fromarray(e.observe()["composite"]).save(out / "fingers.png")

# 3. one episode through the MCP tools
from dexicl import mcp_server as S
names = sorted(t.name for t in S.mcp._tool_manager.list_tools()); print("TOOLS", names)
S.STATE["env"] = None
tg = {n: float(v) for n, v in zip(A.DIM_NAMES, S.env().cmd)}; tg["right_z"] -= 0.05
blocks = S.move_to(tg, "check"); print("MOVE_TO", str(blocks[0])[:600])
blocks = S.done("check", "none"); print("DONE", [str(b)[:300] for b in blocks][:2])
print("RESULT", (Path(os.environ["DEXICL_TRIAL_DIR"]) / "result.json").read_text()[:600])
json.dump(res, open(out / "pose_check.json", "w"), indent=1)
print("ALL CHECKS RAN")
