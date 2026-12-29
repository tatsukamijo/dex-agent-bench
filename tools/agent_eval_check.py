"""Check of the policy-evaluation path of dexicl.run_agent_trial without an agent: runs a policy file on held-out layouts
exactly as a trial does (gated robot server, container, clients/mujoco/run_policy.py --eval) and prints the result.

    DEXICL_TASK=pick python tools/agent_eval_check.py OUT_DIR [POLICY.py] [seed ...]
Default policy: dexicl/ref_policies/pick.py (the reference solution through the agent's API).
"""
import json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("DEXICL_TASK", "pick")
from dexicl import run_agent_trial as T

out = Path(sys.argv[1]).resolve()
policy = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "dexicl" / "ref_policies" / "pick.py"
seeds = [int(x) for x in sys.argv[3:]] or [101, 103]
if out.exists(): shutil.rmtree(out)
ws = out / "ws"; ws.mkdir(parents=True)
shutil.copy(policy, ws / "policy.py")
switches = {k: os.environ.get(k, v) for k, v in T.SERVER_SWITCHES.items()}
base_env = {**os.environ, **switches, "DEXICL_TASK": T.TASK, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"), "PYTHONPATH": str(ROOT)}
binds = sum((["--bind", f"{p}:/workspace/robot_model/{n}:ro"] for n, p in T.ROBOT_MODEL.items() if p.exists()), [])
res = T.evaluate_policy(out, ws, "right", seeds, 120.0, 300.0, base_env, binds, {"task": T.TASK, "side": "right", "model": "reference policy", "backend": "none"})
print(json.dumps(res, indent=1))
for f in sorted((out / "eval" / "ws" / "policy_runs").glob("*.log")):
    print("---", f.name); print(f.read_text()[-800:])
print("stderr:", (out / "eval" / "runner_stderr.txt").read_text()[-600:])
print("AGENT_EVAL_DONE", res["success"])
