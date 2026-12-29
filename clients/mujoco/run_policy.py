"""Run a policy file episode by episode, the way the evaluator does.

A policy file defines `run(robot)`: it is called once per episode with a connected robot.Robot on a freshly reset scene and
must perform the task from start to finish using only what it reads from the robot (no stored object positions: the
layout is different every time). It may return when it is finished or call robot.done(); either way the scene is scored
as it is at that moment. Each episode runs in its own Python process: a crash or a timeout loses that episode only.

    python3 /workspace/client/run_policy.py                 # practice phase: 3 fresh practice layouts, prints each score
    python3 /workspace/client/run_policy.py --episodes 5 --policy /workspace/policy.py --timeout 600

The evaluator runs this same file with --eval after the session (held-out layouts, no feedback).
"""
import argparse, json, os, subprocess, sys, time

CHILD = r"""
import importlib.util, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[1])))
from robot import Robot
spec = importlib.util.spec_from_file_location("policy", sys.argv[1]); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
r = Robot()
try:
    mod.run(r)
finally:
    try: r.close()
    except Exception: pass
"""


def run_child(policy, timeout, log_path):
    env = {k: v for k, v in os.environ.items() if k != "DEXICL_RUNNER_KEY"}
    t0 = time.time()
    with open(log_path, "w") as log:
        p = subprocess.Popen([sys.executable, "-u", "-c", CHILD, policy], stdout=log, stderr=subprocess.STDOUT, env=env,
                             cwd=os.path.dirname(os.path.abspath(policy)))
        try:
            rc = p.wait(timeout=timeout); timed_out = False
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(); rc, timed_out = -9, True
    tail = open(log_path, errors="replace").read()[-1500:]
    return {"returncode": rc, "timed_out": timed_out, "wall_s": round(time.time() - t0, 1), "log_tail": tail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="/workspace/policy.py")
    ap.add_argument("--episodes", type=int, default=3, help="practice mode: number of fresh practice layouts to run")
    ap.add_argument("--timeout", type=float, default=600.0, help="wall-clock seconds per episode")
    ap.add_argument("--log-dir", default=None, help="where the per-episode output of the policy goes (default: next to the policy)")
    ap.add_argument("--eval", action="store_true", help="evaluator mode (needs the evaluator's key)")
    a = ap.parse_args()
    from robot import Robot
    log_dir = a.log_dir or os.path.join(os.path.dirname(os.path.abspath(a.policy)), "policy_runs")
    os.makedirs(log_dir, exist_ok=True)
    if not os.path.exists(a.policy):
        print(json.dumps({"error": f"no policy file at {a.policy}"})); return 2
    rows = []
    if a.eval:
        key = os.environ["DEXICL_RUNNER_KEY"]
        ep = 0
        while True:
            ep += 1
            row = {"episode": ep, **run_child(a.policy, a.timeout, os.path.join(log_dir, f"eval_e{ep:02d}.log"))}
            r = Robot(); b = r.budget()
            if not b.get("ended") and not b.get("waiting"):
                try:
                    r.done("ended by the evaluator: the policy returned, crashed or timed out", "")   # scored as the scene is
                except RuntimeError as e:
                    row["end_error"] = str(e)
                b = r.budget()
            rows.append(row); print(json.dumps(row), flush=True)
            if b.get("ended"):
                r.close(); break
            r._call({"op": "advance", "key": key}); r.close()
        return 0
    for ep in range(1, a.episodes + 1):
        r = Robot(); b = r.budget()
        if b.get("phase") != "practice":
            print("the practice phase is over: nothing to run"); r.close(); return 1
        r.reset(); r.close()
        row = {"episode": ep, **run_child(a.policy, a.timeout, os.path.join(log_dir, f"practice_e{ep:02d}.log"))}
        r = Robot(); b = r.budget()
        row["score"] = r.score() if b.get("phase") == "practice" else None
        row["practice_sim_time_left"] = b.get("sim_time_left"); r.close()
        rows.append(row)
        print(f"episode {ep}: score {json.dumps(row['score'])}  returncode {row['returncode']}" + ("  TIMED OUT" if row["timed_out"] else "")
              + f"  wall {row['wall_s']} s  practice time left {row['practice_sim_time_left']} s", flush=True)
        if row["returncode"] != 0:
            print("--- end of the policy's output ---\n" + row["log_tail"], flush=True)
    ok = [bool((r_["score"] or {}).get("success")) for r_ in rows]
    print(f"policy succeeded in {sum(ok)} of {len(ok)} practice episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
