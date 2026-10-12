"""Non-VLM baselines on the test seeds: scripted expert (upper bound) and nearest-demo open-loop replay."""
import argparse, json, os
from pathlib import Path
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
from dexicl.env import SharpaBimanualEnv  # noqa: E402
from dexicl.scripted import ScriptedExpert  # noqa: E402
from dexicl.demos import load_demos  # noqa: E402
from dexicl import actions as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def side_for(seed):
    return "right" if seed % 2 == 1 else "left"


def run_scripted(env, seed, side):
    env.reset(seed=seed, side=side)
    for vec, _ in ScriptedExpert(env, side).plan():
        env.execute(vec)
    env.settle(1.0)
    return env.metrics()


def run_replay(env, seed, side, demos):
    """Replay the action sequence of the demo (same side) whose initial object position is closest."""
    env.reset(seed=seed, side=side)
    init = np.array(env.object_init[:2])
    best = min(demos, key=lambda d: np.linalg.norm(np.array(d["json"]["meta"]["object_init"][:2]) - init))
    for st in best["json"]["steps"]:
        env.execute(A.dict_to_vec(st["action"]["targets"], default=env.cmd))
    env.settle(1.0)
    m = env.metrics()
    m["demo_seed"] = best["seed"]
    m["demo_init_dist"] = float(np.linalg.norm(np.array(best["json"]["meta"]["object_init"][:2]) - init))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--demo-dir", default=str(ROOT / "data" / "demos"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "baselines.json"))
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    a = ap.parse_args()
    env = SharpaBimanualEnv(render=False)
    res = {"scripted": {}, "replay": {}}
    for seed in a.seeds:
        side = side_for(seed)
        res["scripted"][seed] = run_scripted(env, seed, side)
        for k in a.ks:
            demos = load_demos(a.demo_dir, k, exclude_seed=seed, side=side)
            res["replay"].setdefault(k, {})[seed] = run_replay(env, seed, side, demos)
    summary = {"scripted_sr": np.mean([r["success"] for r in res["scripted"].values()])}
    for k in a.ks:
        summary[f"replay_k{k}_sr"] = float(np.mean([r["success"] for r in res["replay"][k].values()]))
    res["summary"] = summary
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(summary, indent=1))
    for k in a.ks:
        print(f"replay k={k}:", {s: (r["success"], round(r["demo_init_dist"], 3)) for s, r in res["replay"][k].items()})
