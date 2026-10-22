"""Run the scripted pick experts over seeds, record videos and report the task metrics (feasibility check / demo source).

    DEXICL_TASK=pick python -m dexicl.pick_check --strategy side --seeds 1 2 3 4 5 6 --out outputs/pick_check/side
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import imageio
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("DEXICL_TASK", "pick")
from dexicl.pick_env import PickEnv  # noqa: E402
from dexicl.pick_scripted import PickExpert  # noqa: E402
from dexicl.mw_env import CONTROL_DT  # noqa: E402


def run(env, seed, side, strategy, out, video=True):
    out.mkdir(parents=True, exist_ok=True)
    env.reset(seed=seed, side=side)
    ex = PickExpert(env, side, strategy)
    frames, log = [], []
    cb = (lambda e: frames.append(np.concatenate([e.render("front_cam"), e.render(f"{side}_cam")], axis=1))) if video else None
    for i, (vec, note) in enumerate(ex.plan()):
        rep = env.execute(vec, frame_cb=cb)
        m = env.metrics()
        log.append({"call": i + 1, "note": note, "n_steps": rep["n_steps"], "approver": rep["approver"],
                    "clearance": m["clearance"], "held": m["held"], "forces": env.fingertip_forces(side),
                    "eef": env.eef_state(side).round(3).tolist(), "object_pos": m["object_pos"]})
    env.settle(1.0)
    m = env.metrics()
    if video:
        for _ in range(10):
            cb(env)
        imageio.mimwrite(out / f"s{seed}_{side}.mp4", frames, fps=int(round(1 / CONTROL_DT)), codec="libx264", quality=7,
                         pixelformat="yuv420p", macro_block_size=1)
        Image.fromarray(env.observe()["composite"]).save(out / f"s{seed}_{side}_final.png")
    (out / f"s{seed}_{side}.json").write_text(json.dumps({"seed": seed, "side": side, "strategy": strategy, "object_init": env.object_init,
                                                          "metrics": m, "log": log}, indent=1))
    return m, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="side", choices=("side", "top"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    env = PickEnv()
    rows = []
    for seed in a.seeds:
        side = "right" if seed % 2 == 1 else "left"
        m, log = run(env, seed, side, a.strategy, out, video=not a.no_video)
        rows.append((seed, side, m["success"], m["clearance"], m["max_clearance"], m["held"], m["upright"], sum(l["n_steps"] for l in log), len(log)))
        print(f"seed {seed} {side:5s} success={m['success']} clearance={m['clearance']:.3f} max={m['max_clearance']:.3f} held={m['held']} "
              f"upright={m['upright']} steps={rows[-1][7]} calls={len(log)} approver={[l['approver'] for l in log if l['approver']]}", flush=True)
    print(f"{a.strategy}: SUCCESS {sum(r[2] for r in rows)}/{len(rows)}")
    print("PICK_CHECK_DONE")
