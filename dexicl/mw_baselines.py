"""Nearest-demo replay baseline for the microwave task: for each test seed, replay the chunked targets of the demo whose
layout (hot dog xy, then table height) is closest, through MicrowaveEnv, and stage-score it. Zero VLM tokens.
Usage: python -m dexicl.mw_baselines --seeds 1 2 3 4 5 6  -> runs/mw_baselines.json"""
import argparse, json, os
from pathlib import Path
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["DEXICL_TASK"] = "microwave"
from dexicl.mw_env import MicrowaveEnv, sample_layout  # noqa: E402
from dexicl import actions as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "data" / "demos_microwave"


def nearest_demo(layout, demos):
    def dist(d):
        l = d["meta"]["layout"]
        return np.hypot(*(np.array(l["hot_dog_xy"]) - np.array(layout["hot_dog_xy"]))) + 0.5 * abs(l["table_dh"] - layout["table_dh"])
    return min(demos, key=dist)


def replay(env, seed, demo):
    env.reset(seed=seed)
    z0 = env.object_pos()[2]
    st = {"door_open_max": 0.0, "hot_dog_lift_max": 0.0, "inside_ever": False}
    def cb(e):
        st["door_open_max"] = max(st["door_open_max"], -e.door_angle())
        st["hot_dog_lift_max"] = max(st["hot_dog_lift_max"], float(e.object_pos()[2] - z0))
        st["inside_ever"] = st["inside_ever"] or e.hot_dog_inside()
    for s in demo["steps"]:
        env.execute(A.dict_to_vec(s["action"]["targets"], default=env.cmd), frame_cb=cb)
    env.settle(1.0); cb(env)
    return {"seed": seed, "demo": demo["meta"]["scene"], "success": env.success(), "door_opened": st["door_open_max"] > 0.5,
            "lifted": st["hot_dog_lift_max"] > 0.05, "inside": st["inside_ever"], "pressed": bool(env.pressed),
            "door_open_max": round(st["door_open_max"], 3), "hot_dog_lift_max": round(st["hot_dog_lift_max"], 3),
            "layout": sample_layout(seed), "demo_layout": demo["meta"]["layout"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--out", default=str(ROOT / "runs" / "mw_baselines.json"))
    a = ap.parse_args()
    demos = [json.loads((d / "demo.json").read_text()) for d in sorted(DEMO_DIR.iterdir()) if (d / "demo.json").exists()]
    env = MicrowaveEnv(render=False)
    rows = []
    for seed in a.seeds:
        r = replay(env, seed, nearest_demo(sample_layout(seed), demos))
        rows.append(r)
        print(seed, r["demo"], "success" if r["success"] else "fail", {k: r[k] for k in ("door_opened", "lifted", "inside", "pressed")},
              "hot dog offset %.3f m, dh diff %.3f" % (np.hypot(*(np.array(r["layout"]["hot_dog_xy"]) - np.array(r["demo_layout"]["hot_dog_xy"]))), r["layout"]["table_dh"] - r["demo_layout"]["table_dh"]))
    n = len(rows)
    summary = {k: sum(r[k] for r in rows) for k in ("success", "door_opened", "lifted", "inside", "pressed")}
    Path(a.out).write_text(json.dumps({"rows": rows, "summary": summary, "n": n}, indent=1))
    print("summary", summary, "of", n)
