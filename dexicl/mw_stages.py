"""Stage-wise progress of a microwave trial by deterministic replay of its logged move_to targets.
Writes <trial>/stages.json: door_open_max (rad), hot_dog_lift_max (m above its start), inside_ever, pressed, success.
Usage: python -m dexicl.mw_stages runs/mw_pilot/k3_s1 [more trial dirs]"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["DEXICL_TASK"] = "microwave"
from dexicl.mw_env import MicrowaveEnv  # noqa: E402
from dexicl import actions as A  # noqa: E402


def stages(trial_dir, env=None):
    tdir = Path(trial_dir)
    t = json.loads((tdir / "trial.json").read_text())
    steps = [json.loads(l) for l in open(tdir / "steps.jsonl")] if (tdir / "steps.jsonl").exists() else []
    env = env or MicrowaveEnv(render=False)
    env.reset(seed=t["seed"])
    z0 = env.object_pos()[2]
    st = {"door_open_max": 0.0, "hot_dog_lift_max": 0.0, "inside_ever": False, "grasp_calls": 0}
    def cb(e):
        st["door_open_max"] = max(st["door_open_max"], -e.door_angle())
        st["hot_dog_lift_max"] = max(st["hot_dog_lift_max"], float(e.object_pos()[2] - z0))
        st["inside_ever"] = st["inside_ever"] or e.hot_dog_inside()
    for s in steps:
        if "rejected" in s:
            continue
        env.execute(A.dict_to_vec(s["targets"], default=env.cmd), frame_cb=cb)
    env.settle(1.0); cb(env)
    out = {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}, "pressed": bool(env.pressed),
           "success": env.success(), "door_opened": st["door_open_max"] > 0.5, "lifted": st["hot_dog_lift_max"] > 0.05,
           "calls": len(steps), "reason": (t.get("sim") or {}).get("reason")}
    (tdir / "stages.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    env = MicrowaveEnv(render=False)
    for d in sys.argv[1:]:
        print(d, stages(d, env))
