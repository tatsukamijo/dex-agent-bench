"""One exploration episode through the YAM backend with no agent: start, status, observe, hold, a small move, a pixel
lookup, evaluate. Run on a GPU node from the harness root with its host Python:
    PYTHONPATH=. runtime/envs/host/bin/python <this file> <session>/operator-input.json [layout=0] [formal 0|1]"""
import json, sys, time
from pathlib import Path

from services.benchmarks import benchmark
from services.controller.config import Configuration, with_task_timeouts

config = with_task_timeouts(Configuration.from_dict(json.loads(Path(sys.argv[1]).read_text())))
layout = int(sys.argv[2]) if len(sys.argv) > 2 else 0
formal = bool(int(sys.argv[3])) if len(sys.argv) > 3 else False
backend = benchmark("yam").backend(config)


def short(value, depth=0):
    if isinstance(value, dict):
        return {k: short(v, depth + 1) for k, v in value.items()} if depth < 3 else f"<dict {len(value)}>"
    if isinstance(value, list):
        return value if len(value) <= 8 and all(not isinstance(v, (list, dict)) for v in value) else f"<list {len(value)}>"
    return value


try:
    t = time.time()
    packet, images = backend.start(formal=formal, seed=layout)
    print("START", round(time.time() - t, 1), "s", json.dumps(short(packet), default=str)[:3000])
    print("IMAGES", [(i.get("name") or i.get("camera"), i.get("mime_type") or i.get("mimeType"), len(i.get("data", b""))) if isinstance(i, dict) else type(i).__name__ for i in images])
    status, _ = backend.call("yam_status", {})
    print("STATUS", json.dumps(short(status), default=str)[:3000])
    obs, images = backend.call("yam_observe", {})
    state = obs["state"]; step_id = obs["step_id"]
    print("OBSERVE keys", sorted(obs), "state", len(state), "left tool", [round(v, 3) for v in state[:7]], "right tool", [round(v, 3) for v in state[29:36]])
    t = time.time(); r, _ = backend.call("yam_hold", {"steps": 5})
    print("HOLD", round(time.time() - t, 1), "s", json.dumps(short(r), default=str)[:1200])
    row, _ = backend.call("yam_rotation_math", {"operation": "row_from_state", "state": r.get("state") or state})
    base = row["row"]; rows = []
    for k in range(1, 21):                                   # right tool point up 4 cm, right index knuckle to 0.5 rad
        q = list(base); q[30] += 0.002 * k; q[34 + 5] = 0.025 * k; rows.append(q)
    t = time.time(); r, _ = backend.call("yam_step", {"actions": rows})
    after = r["state"]
    print("STEP", round(time.time() - t, 1), "s; transition", json.dumps(short(r.get("transition")), default=str)[:800])
    print("  right tool z", round(base[30], 4), "->", round(after[31], 4), "(commanded +0.040); joint", round(after[36 + 5], 3), "(commanded 0.5)")
    obs, _ = backend.call("yam_observe", {})
    if config.observation_profile == "rgbd":
        p, _ = backend.call("yam_pixel_to_position", {"observation_step_id": obs["step_id"], "selections": [{"camera": "top", "u": 320, "v": 200}, {"camera": "wrist_right", "u": 320, "v": 180}]})
        print("PIXEL", json.dumps(short(p), default=str)[:1200])
    e = backend.evaluate()
    print("EVALUATE", json.dumps(short(e if not isinstance(e, tuple) else e[0]), default=str)[:1500])
finally:
    backend.close()
    print("CLOSED; results under", config.root / "results" if (config.root / "results").exists() else list(config.root.iterdir()))
