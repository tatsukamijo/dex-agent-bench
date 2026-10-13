"""Record expert demonstrations with the scripted policy and format them as prompt content blocks."""
import argparse, json, os, shutil
from pathlib import Path
import numpy as np
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")
from dexicl.env import SharpaBimanualEnv, CAMERAS  # noqa: E402
from dexicl.tasks import CAMERA_LABEL  # noqa: E402
from dexicl.scripted import ScriptedExpert  # noqa: E402
from dexicl import actions as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def record_demo(env, seed, side, out):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    obs = env.reset(seed=seed, side=side)
    ex = ScriptedExpert(env, side)
    steps = []

    def save_obs(obs, idx):
        Image.fromarray(obs["composite"]).save(out / f"obs_{idx:02d}.png")
        for cam in CAMERAS:
            Image.fromarray(obs["images"][cam]).save(out / f"obs_{idx:02d}_{cam}.png")
        return {"step": obs["step"], "text": obs["text"], "state": obs["state"], "object_pos": obs["object_pos"]}

    cur = save_obs(obs, 0)
    for i, (vec, note) in enumerate(ex.plan()):
        rep = env.execute(vec)
        nxt = env.observe(rep["approver"])
        steps.append({"obs": cur, "action": {"targets": A.vec_to_dict(env.cmd), "note": note}, "report": rep})
        cur = save_obs(nxt, i + 1)
    env.settle(1.0)
    final = {"obs": cur, "action": {"done": {"summary": f"Picked up the red can with the {side} hand and placed it upright on the blue target pad.",
                                             "hindsight": "none"}}}
    meta = {"seed": seed, "side": side, "object_init": env.object_init, "instruction": env.instruction, "metrics": env.metrics(),
            "n_steps": len(steps)}
    (out / "demo.json").write_text(json.dumps({"meta": meta, "steps": steps, "final": final}, indent=1))
    return meta


def load_demos(demo_dir, k, exclude_seed=None, side=None, seeds=None):
    """Pick k demos. Preference: same side as the trial, seeds disjoint from the trial seed, ordered by DEMO_ORDER."""
    demo_dir = Path(demo_dir)
    all_demos = []
    for d in sorted(demo_dir.iterdir()):
        if (d / "demo.json").exists():
            j = json.loads((d / "demo.json").read_text())
            if not j["meta"]["metrics"]["success"]:
                continue
            all_demos.append({"dir": d, "seed": j["meta"]["seed"], "side": j["meta"]["side"], "json": j})
    if seeds is not None:
        chosen = [d for s in seeds for d in all_demos if d["seed"] == s and (side is None or d["side"] == side)]
    else:
        same = [d for d in all_demos if (side is None or d["side"] == side) and d["seed"] != exclude_seed]
        chosen = same
    return chosen[:k]


def image_steps(n_steps, max_images):
    """Decision indices that get an image (the final observation always does): all if they fit, else evenly spaced."""
    if max_images is None or n_steps + 1 <= max_images:
        return set(range(n_steps))
    keep = max(1, max_images - 1)
    return {int(round(i * (n_steps - 1) / max(1, keep - 1))) for i in range(keep)}


def demo_blocks(demo, index, img_block, max_images=None):
    j = demo["json"]
    hand = demo["side"] if demo["side"] in ("left", "right") else "both"
    blocks = [{"type": "text", "text": f"\n=== Demonstration {index} (hand: {hand}) ==="}]
    with_img = image_steps(len(j["steps"]), max_images)
    for s_i, st in enumerate(j["steps"]):
        obs = st["obs"]
        blocks.append({"type": "text", "text": f"[Demo {index}, decision {s_i}] " + obs["text"]})
        if s_i in with_img:
            blocks.append({"type": "text", "text": f"cameras {CAMERA_LABEL} (step {obs['step']}):"})
            blocks.append(img_block((demo["dir"] / f"obs_{s_i:02d}.png").read_bytes()))
        act = st["action"]
        blocks.append({"type": "text", "text": "expert move_to(" + json.dumps({"targets": act["targets"], "note": act["note"]}) + ")"
                       + f"\n-> executing move_to over {st['report']['n_steps']} steps ({st['report']['seconds']:.1f}s)"})
    fin = j["final"]
    blocks.append({"type": "text", "text": f"[Demo {index}, final observation] " + fin["obs"]["text"]})
    blocks.append({"type": "text", "text": f"cameras {CAMERA_LABEL} (step {fin['obs']['step']}):"})
    blocks.append(img_block((demo["dir"] / f"obs_{len(j['steps']):02d}.png").read_bytes()))
    blocks.append({"type": "text", "text": "expert done(" + json.dumps(fin["action"]["done"]) + ")\n-> Trial ended (done). Outcome: success."})
    return blocks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "demos"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105, 106])
    ap.add_argument("--sides", nargs="+", default=["right", "left"])
    a = ap.parse_args()
    env = SharpaBimanualEnv()
    for seed in a.seeds:
        for side in a.sides:
            meta = record_demo(env, seed, side, Path(a.out) / f"{side}_s{seed}")
            print(seed, side, "success" if meta["metrics"]["success"] else "FAIL", meta["n_steps"], "steps", meta["object_init"])
