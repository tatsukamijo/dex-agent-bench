"""Render videos: expert demos (what the agent sees in context) and agent rollouts (replayed from logs).
Usage:
  python -m dexicl.video demo data/demos/right_s101 out.mp4
  python -m dexicl.video trial runs/fable_main/k3/s01_right out.mp4
"""
import json, os, sys, textwrap
from pathlib import Path
import numpy as np
import mujoco, imageio
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
from dexicl.tasks import make_env, TASK  # noqa: E402
from dexicl import actions as A  # noqa: E402
if TASK in ("microwave", "pick", "ipad", "assembly", "bottle"):
    from dexicl.mw_env import CAMERAS, composite  # noqa: E402
else:
    from dexicl.env import CAMERAS, composite  # noqa: E402

try:
    FONT = ImageFont.load_default(size=15)
    FONT_S = ImageFont.load_default(size=13)
except TypeError:
    FONT = FONT_S = ImageFont.load_default()
W = 672


class VideoRecorder:
    def __init__(self, env, side, title):
        self.env, self.side, self.title = env, side, title
        self.frames = []
        self.note = ""
        self.call = 0
        self.tp = mujoco.Renderer(env.model, 340, 640)
        self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if TASK in ("microwave", "pick", "ipad", "assembly", "bottle"):
            self.cam.lookat[:] = [-0.35, 0.0, 1.05]; self.cam.distance = 2.1; self.cam.elevation = -28; self.cam.azimuth = 60
        else:
            sgn = -1 if side == "right" else 1
            self.cam.lookat[:] = [0.5, sgn * 0.3, 0.08]; self.cam.distance = 1.15; self.cam.elevation = -28
            self.cam.azimuth = 150 if side == "right" else 210

    def grab(self, env=None):
        env = env or self.env
        imgs = {c: env.render(c) for c in CAMERAS}
        comp = Image.fromarray(composite(imgs, env.step_count))
        self.tp.update_scene(env.data, camera=self.cam)
        tp = Image.fromarray(self.tp.render()).resize((W, int(340 * W / 640)))
        st = env.state_dict()
        sides = ("left", "right") if self.side not in ("left", "right") else (self.side,)
        tips = " | ".join(f"{sd[0].upper()} " + " ".join(f"{k[:2]}{v:.0f}" for k, v in st[f"{sd}_fingertip_force"].items()) for sd in sides)
        bar = Image.new("RGB", (W, 93), (18, 18, 22))   # total frame height must be even for libx264
        d = ImageDraw.Draw(bar)
        d.text((6, 3), f"{self.title}   call {self.call}   t={env.step_count * 0.1:4.1f}s   fingertip N {tips}", fill=(255, 255, 255), font=FONT_S)
        for i, line in enumerate(textwrap.wrap(self.note, 100)[:4]):
            d.text((6, 22 + 17 * i), line, fill=(200, 220, 255), font=FONT_S)
        frame = Image.new("RGB", (W, comp.height + tp.height + bar.height))
        frame.paste(comp, (0, 0)); frame.paste(tp, (0, comp.height)); frame.paste(bar, (0, comp.height + tp.height))
        self.frames.append(np.array(frame))

    def hold(self, n):
        for _ in range(n):
            self.frames.append(self.frames[-1])

    def save(self, path, fps=10):
        imageio.mimsave(path, self.frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
        self.tp.close()
        return path


def demo_video(demo_dir, out):
    j = json.loads((Path(demo_dir) / "demo.json").read_text())
    seed, side = j["meta"]["seed"], j["meta"]["side"]
    env = make_env()
    env.reset(seed=seed, side=side)
    label = "DEMO (human teleop)" if TASK == "microwave" else "EXPERT DEMO"
    rec = VideoRecorder(env, side, f"{label} seed {seed} ({side} hand)" if side in ("left", "right") else f"{label} {j['meta'].get('scene', seed)}")
    rec.grab(); rec.hold(5)
    for i, st in enumerate(j["steps"]):
        rec.call = i + 1; rec.note = "expert: " + st["action"]["note"]
        env.execute(A.dict_to_vec(st["action"]["targets"], default=env.cmd), frame_cb=rec.grab)
        rec.hold(3)
    env.settle(1.0); rec.note = "expert: done(...)  -> success=" + str(env.success()); rec.grab(); rec.hold(10)
    env.renderer.close()
    return rec.save(out)


def trial_video(trial_dir, out):
    tdir = Path(trial_dir)
    t = json.loads((tdir / "trial.json").read_text())
    steps = [json.loads(l) for l in open(tdir / "steps.jsonl")]
    env = make_env()
    env.reset(seed=t["seed"], side=t["side"])
    rec = VideoRecorder(env, t["side"], f"FABLE 5.1  k={t['k']} demos  seed {t['seed']}" + (f" ({t['side']} hand)" if t["side"] in ("left", "right") else ""))
    rec.grab(); rec.hold(5)
    for s in steps:
        rec.call = s["call"]; rec.note = ("REJECTED: " + s["rejected"] if "rejected" in s else "agent: " + s.get("note", ""))
        if "rejected" in s:
            rec.grab(); rec.hold(5); continue
        env.execute(A.dict_to_vec(s["targets"], default=env.cmd), frame_cb=rec.grab)
        rec.hold(3)
    env.settle(1.0)
    sim = t["sim"]
    if TASK == "microwave":
        rec.note = f"{sim['reason']}: {'SUCCESS' if t['success'] else 'FAIL'} (door {sim['door_angle']:.2f} rad, inside={sim['hot_dog_inside']}, START pressed={sim['start_pressed']})"
    else:
        rec.note = f"{sim['reason']}: {'SUCCESS' if t['success'] else 'FAIL'} (dist to pad {sim['dist_to_target']:.3f} m, upright={sim['upright']}, released={sim['released']})"
    rec.grab(); rec.hold(12)
    env.renderer.close()
    return rec.save(out)


if __name__ == "__main__":
    kind, src, out = sys.argv[1:4]
    print((demo_video if kind == "demo" else trial_video)(src, out))
