"""Result video from a trial's per-call observation images (for envs without the MuJoCo trial viewer, e.g. DexSuite).
Each move_to call is one frame held HOLD seconds: the agent's camera view, a header (episode k/N, agent, call, task
state) and the agent's note.
Usage: python tools/obs_video.py TRIAL_DIR [--agent NAME] [--out FILE]"""
import argparse, json, textwrap
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("trial"); ap.add_argument("--agent", default="Astra"); ap.add_argument("--out"); ap.add_argument("--hold", type=float, default=1.5)
a = ap.parse_args()
d = Path(a.trial)
steps = [json.loads(l) for l in open(d / "steps.jsonl")]
res = json.loads((d / "result.json").read_text())
n_ep = res.get("n_episodes", 1)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 18); small = ImageFont.truetype("DejaVuSans.ttf", 15)
except OSError:
    font = small = ImageFont.load_default()
H = 720
frames = []

def frame(obs_png, head, note, banner=None):
    obs = Image.open(obs_png).convert("RGB")
    left_w = 1010
    obs = obs.resize((left_w, int(obs.height * left_w / obs.width)))
    im = Image.new("RGB", (left_w, H), (18, 18, 22)); dr = ImageDraw.Draw(im)
    dr.text((12, 10), head, font=font, fill=(255, 255, 255))
    im.paste(obs, (0, 44))
    y = 44 + obs.height + 12
    for line in textwrap.wrap(note, 105)[:9]:
        dr.text((12, y), line, font=small, fill=(225, 225, 160)); y += 20
    if banner:
        dr.text((12, H - 34), banner, font=font, fill=(120, 230, 120) if "SUCCESS" in banner else (240, 120, 120))
    return np.array(im)

for s in steps:
    ep = s.get("episode", 1)
    png = d / f"obs_{s.get('step', 0):04d}.png"
    if "targets" not in s or not png.exists():
        continue
    st = s.get("task") or {}
    head = f"Episode {ep}/{n_ep} · {a.agent} · call {s['call']} · " + ", ".join(f"{k} {v}" for k, v in st.items() if not isinstance(v, list))
    frames.append(frame(png, head, s.get("note", "")))
last = d / f"obs_{steps[-1].get('step', 0):04d}.png" if steps else None
pngs = sorted(d.glob("obs_*.png"))
if pngs:
    banner = f"Episode end: {'SUCCESS' if res.get('success') else 'FAILED'} ({res.get('reason')}, {res.get('calls')} calls)"
    frames.append(frame(pngs[-1], f"Episode {n_ep}/{n_ep} · {a.agent} · final", res.get("summary") or res.get("give_up_reason") or "", banner))
out = Path(a.out or d / "result_video.mp4")
w = imageio.get_writer(out, fps=1 / a.hold * 2, codec="libx264", quality=7, macro_block_size=8)
for f in frames:
    for _ in range(2):
        w.append_data(f)
w.close(); print("wrote", out, len(frames), "frames")
