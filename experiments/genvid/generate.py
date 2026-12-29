"""Generate human-hand videos of a task from the simulator's own start frame (Wan 2.2 I2V 14B, diffusers).

    python experiments/genvid/generate.py <frames dir with L<NN>/frame.png> <out dir> --prompt "..." --layouts 1 4 --seeds 0 1 2

Per clip: <out>/L<NN>_s<seed>.mp4 and .json (prompt, seed, size, seconds taken). The frame is resized to 848x480.
"""
import argparse, json, time
from pathlib import Path
import torch
from PIL import Image
from diffusers import WanImageToVideoPipeline
import numpy as np, cv2, types
import diffusers.pipelines.wan.pipeline_wan_i2v as _m
if not hasattr(_m, "ftfy"):                    # ftfy is not installed here; it only repairs broken unicode, and the prompts are plain ASCII
    _m.ftfy = types.SimpleNamespace(fix_text=lambda t: t)


def export_to_video(frames, path, fps):
    arr = np.stack([np.asarray(f) for f in frames])
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (arr.shape[2], arr.shape[1]))
    for f in arr:
        w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    w.release()
    np.savez_compressed(path.replace(".mp4", ".npz"), frames=arr[::2])       # every second frame, lossless, for reconstruction

NEG = "camera motion, zoom, cut, scene change, two hands, robot, blurry, distorted fingers, extra fingers, text, watermark, static image"
ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("out"); ap.add_argument("--prompt", required=True)
ap.add_argument("--layouts", nargs="+", type=int, required=True); ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--steps", type=int, default=40); ap.add_argument("--frames-n", type=int, default=81); ap.add_argument("--guidance", type=float, default=3.5)
ap.add_argument("--crop", type=float, default=1.0, help="zoom: use a 1/crop-size window of the frame around the objects (same aspect), e.g. 2.0")
ap.add_argument("--w", type=int, default=848); ap.add_argument("--h", type=int, default=480)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
pipe = WanImageToVideoPipeline.from_pretrained("Wan-AI/Wan2.2-I2V-A14B-Diffusers", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
print(f"loaded in {time.time() - t0:.0f}s", flush=True)
for k in a.layouts:
    full = Image.open(Path(a.frames) / f"L{k:02d}" / "frame.png").convert("RGB"); box = [0, 0, full.width, full.height]
    if a.crop > 1.0:                                        # window centred a little below the objects, so the arm has room to enter
        sc = json.loads((Path(a.frames) / f"L{k:02d}" / "scene.json").read_text()); K, R, t = sc["intrinsics"], np.asarray(sc["pose"]["R"]), np.asarray(sc["pose"]["pos"])
        uv = []
        for o in sc["objects"].values():
            pc = R.T @ (np.asarray(o["pos"]) - t); uv.append([K["fx"] * pc[0] / pc[2] + K["cx"], K["fy"] * pc[1] / pc[2] + K["cy"]])
        cw, ch = full.width / a.crop, full.height / a.crop; cu, cv_ = np.mean(uv, 0)
        x0 = float(np.clip(cu - cw / 2, 0, full.width - cw)); y0 = float(np.clip(cv_ - ch * 0.35, 0, full.height - ch))
        box = [x0, y0, x0 + cw, y0 + ch]
    img = full.crop(tuple(int(round(v)) for v in box)).resize((a.w, a.h), Image.LANCZOS)
    for s in a.seeds:
        name = f"L{k:02d}_s{s}"
        if (out / f"{name}.mp4").exists():
            continue
        t = time.time()
        frames = pipe(image=img, prompt=a.prompt, negative_prompt=NEG, height=a.h, width=a.w, num_frames=a.frames_n, guidance_scale=a.guidance,
                      num_inference_steps=a.steps, generator=torch.Generator("cpu").manual_seed(s)).frames[0]
        export_to_video(frames, str(out / f"{name}.mp4"), fps=16)
        (out / f"{name}.json").write_text(json.dumps({"layout": k, "seed": s, "crop_box_in_frame": box, "prompt": a.prompt, "negative": NEG, "size": [a.w, a.h], "frames": a.frames_n, "fps": 16,
                                                       "steps": a.steps, "guidance": a.guidance, "seconds": round(time.time() - t, 1), "model": "Wan-AI/Wan2.2-I2V-A14B-Diffusers"}, indent=1))
        print(f"CLIP {name} {time.time() - t:.0f}s", flush=True)
print("GV_GEN_DONE", flush=True)
