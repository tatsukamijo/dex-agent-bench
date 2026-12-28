"""Per-trial viewer: a rollout video (third-person camera + the agent's 3-camera strip, one frame per 0.1 s control step)
and a self-contained HTML page with the video synced to a timeline of every call (note, action deltas, approver clamps,
fingertip forces, the observation image the agent received). Also an index page per batch directory.

    python -m dexicl.trial_viewer <trial_dir> [...]        # writes <trial_dir>/rollout.mp4 and <trial_dir>/viewer.html
    python -m dexicl.trial_viewer --index <batch_dir>      # writes <batch_dir>/index.html linking the viewers
Needs the task env (DEXICL_TASK) and a GL context (run on a compute node with MUJOCO_GL=egl).
"""
import argparse, base64, html, json, math, os, re, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
from dexicl import actions as A  # noqa: E402

FPS = 10
TP_W, TP_H = 640, 360        # software (Mesa) rendering on CPU nodes: keep the third-person view small, no shadows
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_IDX = {"thumb": range(0, 5), "index": range(5, 9), "middle": range(9, 13), "ring": range(13, 17), "pinky": range(17, 22)}


def _camera(task, side, env):
    import mujoco
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if task == "pick":
        from dexicl.mw_env import FRAME_ORIGIN
        p = FRAME_ORIGIN + np.array([0.68, 0.0, 0.10])
        cam.lookat[:] = p; cam.distance = 1.25; cam.elevation = -22; cam.azimuth = 150 if side == "right" else 210
    elif task in ("microwave", "ipad", "assembly", "bottle", "door", "cabinet"):      # DexJoCo table scenes
        cam.lookat[:] = [-0.35, 0.0, 1.05]; cam.distance = 2.1; cam.elevation = -28; cam.azimuth = 60
    else:
        sgn = -1 if side == "right" else 1
        cam.lookat[:] = [0.5, sgn * 0.3, 0.08]; cam.distance = 1.15; cam.elevation = -28; cam.azimuth = 150 if side == "right" else 210
    return cam


CLIP_DIR = Path(os.environ.get("VITRA_ROOT", "/scratch/tk3817/vitra")) / "outputs/vitra1m_viz/cache"   # tools/vitra1m/render_clips.py
PANEL_W = 640
HEADER_H, FOOTER_H = 40, 70
COMP_H = int(270 * TP_W / 768)
BG, PANEL_BG, CARD_BG, TXT, MUTED, ACCENT, OK, BAD = (14, 14, 18), (22, 24, 30), (32, 35, 44), (235, 238, 245), (150, 158, 172), (76, 155, 255), (60, 207, 122), (255, 92, 92)


class FrameSink:
    """Streams frames to the H.264 encoder as they are grabbed (a long coding-agent replay is ~8000 frames, ~23 GB if kept
    in memory); behaves like the frame list the recorder used to keep: len(), append(), [-1]."""

    def __init__(self, path):
        import imageio
        self.path = str(path)
        self.n, self.last, self.w = 0, None, None
        self._imageio = imageio

    def append(self, frame):
        if self.w is None:                                     # crf 26 keeps a 10-minute replay under the 30 MiB upload limit
            self.w = self._imageio.get_writer(self.path, fps=FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                              output_params=["-crf", "26", "-preset", "medium", "-movflags", "+faststart"])
        self.w.append_data(frame)
        self.last = frame; self.n += 1

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if i != -1:
            raise IndexError("FrameSink keeps only the last frame")
        return self.last

    def close(self):
        if self.w is not None:
            self.w.close(); self.w = None


class Recorder:
    """Composes one video frame per control step: left = third-person view over the agent's three cameras; right = the human
    clips the agent retrieved in this episode (looping), the followed one highlighted; header = episode k/N, call, time,
    score so far; footer = the agent's note and fingertip contacts."""

    def __init__(self, env, task, side, composite, n_episodes=1, out_path=None):
        from PIL import Image, ImageDraw, ImageFont
        self.env, self.composite, self.side = env, composite, side
        self.n_episodes = n_episodes
        if env.model is None:                         # DexSuite (Genesis): the env renders its own third-person camera
            self.tp = self.cam = None
        else:
            import mujoco
            self.tp = mujoco.Renderer(env.model, TP_H, TP_W)
            for r in (self.tp, env.renderer):            # shadows and reflections cost most of the software rendering time
                if r is not None:
                    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self.cam = _camera(task, side, env)
        self.frames = FrameSink(out_path) if out_path else []  # streamed to disk when the output path is known up front
        self.episode, self.ep_results = 1, []
        self.call, self.note, self.status = 0, "", ""
        self.agent = ""                                        # "Claude Opus 5.5 (claude) · pick · fingertip actions · ..."
        self.hits, self.query, self.active = [], "", None     # retrieved clips of the current episode
        self.show_panel = True                                 # right-hand "retrieved human experience" panel: only for trials with the prior tools
        self.clip_cache = {}
        self.Image, self.Draw = Image, ImageDraw
        try:
            self.font = ImageFont.load_default(size=15); self.font_b = ImageFont.load_default(size=19); self.font_s = ImageFont.load_default(size=13)
        except TypeError:
            self.font = self.font_b = self.font_s = ImageFont.load_default()

    # ---- retrieved clips ----
    def _clip(self, episode_name):
        if episode_name not in self.clip_cache:
            f = CLIP_DIR / f"{episode_name}.mp4"
            arr = None
            if f.exists():
                try:
                    import imageio.v3 as iio
                    arr = iio.imread(f)
                except Exception:
                    arr = None
            self.clip_cache[episode_name] = arr
        return self.clip_cache[episode_name]

    def _sheet(self, path):
        """The contact sheet the agent actually received (retrieve_past_experience saves it as exp_<id>_<episode>.jpg)."""
        if not path:
            return None
        if path not in self.clip_cache:
            img = None
            try:
                if Path(path).exists():
                    img = self.Image.open(path).convert("RGB")
            except Exception:
                img = None
            self.clip_cache[path] = img
        return self.clip_cache[path]

    def set_retrieval(self, query, hits):
        self.query = query
        self.hits = [{**h, "t0": len(self.frames)} for h in hits[:5]]
        for h in self.hits:
            self._clip(h["episode"])

    def new_episode(self, episode):
        self.episode = episode
        self.hits, self.query, self.active = [], "", None

    # ---- drawing ----
    def _text(self, d, xy, txt, font=None, fill=TXT):
        d.text(xy, txt, fill=fill, font=font or self.font)

    def _wrap(self, txt, width_chars):
        import textwrap
        return textwrap.wrap(txt, width_chars)

    def _panel(self, t_frame):
        H = TP_H + COMP_H
        im = self.Image.new("RGB", (PANEL_W, H), PANEL_BG); d = self.Draw.Draw(im)
        self._text(d, (14, 10), "Retrieved human experience", self.font_b)
        if not self.hits:
            self._text(d, (14, 40), "none retrieved yet in this episode", fill=MUTED)
            return im
        q = self._wrap("query: “" + self.query + "”", 72)
        self._text(d, (14, 36), q[0], self.font_s, fill=MUTED)
        y0 = 58
        cols = 2 if len(self.hits) > 2 else 1
        rows = -(-len(self.hits) // cols)
        cell_w = (PANEL_W - 12) // cols
        cell_h = (H - y0 - 6) // rows
        th_h = cell_h - 62                               # thumbnail above three text lines (label may wrap to two)
        for k, h in enumerate(self.hits):
            cx = 8 + (k % cols) * cell_w; cy = y0 + (k // cols) * cell_h
            active = (self.active is not None and h.get("id") == self.active)
            d.rectangle([cx, cy, cx + cell_w - 6, cy + cell_h - 6], fill=CARD_BG, outline=ACCENT if active else (50, 54, 66), width=3 if active else 1)
            arr = self._clip(h["episode"])
            sheet = self._sheet(h.get("sheet_path"))
            if sheet is not None:                         # show exactly what the agent received, not the rendered clip
                sc = min((cell_w - 18) / sheet.width, th_h / sheet.height)
                sh = sheet.resize((max(1, int(sheet.width * sc)), max(1, int(sheet.height * sc))))
                im.paste(sh, (cx + 6 + ((cell_w - 18) - sh.width) // 2, cy + 6))
            elif arr is not None:
                fr = arr[(t_frame - h["t0"]) % len(arr)]
                clip = self.Image.fromarray(fr)
                sc = min((cell_w - 18) / clip.width, th_h / clip.height)
                clip = clip.resize((max(1, int(clip.width * sc)), max(1, int(clip.height * sc))))
                im.paste(clip, (cx + 6 + ((cell_w - 18) - clip.width) // 2, cy + 6))
            else:
                d.rectangle([cx + 6, cy + 6, cx + cell_w - 12, cy + 6 + th_h], fill=(40, 42, 50))
                self._text(d, (cx + 16, cy + th_h // 2), "clip not rendered", self.font_s, fill=MUTED)
            ty = cy + 6 + th_h + 4
            label = f"{h.get('id', '')}  “{h.get('text', '')}”"
            for li, line in enumerate(self._wrap(label, 38 if cols == 2 else 76)[:2]):
                self._text(d, (cx + 8, ty + 16 * li), line, self.font_s, fill=ACCENT if active else TXT)
            meta = f"{h.get('hand', '')} hand"
            if h.get("duration_s") is not None:
                meta += f" · {h['duration_s']} s"
            a = h.get("tip_aperture_cm")
            if a:
                meta += f" · gap {a[0]}→{a[1]}→{a[2]} cm"
            if active:
                meta = "▶ following  · " + meta
            self._text(d, (cx + 8, ty + 33), meta[:60], self.font_s, fill=ACCENT if active else MUTED)
        return im

    def grab(self, env=None):
        env = env or self.env
        from dexicl.tasks import CAMERAS
        if self.tp is None:
            tp = self.Image.fromarray(env.third_person()).resize((TP_W, TP_H))   # also refreshes the agent cameras below
        imgs = {c: env.render(c) for c in CAMERAS}
        comp = self.Image.fromarray(self.composite(imgs, env.step_count)).resize((TP_W, COMP_H))
        if self.tp is not None:
            self.tp.update_scene(env.data, camera=self.cam)
            tp = self.Image.fromarray(self.tp.render())
        W = TP_W + (PANEL_W if self.show_panel else 0); H = HEADER_H + TP_H + COMP_H + FOOTER_H
        frame = self.Image.new("RGB", (W, H), BG)
        frame.paste(tp, (0, HEADER_H)); frame.paste(comp, (0, HEADER_H + TP_H))
        if self.show_panel:
            frame.paste(self._panel(len(self.frames)), (TP_W, HEADER_H))
        d = self.Draw.Draw(frame)
        # header: episode k/N, call, time, score so far
        self._text(d, (14, 9), f"Episode {self.episode}/{self.n_episodes}", self.font_b, fill=ACCENT)
        self._text(d, (200, 12), f"call {self.call}   t = {env.step_count * 0.1:5.1f} s", self.font)
        score = " ".join(["ok" if r else "x" for r in self.ep_results] + ["-"] * (self.n_episodes - len(self.ep_results)))
        self._text(d, (430, 12), "episodes: " + score, self.font, fill=MUTED)
        if self.agent and self.show_panel:                 # which agent produced this rollout, on every frame
            self._text(d, (TP_W + 14, 12), "agent: " + self.agent, self.font, fill=TXT)
        if self.status:                                    # episode result badge over the third-person view
            col = OK if "SUCCESS" in self.status else BAD if "FAIL" in self.status else TXT
            w = int(d.textlength(self.status, font=self.font_b)) + 16
            d.rectangle([TP_W - 8 - w, HEADER_H + 8, TP_W - 8, HEADER_H + 36], fill=(0, 0, 0))
            self._text(d, (TP_W - w, HEADER_H + 12), self.status, self.font_b, fill=col)
        # footer: note + contacts
        y = HEADER_H + TP_H + COMP_H
        d.rectangle([0, y, W, H], fill=(18, 18, 24))
        for i, line in enumerate(self._wrap(self.note or "", 150 if self.show_panel else 76)[:2]):
            self._text(d, (14, y + 8 + 19 * i), line, self.font, fill=(215, 228, 255))
        sides = (self.side,) if self.side in A.SIDES else A.SIDES
        contact = "not measured in this simulator" if not hasattr(env, "fingertip_forces") else "  ".join(f"{sd}: " + (", ".join(f"{f} {v:.0f} N" for f, v in env.fingertip_forces(sd).items() if v > 0.5) or "no contact") for sd in sides)
        self._text(d, (14, y + 48), "fingertip contact  " + contact, self.font_s, fill=MUTED)
        if frame.height % 2:
            frame = frame.crop((0, 0, W, frame.height - 1))
        self.frames.append(np.array(frame))

    def hold(self, n):
        for _ in range(n):
            self.frames.append(self.frames[-1])

    def save(self, path):
        if isinstance(self.frames, FrameSink):             # already streamed to `path` while grabbing
            if str(path) != self.frames.path:
                raise ValueError(f"recorder streams to {self.frames.path}, asked to save to {path}")
            self.frames.close()
        else:
            import imageio
            # crf 26 keeps even a 10-minute coding-agent replay (~5000 frames) under the 30 MiB upload limit
            imageio.mimwrite(path, self.frames, fps=FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                             output_params=["-crf", "26", "-preset", "medium", "-movflags", "+faststart"])
        if self.tp is not None: self.tp.close()


def action_summary(prev, tgt):
    """Human-readable deltas of a 56-dim command: per side, eef deltas (cm / deg) and per-finger max joint change (rad)."""
    out = []
    for s in A.SIDES:
        i0 = A.DIM_INDEX[f"{s}_x"]
        d = tgt[i0:i0 + 6] - prev[i0:i0 + 6]
        chips = []
        for k, name in enumerate(("x", "y", "z")):
            if abs(d[k]) >= 0.004:
                chips.append(f"{name} {d[k] * 100:+.1f} cm")
        for k, name in enumerate(("yaw", "pitch", "roll"), start=3):
            if abs(d[k]) >= 0.02:
                chips.append(f"{name} {math.degrees(d[k]):+.0f}°")
        fd = tgt[i0 + 6:i0 + 28] - prev[i0 + 6:i0 + 28]
        fchips = []
        for f, idx in FINGER_IDX.items():
            m = fd[list(idx)]
            j = int(np.argmax(np.abs(m)))
            if abs(m[j]) >= 0.05:
                fchips.append(f"{f} {m[j]:+.2f}")
        if chips or fchips:
            out.append({"side": s, "eef": chips, "fingers": fchips,
                        "pose": {n: round(float(v), 3) for n, v in zip(A.EEF_DIMS, tgt[i0:i0 + 6])},
                        "finger_mean": round(float(np.mean(tgt[i0 + 6:i0 + 28])), 2)})
    return out


def _rs_step(env, entry, a0, a1, substeps):
    """One control tick with the stepper the trial ran with (entry["stepper"]): 2 = force_control.step_tick with the
    fingertip force tracker, otherwise the legacy step_targets."""
    if entry.get("stepper", 1) >= 2:
        from dexicl import force_control as FC
        if getattr(env, "_rs_tracker", None) is None:
            env._rs_tracker = FC.Tracker(env)
        FC.step_tick(env, a0, a1, substeps, env._rs_tracker)
    else:
        from dexicl.robot_server import step_targets
        step_targets(env, a0, a1, 1, substeps)


def _rs_hook(env, entry, i):
    """Call the env's per-0.1 s hook (latches, press detection, best-height tracking) at the control ticks where the robot
    server called it during the trial; a tick-by-tick replay through step_targets(n=1) never reaches it by itself.
    Protocol 2 logs (entries carry "phase"): every second tick of the episode, holds included. Older logs: every second
    tick of each command."""
    if "phase" in entry:
        env._rs_ticks = getattr(env, "_rs_ticks", 0) + 1
        if env._rs_ticks % 2 == 0:
            env._on_step()
    elif (i + 1) % 2 == 0:
        env._on_step()


def _rs_hold(env, entry, seconds=1.0):
    """The 1 s hold of the joint targets at the end of an episode, tick by tick with the hook."""
    from dexicl.robot_server import step_targets, CONTROL_DT as RS_DT
    from dexicl.mw_env import PHYSICS_DT as _PDT
    for i in range(int(round(seconds / RS_DT))):
        _rs_step(env, entry, env._rs_targets, env._rs_targets, int(round(RS_DT / _PDT)))
        _rs_hook(env, entry, i)


def replay_and_record(tdir, t):
    """Deterministic replay of steps.jsonl with frames; returns (recorder, per-entry info list, final metrics)."""
    from dexicl.tasks import make_env, TASK
    if TASK in ("microwave", "pick", "ipad", "assembly", "bottle", "door", "cabinet"):
        from dexicl.mw_env import composite
    elif TASK.startswith("ds_"):
        from dexicl.dexsuite_env import composite
    else:
        from dexicl.env import composite
    env = make_env(viewer=True) if TASK.startswith("ds_") else make_env()
    ep_seeds = t.get("episode_seeds") or [t["seed"]]
    env.reset(seed=ep_seeds[0], side=t["side"])
    rec = Recorder(env, TASK, t["side"], composite, n_episodes=len(ep_seeds), out_path=tdir / "rollout.mp4")
    model = t.get("model", "?"); backend = t.get("backend", "claude")
    pretty = {"claude-opus-5-5": "Claude Opus 5.5", "claude-fable-5-1": "Claude Fable 5.1", "claude-sonnet-5-5": "Claude Sonnet 5.5", "gpt-6-astra": "GPT-6 Astra"}.get(model, model)
    rec.agent = (f"{pretty} ({backend}) · {t.get('task', TASK)} · {'fingertip' if t.get('finger_space') == 'tips' else 'joint'} actions"
                 + (f" · prior tools, {t.get('prior_prompt')} prompt" if t.get("prior") else " · no prior tools") + f" · k={t.get('k', 0)}")
    try:
        from dexicl.run_trial import scene_version
        if t.get("scene_version") and t["scene_version"] != scene_version():
            rec.agent += "  [replayed with a newer scene definition]"
            print("note: scene files changed since this trial ran; cameras/observations in the video may differ from what the agent saw")
    except Exception:
        pass
    rec.show_panel = bool(t.get("prior"))             # no retrieval in this trial: no panel, the video is just the robot views
    rec.note = "episode start: initial scene"
    rec.grab(); rec.hold(FPS)                       # 1 s on the initial scene
    entries = [json.loads(l) for l in open(tdir / "steps.jsonl")] if (tdir / "steps.jsonl").exists() else []
    infos = []
    for e in entries:
        f0 = len(rec.frames)
        step0 = env.step_count
        rec.call = e.get("call", 0)
        info = {"call": e.get("call"), "step0": step0, "f0": f0, "entry": e, "episode": e.get("episode", 1)}
        if "episode_end" in e:                        # score shown, then the next layout
            if hasattr(env, "_rs_targets"):            # coding-agent trial: hold joint targets (the env's IK settle may be infeasible)
                _rs_hold(env, e)
            else:
                env.settle(1.0)
            m = env.metrics()
            live = tdir / f"result_e{e['episode']:02d}.json"
            if live.exists():                          # the trial's own scoring (the replay can differ by a hair at thresholds)
                m = {**m, **{k: v for k, v in json.loads(live.read_text()).items() if k in ("success", "clearance", "held", "upright", "door_angle", "door_opened_max", "pressed", "unlocked", "lift_cm", "failed", "cap_turn_deg", "opened")}}
            rec.ep_results.append(bool(m.get("success")))
            rec.status = f"episode {e['episode']}: " + ("SUCCESS" if m.get("success") else "FAIL") + f" ({e['episode_end']})"
            rec.note = rec.status + (f"  · can clearance {m['clearance'] * 100:.1f} cm, held {m.get('held')}" if "clearance" in m else "") \
                + (f"  · digits {m['pressed']}, unlocked {m.get('unlocked')}" + (f", {m['failed']}" if m.get("failed") else "") if "pressed" in m else "")
            rec.active = None; rec.grab(); rec.hold(FPS * 2)
            info["kind"] = "episode_end"; info["metrics"] = m
            if e["episode"] < len(ep_seeds):
                env.reset(seed=ep_seeds[e["episode"]], side=t["side"])
                if hasattr(env, "_rs_targets"):
                    env._rs_targets = {s: {"arm": env.data.qpos[env.arm_qadr[s]].copy(), "hand": np.zeros(22)} for s in A.SIDES}
                    env._rs_ticks = 0
                    if getattr(env, "_rs_tracker", None) is not None:
                        env._rs_tracker.reset()
                rec.new_episode(e["episode"] + 1); rec.status = ""
                rec.note = f"episode {e['episode'] + 1}/{len(ep_seeds)} starts: new layout, same task"; rec.grab(); rec.hold(FPS)
            info["step1"] = env.step_count; info["f1"] = len(rec.frames); info["forces"] = {sd: {} for sd in A.SIDES}; info["success_now"] = bool(m.get("success"))
            infos.append(info); continue
        note = e.get("note", "")
        m_id = re.search(r"\b(P\d+)\b", note or "")
        rec.active = m_id.group(1) if m_id else None
        if "cmd" in e:                                 # coding-agent mode: raw joint targets over `ticks` control ticks
            from dexicl.robot_server import step_targets, CONTROL_DT as RS_DT
            if not hasattr(env, "_rs_targets"):
                env._rs_targets = {s: {"arm": env.data.qpos[env.arm_qadr[s]].copy(), "hand": np.zeros(22)} for s in A.SIDES}
            goal = {s: {"arm": np.asarray(e["cmd"][f"{s}_arm"], float), "hand": np.asarray(e["cmd"][f"{s}_hand"], float)} for s in A.SIDES}
            if note: rec.note = note
            info["kind"] = "move"
            from dexicl.mw_env import PHYSICS_DT as _PDT
            substeps = int(round(RS_DT / _PDT))
            start = {s: {k: v.copy() for k, v in env._rs_targets[s].items()} for s in A.SIDES}
            n = int(e.get("ticks", 1))
            for i in range(n):                         # one tick at a time so a frame can be grabbed every 0.1 s
                a0 = {s: {k: start[s][k] + (i / n) * (goal[s][k] - start[s][k]) for k in ("arm", "hand")} for s in A.SIDES}
                a1 = {s: {k: start[s][k] + ((i + 1) / n) * (goal[s][k] - start[s][k]) for k in ("arm", "hand")} for s in A.SIDES}
                _rs_step(env, e, a0, a1, substeps)
                env.step_count = step0 + int((i + 1) * RS_DT / 0.1)   # the header clock (step_targets bypasses env.execute)
                _rs_hook(env, e, i)
                if (i + 1) % 2 == 0:
                    rec.grab()
            env.step_count = int(e.get("step", round(env.step_count)))
            env._rs_targets = goal
            info["action"] = []
        elif "force_targets" in e:                      # fingertip force targets changed (dexicl.force_control)
            from dexicl import force_control as FC
            if getattr(env, "_rs_tracker", None) is None:
                env._rs_tracker = FC.Tracker(env)
            env._rs_tracker.set_targets(e["force_targets"])
            ft = "; ".join(f"{sd}: " + ", ".join(f"{f} {v:g} N" for f, v in d.items()) for sd, d in e["force_targets"].items()) or "off"
            rec.note = "fingertip force targets: " + ft; info["kind"] = "note"; rec.grab()
        elif "note" in e and not any(k in e for k in ("cmd", "targets", "prior_replay", "rejected", "episode_end", "retrieve", "inspect")):
            rec.note = e["note"]; info["kind"] = "note"; rec.grab()      # coding-agent free-text note, no motion
        elif "rejected" in e:
            rec.note = "REJECTED: " + e["rejected"]; info["kind"] = "rejected"; rec.grab(); rec.hold(FPS // 2)
        elif "inspect" in e:
            rec.note = f"inspect {e['inspect']}: {e.get('what')}" + (f" \u2192 {len(e['hits'])} clips" if e.get("hits") else ""); info["kind"] = "retrieve"
            if e.get("hits"):
                rec.hits = rec.hits + [{**h, "t0": len(rec.frames)} for h in e["hits"][:5 - len(rec.hits)]]
            rec.grab(); rec.hold(FPS // 2)
        elif "retrieve" in e:
            rec.set_retrieval(e["retrieve"], [{**h, "sheet_path": str(tdir / h["sheet"]) if h.get("sheet") else None} for h in e.get("hits", [])])
            rec.note = (e.get("tool") or "retrieve_hand_prior") + ": “" + e["retrieve"] + f"” → {len(e.get('hits', []))} clips"; info["kind"] = "retrieve"
            if e.get("analysis"):                      # analyze_failure (DEXICL_REFLECT): show the agent's own failure analysis
                rec.note = "failure analysis: " + e["analysis"]["what_happened"] + " Cause: " + e["analysis"]["cause"] + " → search “" + e["retrieve"] + "”"
            rec.grab(); rec.hold(FPS)
        elif "prior_replay" in e:
            from dexicl.prior import replay_dense
            pr = e["prior_replay"]
            rec.active = pr["id"]
            rec.note = f"{'replay_hand' if pr.get('kind') == 'hand' else 'replay_fingers'} {pr['id']} ({pr['segment']}, x{pr['speed']}): " + note
            prev = env.cmd.copy()
            q = np.asarray(pr["q"], dtype=float)
            info["kind"] = "replay"; info["frames"] = len(q)
            replay_dense(env, pr["side"], q, frame_cb=rec.grab, eef=pr.get("eef"))
            info["action"] = action_summary(prev, env.cmd)
        elif "targets" in e:
            rec.note = note
            prev = env.cmd.copy()
            vec = A.dict_to_vec(e["targets"], default=env.cmd)
            info["kind"] = "move"; info["action"] = action_summary(prev, vec)
            env.execute(vec, frame_cb=rec.grab)
        info["step1"] = env.step_count; info["f1"] = len(rec.frames)
        info["forces"] = {sd: env.fingertip_forces(sd) for sd in A.SIDES} if hasattr(env, "fingertip_forces") else {sd: {} for sd in A.SIDES}
        info["success_now"] = bool(env.success())
        try:
            info["clearance"] = round(float(env.clearance()), 3)
        except AttributeError:
            pass
        infos.append(info)
    if hasattr(env, "_rs_targets"):
        from dexicl.robot_server import step_targets, CONTROL_DT as RS_DT
        from dexicl.mw_env import PHYSICS_DT as _PDT
        step_targets(env, env._rs_targets, env._rs_targets, int(round(1.0 / RS_DT)), int(round(RS_DT / _PDT)))
    else:
        env.settle(1.0)
    final = env.metrics()
    if (tdir / "result.json").exists():               # live scoring of the trial
        final = {**final, **{k: v for k, v in json.loads((tdir / "result.json").read_text()).items() if k in ("success", "clearance", "held", "upright", "door_angle", "door_opened_max", "pressed", "unlocked", "lift_cm", "failed", "cap_turn_deg", "opened", "episode_success", "reason")}}
    if len(rec.ep_results) < len(ep_seeds):          # trial ended without a logged episode end (timeout / crash)
        rec.ep_results.append(bool(final.get("success")))
    rec.status = ("SUCCESS" if final.get("success") else "FAIL") + " (final)"
    rec.note = f"trial over: {sum(rec.ep_results)}/{len(ep_seeds)} episodes succeeded"
    rec.active = None; rec.grab(); rec.hold(FPS * 2)
    env.renderer.close()
    return rec, infos, final


def b64file(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


CSS = """
:root{--bg:#0f1115;--panel:#171a21;--card:#1d212b;--line:#2a2f3a;--text:#e6e9ef;--muted:#8d95a5;--accent:#4c9bff;--ok:#3ccf7a;--bad:#ff5c5c;--warn:#ffb648}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
header{padding:14px 20px;border-bottom:1px solid var(--line);background:var(--panel);display:flex;flex-wrap:wrap;gap:8px 18px;align-items:baseline}
header h1{font-size:17px;margin:0}header .m{color:var(--muted)}.badge{padding:2px 8px;border-radius:10px;font-weight:600;font-size:12px}
.ok{background:var(--ok);color:#06240f}.bad{background:var(--bad);color:#2a0606}.goal{padding:8px 20px;color:var(--muted);border-bottom:1px solid var(--line)}
main{display:grid;grid-template-columns:minmax(420px,58%) 1fr;gap:0}@media(max-width:1000px){main{grid-template-columns:1fr}.left{position:static}}
.left{position:sticky;top:0;align-self:start;padding:14px 20px;height:100vh;overflow:auto}video{width:100%;background:#000;border-radius:8px}
.now{margin-top:10px;padding:10px 12px;background:var(--card);border:1px solid var(--line);border-radius:8px;min-height:64px}
.now b{color:var(--accent)}.metrics{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:10px;color:var(--muted);font-size:13px}
.right{padding:14px 20px 60px;border-left:1px solid var(--line)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:10px;cursor:pointer}
.card.active{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent) inset}.card .h{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.num{font-weight:700;color:var(--accent)}.tool{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--muted)}.t{color:var(--muted);font-size:12px;margin-left:auto}
.note{margin:6px 0;color:var(--text)}.chips{display:flex;flex-wrap:wrap;gap:4px;margin:4px 0}.chip{background:#262b37;border:1px solid var(--line);border-radius:6px;padding:1px 7px;font-size:12px;font-family:ui-monospace,Menlo,monospace}
.chip.f{background:#22303f}.chip.side{background:#2d2a3f;color:#cfc6ff}.warn{color:var(--warn);font-size:12px}.rej{color:var(--bad)}.small{color:var(--muted);font-size:12px}
.obs{margin-top:6px;width:100%;border-radius:6px;border:1px solid var(--line);display:block}details{margin-top:4px}summary{color:var(--muted);font-size:12px;cursor:pointer}
pre{white-space:pre-wrap;font-size:11px;color:#c9d1dc;background:#12151c;padding:8px;border-radius:6px;max-height:260px;overflow:auto}
.end{border-color:#3a4150}.kbd{font-family:ui-monospace,Menlo,monospace;background:#262b37;padding:0 5px;border-radius:4px;font-size:12px}
"""

JS = """
const v=document.getElementById('v'),cards=[...document.querySelectorAll('.card[data-t0]')],now=document.getElementById('now');
function pick(t){let c=null;for(const k of cards){if(t>=+k.dataset.t0-1e-6)c=k;}return c}
function setActive(c,scroll){cards.forEach(k=>k.classList.toggle('active',k===c));if(!c){now.innerHTML='<b>start</b> initial scene';return}
 now.innerHTML='<b>call '+c.dataset.call+'</b> <span class="tool">'+c.dataset.tool+'</span><div>'+c.dataset.note+'</div>';
 if(scroll)c.scrollIntoView({block:'nearest',behavior:'smooth'})}
v.addEventListener('timeupdate',()=>setActive(pick(v.currentTime),true));
cards.forEach(c=>c.addEventListener('click',e=>{if(e.target.tagName==='IMG'||e.target.tagName==='SUMMARY'||e.target.tagName==='PRE')return;v.currentTime=+c.dataset.t0;v.play();setActive(c,false)}));
document.addEventListener('keydown',e=>{if(e.key!=='ArrowLeft'&&e.key!=='ArrowRight')return;const c=pick(v.currentTime);let i=cards.indexOf(c);i+= e.key==='ArrowRight'?1:-1;i=Math.max(0,Math.min(cards.length-1,i));v.currentTime=+cards[i].dataset.t0;setActive(cards[i],true);e.preventDefault()});
setActive(null,false);
"""


def write_html(tdir, t, infos, final, video_path, embed_video=True):
    sim = t.get("sim") or final
    u = t.get("usage") or {}
    rl = t.get("rate_limit") or {}
    ok = bool(t.get("success", final.get("success")))
    title = f"{t.get('task')} · seed {t['seed']} · {t['side']} · k={t['k']} · {t.get('model')} ({t.get('backend', 'claude')}){' · prior tools' if t.get('prior') else ''}"
    H = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
         f"<title>{html.escape(tdir.name)} viewer</title><style>{CSS}</style></head><body>",
         f"<header><h1>{html.escape(tdir.parent.name + '/' + tdir.name)}</h1><span class='badge {'ok' if ok else 'bad'}'>{'SUCCESS' if ok else 'FAIL'}</span>",
         f"<span class='m'>{html.escape(title)}</span></header>",
         f"<div class='goal'>Goal: {html.escape(t.get('instruction', ''))}</div><main><div class='left'>"]
    src = f"data:video/mp4;base64,{b64file(video_path)}" if embed_video else video_path.name
    H.append(f"<video id='v' src='{src}' controls preload='auto'></video><div class='now' id='now'></div>")
    met = [f"reason: {sim.get('reason')}", f"calls: {t.get('n_tool_calls', len(infos))}", f"steps: {sim.get('steps')}", f"wall: {t.get('wall_s')} s"]
    if sim.get("episode_success") is not None:
        met.insert(0, "episodes: " + " ".join("✓" if x else "✗" for x in sim["episode_success"]) + f" ({sum(sim['episode_success'])}/{len(sim['episode_success'])})")
    for k in ("clearance", "max_clearance", "held", "upright", "dist_to_target", "door_angle", "hot_dog_inside", "start_pressed", "released", "lift_max", "pressed", "unlocked", "failed", "inserted", "peg_end_to_socket_bottom_cm", "insert_max_steps", "cap_turn_deg", "cap_turn_max_deg", "opened"):
        if k in sim:
            met.append(f"{k}: {sim[k]:.3f}" if isinstance(sim[k], float) else f"{k}: {sim[k]}")
    if u:
        met.append(f"tokens in {u.get('input_tokens', 0):,} (cached {u.get('cache_read_input_tokens', 0):,}) · out {u.get('output_tokens', 0):,}")
    prim = rl.get("primary") if isinstance(rl, dict) else None
    if isinstance(prim, dict) and "usedPercent" in prim:
        met.append(f"account window used: {prim['usedPercent']}%")
    H.append("<div class='metrics'>" + " ".join(f"<span>{html.escape(m)}</span>" for m in met) + "</div>")
    H.append("<div class='small' style='margin-top:8px'>Click a call to jump the video there; <span class='kbd'>←</span> <span class='kbd'>→</span> step between calls. "
             "Video: third-person camera on top, the agent's three cameras below; one frame per 0.1 s control step.</div></div><div class='right'>")
    # initial scene card
    H.append("<div class='card' data-t0='0' data-call='0' data-tool='initial observation' data-note='Initial scene given to the agent (step 0).'>"
             "<div class='h'><span class='num'>step 0</span><span class='tool'>initial observation</span><span class='t'>t = 0.0 s</span></div>")
    if (tdir / "obs_0000.png").exists():
        H.append(f"<img class='obs' src='data:image/png;base64,{b64file(tdir / 'obs_0000.png')}'>")
        H.append(f"<details><summary>observation text</summary><pre>{html.escape((tdir / 'obs_0000.txt').read_text())}</pre></details>")
    H.append("</div>")
    hits_by_id = {}
    multi = len(t.get("episode_seeds") or [1]) > 1
    for info in infos:
        e = info["entry"]; kind = info["kind"]
        t0 = (info["f0"]) / FPS; t1 = info["f1"] / FPS
        if kind == "episode_end":
            m = info["metrics"]; ok_ep = bool(m.get("success"))
            H.append(f"<div class='card end' data-t0='{t0:.2f}' data-call='{info['call']}' data-tool='episode {info['episode']} end' data-note='{html.escape(str(e.get('episode_end')), quote=True)}'>"
                     f"<div class='h'><span class='num'>episode {info['episode']} ended</span><span class='badge {'ok' if ok_ep else 'bad'}'>{'SUCCESS' if ok_ep else 'FAIL'}</span>"
                     f"<span class='t'>{html.escape(str(e.get('episode_end')))} · t = {t0:.1f} s</span></div>"
                     + (f"<div class='small'>clearance {m['clearance'] * 100:.1f} cm · held {m.get('held')} · upright {m.get('upright')}</div>" if "clearance" in m else "") + "</div>")
            if info["episode"] < len(t.get("episode_seeds") or [1]):
                nxt = info["episode"] + 1
                H.append(f"<div class='card' data-t0='{(t1 - 1):.2f}' data-call='e{nxt}' data-tool='episode {nxt} start' data-note='New layout, same task.'>"
                         f"<div class='h'><span class='num'>episode {nxt} of {len(t['episode_seeds'])}</span><span class='tool'>new layout (seed {t['episode_seeds'][nxt - 1]})</span></div>"
                         + (f"<img class='obs' src='data:image/png;base64,{b64file(tdir / f'obs_e{nxt:02d}_0000.png')}'>" if (tdir / f"obs_e{nxt:02d}_0000.png").exists() else "") + "</div>")
            continue
        tool = {"move": "command" if "cmd" in e else "move_to", "replay": "replay_fingers", "retrieve": e.get("tool") or "retrieve_hand_prior", "rejected": "rejected call", "note": "note"}.get(kind, kind)
        note = e.get("note") or e.get("retrieve") or ""
        H.append(f"<div class='card' data-t0='{t0:.2f}' data-call='{info['call']}' data-tool='{html.escape(tool)}' data-note='{html.escape(note, quote=True)}'>")
        H.append(f"<div class='h'><span class='num'>call {info['call']}</span><span class='tool'>{tool}</span>"
                 f"<span class='t'>t = {t0:.1f}–{t1:.1f} s · steps {info['step0']}→{info['step1']}</span></div>")
        if kind == "rejected":
            H.append(f"<div class='rej'>{html.escape(e['rejected'])}</div>")
        if note:
            H.append(f"<div class='note'>{html.escape(note)}</div>")
        if kind == "retrieve":
            for h in e.get("hits", []):
                hits_by_id[h["id"]] = h
            H.append("<div class='chips'>" + "".join(f"<span class='chip'>{html.escape(h['id'])}: {html.escape(h['text'])} ({h['hand']}, {h.get('score', 0):.2f})</span>" for h in e.get("hits", [])) + "</div>")
            for h in e.get("hits", []):            # the frames the agent actually received (retrieve_past_experience)
                if h.get("sheet") and (tdir / h["sheet"]).exists():
                    H.append(f"<div class='small'>{html.escape(h['id'])}: video frames shown to the agent</div>"
                             f"<img class='obs' src='data:image/jpeg;base64,{b64file(tdir / h['sheet'])}'>")
        if kind == "replay":
            pr = e["prior_replay"]; h = hits_by_id.get(pr["id"], {})
            H.append(f"<div class='chips'><span class='chip side'>{pr['side']} hand</span><span class='chip'>{html.escape(pr['id'])}: {html.escape(h.get('text', pr.get('episode', '')))}</span>"
                     f"<span class='chip'>segment {pr['segment']}</span><span class='chip'>speed x{pr['speed']}</span><span class='chip'>{info.get('frames')} finger frames</span></div>")
        for a in info.get("action", []):
            chips = "".join(f"<span class='chip'>{html.escape(c)}</span>" for c in a["eef"]) + "".join(f"<span class='chip f'>{html.escape(c)}</span>" for c in a["fingers"])
            H.append(f"<div class='chips'><span class='chip side'>{a['side']} hand</span>{chips}</div>")
            H.append(f"<div class='small'>target pose: " + " ".join(f"{k}={v}" for k, v in a["pose"].items()) + f" · mean finger {a['finger_mean']} rad</div>")
        if e.get("tips_requested"):      # fingertip action space: requested vs achieved fingertip positions (cm, wrist frame)
            for sd, req in e["tips_requested"].items():
                ach = (e.get("tips_achieved") or {}).get(sd)
                if sd != t["side"] and t["side"] in A.SIDES:
                    continue
                rows = []
                for k, f in enumerate(A.FINGERS):
                    r = req[k]; txt = f"{f} → ({r[0] * 100:.1f}, {r[1] * 100:.1f}, {r[2] * 100:.1f})"
                    if ach:
                        d = ((ach[k][0] - r[0]) ** 2 + (ach[k][1] - r[1]) ** 2 + (ach[k][2] - r[2]) ** 2) ** 0.5 * 100
                        txt += f" got {d:.1f} cm off"
                    rows.append(f"<span class='chip f'>{html.escape(txt)}</span>")
                H.append(f"<div class='chips'><span class='chip side'>{sd} fingertips cm</span>{''.join(rows)}</div>")
        if kind == "move" and not info.get("action"):
            H.append("<div class='small'>no change in the commanded targets</div>")
        for msg in e.get("approver", []) or []:
            H.append(f"<div class='warn'>approver: {html.escape(msg)}</div>")
        side = t["side"] if t["side"] in A.SIDES else "right"
        forces = info["forces"].get(side, {})
        touching = [f"{f} {v:.1f} N" for f, v in forces.items() if v > 0.05]
        extra = f" · clearance {info['clearance'] * 100:.1f} cm" if "clearance" in info else ""
        H.append(f"<div class='small'>after: fingertip contact {side}: {', '.join(touching) if touching else 'none'}{extra}"
                 + (" · <span style='color:var(--ok)'>success condition met</span>" if info.get("success_now") else "") + "</div>")
        if kind in ("move", "replay", "rejected"):
            img = tdir / (f"obs_e{info.get('episode', 1):02d}_{e['step']:04d}.png" if multi else f"obs_{e['step']:04d}.png")
            if img.exists():
                H.append(f"<img class='obs' src='data:image/png;base64,{b64file(img)}'>")
        if kind in ("move",) and ("targets" in e or "cmd" in e):
            tg = e.get("targets") or e.get("cmd")
            label = f"all {len(tg)} targets" if "targets" in e else f"joint command ({', '.join(tg)} over {e.get('duration', '?')} s)"
            H.append(f"<details><summary>{html.escape(label)}</summary><pre>{html.escape(json.dumps(tg))}</pre></details>")
        H.append("</div>")
    end = {k: sim.get(k) for k in ("reason", "summary", "give_up_reason", "hindsight") if sim.get(k)}
    H.append(f"<div class='card end' data-t0='{(infos[-1]['f1'] if infos else FPS) / FPS:.2f}' data-call='end' data-tool='end of trial' data-note='{html.escape(str(end.get('summary') or end.get('give_up_reason') or sim.get('reason', '')), quote=True)}'>"
             f"<div class='h'><span class='num'>end</span><span class='badge {'ok' if ok else 'bad'}'>{'SUCCESS' if ok else 'FAIL'}</span><span class='t'>{html.escape(str(sim.get('reason')))}</span></div>")
    for k, vv in end.items():
        if k != "reason":
            H.append(f"<div class='note'><b>{k}:</b> {html.escape(str(vv))}</div>")
    if t.get("final_text"):
        H.append(f"<details><summary>model's final message</summary><pre>{html.escape(t['final_text'])}</pre></details>")
    H.append("</div></div></main><script>" + JS + "</script></body></html>")
    (tdir / "viewer.html").write_text("\n".join(H))


def build(tdir, embed_video=True):
    tdir = Path(tdir)
    t = json.loads((tdir / "trial.json").read_text()) if (tdir / "trial.json").exists() else json.loads((tdir / "config.json").read_text())
    rec, infos, final = replay_and_record(tdir, t)
    rec.save(tdir / "rollout.mp4")
    write_html(tdir, t, infos, final, tdir / "rollout.mp4", embed_video)
    print(f"{tdir}: {len(rec.frames)} frames, {len(infos)} calls, success={final.get('success')} -> viewer.html ({(tdir / 'viewer.html').stat().st_size // 1024} KB)")


def index(batch):
    batch = Path(batch)
    rows = []
    for tj in sorted(batch.glob("*/trial.json")):
        t = json.loads(tj.read_text()); sim = t.get("sim") or {}; u = t.get("usage") or {}
        pri = [c for c in t.get("calls", []) if "prior" in c or "replay" in c]
        if sim.get("episode_success") is not None:
            extra_ep = " ".join("✓" if x else "✗" for x in sim["episode_success"])
            sim = {**sim, "episodes": extra_ep}
        rel = tj.parent.name + "/viewer.html"
        extra = ", ".join(f"{k}={sim[k]:.3f}" if isinstance(sim[k], float) else f"{k}={sim[k]}" for k in ("episodes", "clearance", "held", "upright", "dist_to_target", "door_angle", "pressed", "unlocked", "inserted", "peg_end_to_socket_bottom_cm", "cap_turn_deg", "opened") if k in sim)
        rows.append(f"<tr><td>{t['seed']}</td><td>{t['side']}</td><td class='{'ok' if t['success'] else 'bad'}'>{'SUCCESS' if t['success'] else 'FAIL'}</td><td>{sim.get('reason')}</td>"
                    f"<td>{t['n_tool_calls']}</td><td>{len(pri)}</td><td>{html.escape(extra)}</td><td>{u.get('output_tokens', 0):,}</td><td>{t.get('wall_s')}</td><td><a href='{rel}'>viewer</a></td></tr>")
    n_ok = sum(1 for tj in batch.glob("*/trial.json") if json.loads(tj.read_text()).get("success"))
    (batch / "index.html").write_text("<!doctype html><html><head><meta charset='utf-8'><style>body{font:14px -apple-system,Segoe UI,Roboto,sans-serif;background:#0f1115;color:#e6e9ef;padding:20px}"
                                      "table{border-collapse:collapse}td,th{border:1px solid #2a2f3a;padding:4px 10px}a{color:#4c9bff}.ok{color:#3ccf7a;font-weight:600}.bad{color:#ff5c5c;font-weight:600}</style></head><body>"
                                      f"<h2>{html.escape(str(batch))}</h2><p>success {n_ok}/{len(rows)}</p><table><tr><th>seed</th><th>side</th><th>result</th><th>reason</th><th>calls</th><th>prior calls</th><th>metrics</th><th>out tokens</th><th>wall s</th><th></th></tr>"
                                      + "\n".join(rows) + "</table></body></html>")
    print("wrote", batch / "index.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--index", action="store_true", help="treat dirs as batch directories and write index.html")
    ap.add_argument("--no-embed", action="store_true", help="reference rollout.mp4 instead of embedding it")
    a = ap.parse_args()
    for d in a.dirs:
        index(d) if a.index else build(d, embed_video=not a.no_embed)
