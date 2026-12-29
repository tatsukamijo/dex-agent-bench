"""Build the run dashboard: one static page over every coding-agent trial under runs/agent_trials.

    python -m dex_agent_bench.dashboard [--runs runs/agent_trials] [--out runs/dashboard]

Writes <out>/index.html (dex_agent_bench/dashboard_page.html), runs.json (one summary per trial), harness.json (what every
agent is given: the API README, the client source, the task files, the prompt source, the repo commit), and per trial
run/<id>.json (prompt, config, result, the transcript of what the agent said, wrote and ran, the files it left, its
saved camera images, `behavior` = dex_agent_bench.behavior on the logs, `analysis` = the run folder's analysis.json if present) with media/<id>.mp4 (the rollout video of dexicl.trial_viewer, if rendered). No simulator needed.
A trial is any directory with a trial.json; its id is <task>-<tag>-<dir> with underscores turned into hyphens.
"""
import argparse, json, os, re, shutil, subprocess
from multiprocessing import Pool
from pathlib import Path

from dex_agent_bench.behavior import behavior
from dex_agent_bench import configs as CF

ROOT = Path(__file__).resolve().parents[1]
MAX_OUT = 6000            # characters kept of one command's output
MAX_FILE = 60000          # characters kept of one workspace file
TEXT_EXT = {".py", ".md", ".txt", ".json", ".sh", ".yaml", ".yml", ".csv"}
SKIP_WS = {"home", "client", "client_experience", "robot_model", "__pycache__", "policy_runs", "demonstrations", "deps", "pixel_policy"}


def clip(s, n=MAX_OUT):
    s = s if isinstance(s, str) else json.dumps(s)
    return s if len(s) <= n else s[:n * 2 // 3] + f"\n… [{len(s) - n} characters cut] …\n" + s[-n // 3:]


def unwrap(cmd):
    """Codex runs everything as /bin/bash -lc '<script>': show the script."""
    m = re.match(r"^/bin/(?:ba)?sh -lc (['\"])(.*)\1$", cmd or "", flags=re.S)
    if not m:
        return cmd or ""
    body = m.group(2)
    return body.replace("'\\''", "'").replace("'\"'\"'", "'") if m.group(1) == "'" else body.replace('\\"', '"')


def read_stream(d):
    lines = (d / "stream.jsonl").read_text(errors="replace").splitlines() if (d / "stream.jsonl").exists() else []
    ts = [float(x) for x in (d / "stream_ts.txt").read_text().split()] if (d / "stream_ts.txt").exists() else []
    out = []
    for i, l in enumerate(lines):
        try:
            out.append((json.loads(l), ts[i] if i < len(ts) else None))
        except json.JSONDecodeError:
            pass
    return out


def transcript(d):
    """The agent's session as a list of turns: {"kind": "message"|"command"|"file"|"read", ...}; commands carry t0/t1
    (epoch seconds) when the stream was time-stamped."""
    turns, started, pending = [], {}, {}
    for e, ts in read_stream(d):
        t = e.get("type")
        it = e.get("item") or {}
        if t == "item.started" and it.get("id"):                                   # Codex
            started[it["id"]] = ts
        elif t == "item.completed":
            k = it.get("type")
            if k == "agent_message" and (it.get("text") or "").strip():
                turns.append({"kind": "message", "text": it["text"].strip()})
            elif k == "reasoning" and (it.get("text") or "").strip():
                turns.append({"kind": "thinking", "text": clip(it["text"].strip())})
            elif k == "command_execution":
                turns.append({"kind": "command", "command": unwrap(it.get("command")), "output": clip(it.get("aggregated_output") or ""),
                              "exit": it.get("exit_code"), "t0": started.get(it.get("id")), "t1": ts})
            elif k == "file_change":
                turns.append({"kind": "file", "path": ", ".join(c.get("path", "") for c in it.get("changes", [])), "text": ""})
        elif t == "assistant":                                                     # Claude Code stream-json
            for c in (e.get("message") or {}).get("content", []):
                if c.get("type") == "text" and c["text"].strip():
                    turns.append({"kind": "message", "text": c["text"].strip()})
                elif c.get("type") == "tool_use":
                    name, inp = c.get("name"), c.get("input") or {}
                    if name == "Bash":
                        turn = {"kind": "command", "command": inp.get("command", ""), "output": "", "exit": None, "t0": ts, "t1": None}
                    elif name in ("Write", "Edit"):
                        turn = {"kind": "file", "path": inp.get("file_path", ""), "tool": name,
                                "text": clip(inp.get("content") or (f"- {inp.get('old_string', '')}\n+ {inp.get('new_string', '')}"), MAX_FILE)}
                    else:
                        turn = {"kind": "read", "tool": name, "path": inp.get("file_path") or inp.get("pattern") or json.dumps(inp)[:200], "output": ""}
                    pending[c.get("id")] = turn; turns.append(turn)
        elif t == "user":
            content = (e.get("message") or {}).get("content", [])
            for c in content if isinstance(content, list) else []:
                if c.get("type") == "tool_result" and c.get("tool_use_id") in pending:
                    turn = pending.pop(c["tool_use_id"])
                    body = c.get("content")
                    text = body if isinstance(body, str) else "\n".join(b.get("text", "[image]") if b.get("type") == "text" else "[image]" for b in body or [])
                    turn["output"] = clip(text); turn["t1"] = ts
                    if turn["kind"] == "command":
                        turn["exit"] = 1 if c.get("is_error") else 0
    return turns


VIDEO_FPS = 10            # dexicl.trial_viewer: one frame per 0.1 s of simulated time


def video_frames(steps, n_episodes=1):
    """Frame span [f0, f1) of every log entry in the rollout video, following dexicl.trial_viewer.replay: 1 s on the
    initial scene, one frame per two control ticks of a motion, one frame per note, and the holds it adds elsewhere.
    Returns False if the log has an entry whose frame count the log alone does not give."""
    f = 1 + VIDEO_FPS
    for s in steps:
        s["_f0"] = f
        if "episode_end" in s:
            f += 1 + 2 * VIDEO_FPS + (1 + VIDEO_FPS if s.get("episode", 1) < n_episodes else 0)
        elif "cmd" in s:
            f += int(s.get("ticks", 1)) // 2
        elif "force_targets" in s or ("note" in s and not any(k in s for k in ("targets", "prior_replay", "rejected", "retrieve", "inspect"))):
            f += 1
        elif "rejected" in s or "inspect" in s:
            f += 1 + VIDEO_FPS // 2
        elif "retrieve" in s:
            f += 1 + VIDEO_FPS
        elif "prior_replay" in s or "targets" in s:
            return False
        s["_f1"] = f
    return True


def attach_motions(turns, d, n_episodes=1):
    """Per command: the robot motions logged while it ran (count, simulated time span, notes) and where they are in the
    rollout video (v0, v1 and one [v0, v1, note] per motion, in video seconds), when both logs carry times."""
    steps = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines()] if (d / "steps.jsonl").exists() else []
    stamped = [s for s in steps if s.get("ts") and ("cmd" in s or "force_targets" in s or "v0" in s)]
    n_cmd = sum("cmd" in s for s in steps)
    if not stamped:
        return n_cmd, False
    framed = video_frames(steps, n_episodes)
    for s in steps:                                   # video seconds of each entry: logged by the server (Isaac runs), else from the replay's frame rule
        if "v0" in s:
            s["_v0"], s["_v1"] = s["v0"], s["v1"]
        elif framed:
            s["_v0"], s["_v1"] = s["_f0"] / VIDEO_FPS, s["_f1"] / VIDEO_FPS
    for t in turns:
        if t["kind"] != "command" or not t.get("t0") or not t.get("t1"):
            continue
        mine = [s for s in stamped if t["t0"] - 0.5 <= s["ts"] <= t["t1"] + 0.5]
        moves = [s for s in mine if "cmd" in s]
        if mine:
            first = moves[0] if moves else mine[0]
            t["robot"] = {"n": len(moves), "sim0": round(first["t"] - first.get("duration", 0), 2), "sim1": mine[-1]["t"], "episode": mine[0].get("episode", 1),
                          "stopped": [s["stopped"] for s in mine if s.get("stopped")][:4], "notes": [s["note"] for s in mine if s.get("note")][:6]}
            if all("_v0" in s for s in mine):
                def label(s):
                    if "force_targets" in s:
                        return "fingertip force targets: " + ("; ".join(f"{sd} " + ", ".join(f"{f} {v:g} N" for f, v in ft.items()) for sd, ft in s["force_targets"].items()) or "off")
                    return (s.get("note") or "") + (f" [stopped: {s['stopped']}]" if s.get("stopped") else "")
                t["robot"].update(v0=mine[0]["_v0"], v1=mine[-1]["_v1"], moves=[[s["_v0"], s["_v1"], label(s)[:160]] for s in mine])
    return n_cmd, True


def policy_turns(d):
    """A written policy's run as turns: one per decision (policy_log.jsonl), tied to its span of the rollout video."""
    steps = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines()] if (d / "steps.jsonl").exists() else []
    cmds = [s for s in steps if "cmd" in s and "policy" in s]
    log = [json.loads(l) for l in (d / "policy_log.jsonl").read_text().splitlines()] if (d / "policy_log.jsonl").exists() else []
    run = json.loads((d / "policy_run.json").read_text()) if (d / "policy_run.json").exists() else {}
    turns = [{"kind": "message", "text": "A written policy ran this episode; no agent was in the loop. Each turn below is one decision of the policy: it reads the "
              "current camera image(s) and the measured robot state, returns 16 target rows, and the first 4 are issued (0.2 s). "
              "Shown per decision: the policy's own debug state. Run summary: " + json.dumps(run)}]
    for i, e in enumerate(log):
        t = {"kind": "command", "command": f"policy.predict()  # decision {i + 1}, after {e['issued']} issued actions, simulated time {e['sim_t']} s",
             "output": json.dumps(e.get("debug") or {}, indent=1) + f"\npredict took {e['predict_ms']} ms", "exit": 0, "t0": None, "t1": None}
        if i < len(cmds):
            s = cmds[i]
            t["robot"] = {"n": 1, "sim0": round(s["t"] - s.get("duration", 0), 2), "sim1": s["t"], "episode": s.get("episode", 1), "stopped": [], "notes": [s.get("note", "")],
                          "v0": s["v0"], "v1": s["v1"], "moves": [[s["v0"], s["v1"], (s.get("note") or "")[:160]]]}
        turns.append(t)
    return turns, len(cmds), bool(cmds)


def workspace_files(ws):
    out = []
    if not ws.is_dir():
        return out
    for p in sorted(ws.rglob("*")):
        rel = p.relative_to(ws)
        if not p.is_file() or (SKIP_WS & set(rel.parts)) or p.suffix.lower() not in TEXT_EXT or rel.name == "AGENTS.md":
            continue
        out.append({"path": str(rel), "mtime": p.stat().st_mtime, "text": clip(p.read_text(errors="replace"), MAX_FILE)})
    return sorted(out, key=lambda f: f["mtime"])


def workspace_images(ws, dst, rid, limit=40):
    """The composite camera images the agent saved, oldest first, as small JPEGs."""
    from PIL import Image
    files = sorted((p for p in ws.glob("**/*composite*.png") if not (SKIP_WS & set(p.relative_to(ws).parts))), key=lambda p: p.stat().st_mtime) if ws.is_dir() else []
    out = []
    step = max(1, -(-len(files) // limit))
    import base64, io
    for p in files[::step]:                 # inside the run's own JSON: a published page may hold at most 511 files
        try:
            im = Image.open(p).convert("RGB"); im.thumbnail((1000, 1000)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=72)
        except Exception:
            continue
        out.append({"src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), "name": str(p.relative_to(ws))})
    return out


# What the run folders do not record themselves, by tag (runs of 2026-12-02/03). Everything else comes from trial.json
# and server_info.json.
LEGACY_TAG = {"astra_fc": {"force_control": True}}
COMPUTE_TAG = (("h200", "H200"), ("rtx", "RTX 6000"), ("sharpa", "RTX 6000"))
MODEL_SHORT = {"gpt-6-astra": "Astra 6.0", "gpt-6.2-astra": "Astra 6.2", "gpt-6.3-astra": "Astra 6.3", "claude-opus-5-5": "Opus 5.5", "claude-fable-5-2": "Fable 5.2", "claude-opus-5-6": "Opus 5.6", "claude-sonnet-5-6": "Sonnet 5.6", "qwen4-35b-a3b": "Qwen4 35B-A3B"}
OLD_CODEX = "0.163.0"      # the Codex CLI of every run before the version was recorded


def condition(t, tag, d):
    """The experimental condition of a run as explicit factors, with a stable id and a display name. Two runs with the
    same factors are repeats of one condition whatever their tags. Scripted checks (no agent) are kind 'check'."""
    isaac = bool(t.get("simulator")) or str(t.get("task", "")).startswith("rc-")
    policy = t.get("mode") == "code-policy"                  # a written policy runs the robot, no agent in the loop (Pixel Code Policy)
    writer = t.get("mode") == "pixel-code-policy-writer"     # the offline session that wrote such a policy: no robot at all
    offline = writer or t.get("mode") == "human-video-skill-writer"
    seed_code = t.get("seeded_with")                         # code put into the agent's workspace before the run, and where it came from
    info = json.loads((d / "server_info.json").read_text()) if (d / "server_info.json").exists() else {}
    legacy = LEGACY_TAG.get(tag, {})
    model = t.get("model") or "?"
    protocol = t.get("mode_protocol") or ("protocol 1" if t.get("protocol_version") is None else t.get("mode") or "?")
    hands = t.get("embodiment") == "yam+sharpa"
    palm = "palm" in (info.get("wrist_cameras") or "")
    mount = (info.get("wrist_camera_mount") or {}).get("pos_in_wrist_frame")          # recorded from the second in-hand mount on
    wide = palm and bool(mount) and mount[2] < 0
    touch = t.get("tactile") in ("obs", "force")
    force = t.get("tactile") == "force" or bool(legacy.get("force_control"))
    f, name, config, variant = {}, [], None, []
    if isaac:
        f["Robot"] = "two YAM arms, Sharpa Wave hands (22 joints each)" if hands else "two YAM arms, parallel grippers"
        f["Wrist cameras"] = ("in the hand, set back behind the palm: all fingertips in view" if wide else "in the hand, beside the palm: fingertips leave the view when the fingers bend" if palm else
                              "on the wrist, behind the back of the hand" if hands else "on the wrist (the benchmark's mount)")
        f["Touch sensing (what the agent can read)"] = "the measured contact force on each fingertip, in newtons" if touch else "none: the agent gets no force readings"
        f["Force control (what the agent can command)"] = ("a target force per fingertip, which the hand then holds (set_fingertip_force); the agent may still ignore it"
                                                           if force else "none: fingers take joint position targets only")
        name = ["Hands" if hands else "Grippers"] + (["set-back in-hand cameras"] if wide else ["close in-hand cameras"] if palm else ["wrist cameras"] if hands else []) + (["touch"] if touch else []) + (["force control"] if force else [])
        config, variant = (t["config"], list(t.get("config_variant") or [])) if "config" in t else CF.match(t, wide)
        if policy or offline:
            config, variant = None, []
        if config:                                 # a named configuration: the name is the configuration and what differs from it
            name = [CF.CONFIGS[config]["title"]] + variant
            f = {"Configuration": CF.CONFIGS[config]["title"] + ": " + CF.CONFIGS[config]["changed"], **f}
    else:
        f["Force control (what the agent can command)"] = "a target force per fingertip" if force else "none: position targets only"
        name = [MODEL_SHORT.get(model, model), protocol] + (["force control"] if force else [])
    limit, default = t.get("sim_time_per_episode"), (t.get("step_limit") or 0) / 20.0
    if isaac and limit and not offline:
        f["Time limit (simulated)"] = f"{limit:g} s per episode" + (f" (the task's own limit is {default:g} s)" if default and abs(limit - default) > 1e-6 else " (the task's own limit)")
        if config:
            pass                                   # the registry names a limit that differs
        elif default and abs(limit - default) > 1e-6 and t.get("dv_layout") is not None:    # imported-demo tasks: runs with a different limit are a different condition
            name.append(f"{limit:g} s limit")
    if isaac and not policy and not offline and not t.get("harness"):
        f["Internet"] = ("open: web search on and pip installs work; the prompt forbids looking up demonstrations, solutions or source code of the task or its benchmark" if t.get("internet") else
                         "web search off and package installs fail (numpy and Pillow only); the prompt says nothing about it")
    if isaac and not policy and not offline:
        f["Given to the agent besides the instruction"] = ("egocentric video retrieval: " + seed_code if seed_code else None) or "nothing: no demonstrations, no example code"
        if seed_code and not config:
            name.append("egocentric video retrieval")
    if policy or writer:
        pc = t.get("policy_source") or {}
        f = {"Robot": f.get("Robot", "two YAM arms, Sharpa Wave hands (22 joints each)"),
             "Method": "Pixel Code Policy (Jiang et al., arXiv 2611.40331): a coding agent writes a non-neural Python policy offline from demonstrations; the policy then runs the robot from camera images and joint readings, with no agent in the loop",
             "Demonstrations given to the writer": pc.get("demonstrations", "see the writing session"),
             "Writer": pc.get("writer", model), "What the policy sees": "320x180 RGB (top camera; hand cameras if it declares them) and the measured robot state; no instruction, no depth, no touch, no object state",
             **({"Time limit (simulated)": f["Time limit (simulated)"]} if "Time limit (simulated)" in f else {})}
        name = ["Pixel Code Policy", "writing session (offline, no robot)" if writer else "policy rollout" + (" (runner check: demo playback)" if "playback" in tag else " on training layouts (reference)" if "trainlayout" in tag else " on held-out layouts")]
    if t.get("harness") == "rax":                             # a RAX session (rax_backend/): its own harness, our robot
        rx, program = t.get("rax") or {}, t.get("mode") == "rax-program"
        f = {"Robot": f.get("Robot", "two YAM arms, Sharpa Wave hands (22 joints each)"),
             "Method": "RAX (robot-agent-exploration.com) with its own harness, agent instructions and skills: the agent drives the robot itself through robot tools for a fixed number of exploration episodes, writes a program, rehearses it and submits it; the submitted program then runs alone on held-out layouts",
             "Exploration budget": f"{rx.get('exploration_episodes')} episodes on training layouts (manual control and rehearsals together)",
             "Given to the agent besides the instruction": f"RAX's instructions and skills; demonstrations: {rx.get('demonstrations') or 'none'}; scoring rule: not given; reviews of its episodes by another model: {'yes' if rx.get('episode_reviews') else 'no'}; Gemini perception tool: {'yes' if rx.get('external_perception') else 'no'}",
             "What the agent and its program read": ("RGB and depth" if rx.get("observation_profile") == "rgbd" else "RGB") + " from three cameras (640x360) with calibration, and the measured robot state; no touch, no object state",
             **({"Time limit (simulated)": f["Time limit (simulated)"]} if "Time limit (simulated)" in f else {})}
        if not program and t.get("outcome"):
            f["Outcome of the session"] = t["outcome"]
        name = ["RAX", "submitted program on held-out layouts" if program else "exploration session (agent drives the robot)"] + ([] if rx.get("exploration_episodes") in (None, 8) else [f"{rx['exploration_episodes']} exploration episodes"])
    if t.get("mode") == "human-video-skill-writer":           # the offline session that wrote hand code from human clips
        f = {"Robot": "two YAM arms, Sharpa Wave hands (22 joints each)", "What this session is": "offline: a coding agent writes hand-control code from retrieved videos of people; no robot, no simulator",
             "Given to the agent": str(t.get("agent_given"))}
        name = ["Egocentric video retrieval", "code-writing session (offline, no robot)"]
    n_ep = int(t.get("episodes") or 1)
    f["Episodes per session"] = (f"{n_ep}, each on a different training layout, one agent session" if t.get("harness") == "rax" and n_ep > 1 else
                                 f"{n_ep}, same starting scene, one agent session" if n_ep > 1 and isaac else str(n_ep))
    if n_ep > 1:
        name.append(f"{n_ep} episodes")
    f["Protocol"] = protocol; f["Model"] = model
    rank = [int(hands), int(palm) + int(wide), int(touch), int(force), n_ep, protocol != "zero-shot", model]
    cid = re.sub(r"[^a-z0-9]+", "-", " ".join(["rc" if isaac else "mj"] + name + ([] if not isaac else [MODEL_SHORT.get(model, model), protocol])).lower()).strip("-")
    cmd = (d / "agent_cmd.json").read_text() if (d / "agent_cmd.json").exists() else ""
    cli = t.get("agent_cli") or (("Codex " + (re.search(r"codex-(\d+\.\d+\.\d+)", cmd) or [None, OLD_CODEX])[1]) if t.get("backend") == "codex" else
                                 "Claude Code" if t.get("backend") == "claude-code" else None)
    agent = {"config": config, "config_variant": " · ".join(variant), "model_label": MODEL_SHORT.get(model, model), "effort": t.get("effort"), "agent_cli": cli,
             "internet": bool(t.get("internet")), "packages_installed": t.get("packages_installed") or [], "network_use": t.get("network_use")}
    return {**agent, "suite": "robocurve" if isaac else "mujoco", "kind": "agent" if ((policy and "playback" not in tag) or t.get("harness") == "rax") else "check" if t.get("backend") in (None, "none") or tag.endswith("_demo") else "agent",
            "cond": "cond-" + cid, "cond_name": " · ".join(name), "cond_model": MODEL_SHORT.get(model, model), "factors": f, "cond_rank": rank,
            "compute": next((v for k, v in COMPUTE_TAG if k in tag), None) if isaac else None}


def link(src, to):
    """Hard link (same disk, no data copied), a copy where that is not possible."""
    try:
        os.link(src, to)
    except OSError:
        shutil.copy2(src, to)


def try_build(job):
    d, dst = job
    try:
        return build_run(d, dst)
    except Exception as e:
        print("skipped", d, "-", type(e).__name__, e, flush=True)


def build_run(d, dst):
    t = json.loads((d / "trial.json").read_text())
    task = t.get("task", "?")
    tag = d.parent.name
    rid = re.sub(r"[^A-Za-z0-9]+", "-", f"{task}-{tag}-{d.name}").strip("-").lower()
    turns = transcript(d)
    n_robot, synced = attach_motions(turns, d, len(t.get("episode_seeds") or [1]))
    if t.get("mode") == "code-policy":
        turns, n_robot, synced = policy_turns(d)
    if t.get("mode") == "rax-program":                           # a RAX session's submitted program running alone
        steps_ = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines()] if (d / "steps.jsonl").exists() else []
        turns, n_robot, synced = [{"kind": "message", "text": "The program the agent submitted ran this episode alone; no agent was in the loop. "
                                   "Its source is under Files; the session that wrote it is the run tagged '" + tag.rsplit("_L", 1)[0] + "_session'."}], sum("cmd" in s for s in steps_), False
    eps = t.get("episode_results") or []
    last = eps[-1] if eps else {}
    video = None
    src = d / "rollout_small.mp4" if (d / "rollout_small.mp4").exists() else d / "rollout.mp4"
    if src.exists():
        (dst / "media").mkdir(exist_ok=True)
        link(src, dst / "media" / f"{rid}.mp4"); video = f"media/{rid}.mp4"
    usage = t.get("usage") or {}
    summary = {"id": rid, "task": task, "tag": tag, "dir": d.name, "path": str(d), "model": t.get("model"), "backend": t.get("backend"),
               "mode": t.get("mode_protocol") or ("protocol 1" if t.get("protocol_version") is None else t.get("mode")), "seed": t.get("seed"), "side": t.get("side"),
               "started": t.get("started"), "success": bool(t.get("success")), "score": t.get("score"), "simulator": t.get("simulator"), "embodiment": t.get("embodiment"), "tactile": t.get("tactile"), "episode_success": [bool(e.get("success")) for e in eps],
               "reason": last.get("reason"), "wall_s": t.get("wall_s"), "episode_wall_s": t.get("episode_wall_s") or [e.get("wall_s") for e in eps],
               "sim_time": [e.get("sim_time") for e in eps], "sim_budget": t.get("sim_time_per_episode"), "n_commands": sum(x["kind"] == "command" for x in turns),
               "n_robot_motions": n_robot, "tokens_in": usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0),
               "tokens_out": usage.get("output_tokens", 0), "video": video, "instruction": t.get("instruction") or last.get("instruction"), "task_title": t.get("task_title"), "layout": t.get("dv_layout"), **condition(t, tag, d)}
    if not summary["instruction"] and (d / "obs_0000.txt").exists():
        first = (d / "obs_0000.txt").read_text().splitlines()[0]
        summary["instruction"] = first.replace("Instruction: ", "") if first.startswith("Instruction: ") else None
    ws = d / "ws"
    if t.get("mode") in ("code-policy", "rax-program") and t.get("policy_bundle") and Path(t["policy_bundle"]).is_dir():
        ws = Path(t["policy_bundle"])                         # the files tab shows the policy that ran
    detail = {**summary, "synced": synced, "usage": usage, "final_text": t.get("final_text"),
              "system_prompt": (d / "system_prompt.txt").read_text() if (d / "system_prompt.txt").exists() else "",
              "kickoff": (d / "prompt.txt").read_text() if (d / "prompt.txt").exists() else "",
              "config": {k: v for k, v in t.items() if k in ("protocol_version", "mode_protocol", "task", "seed", "side", "model", "effort", "backend", "episodes", "episode_seeds",
                                                              "sim_time_per_episode", "session_wall_s", "max_turns", "agent_given", "agent_tools", "prior", "finger_space",
                                                              "scene_version", "started", "practice_sim_time", "eval_seeds", "workspace_from", "returncode", "simulator", "benchmark_task", "tactile", "embodiment",
                                                              "task_file", "task_title", "step_limit", "simulator_startup_s")},
              "episodes": [{k: v for k, v in e.items() if k not in ("object_init",)} for e in eps],
              "transcript": turns, "files": workspace_files(ws), "images": workspace_images(ws, dst, rid)}
    steps = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines()] if (d / "steps.jsonl").exists() else []
    if any("cmd" in s for s in steps):
        try:
            detail["behavior"] = behavior(turns, steps)         # what the agent did, from the logs alone (dex_agent_bench/behavior.py)
        except Exception as e:                                  # a log shape it does not know must never drop the run
            print(f"  behavior summary skipped for {rid}: {type(e).__name__}: {e}")
    if (d / "analysis.json").exists():                          # a written reading of the run, if someone made one
        detail["analysis"] = json.loads((d / "analysis.json").read_text())
    summary["analysis"] = "analysis" in detail
    (dst / "run").mkdir(exist_ok=True)
    (dst / "run" / f"{rid}.json").write_text(json.dumps(detail))
    return summary


ROBOCURVE_TASKS = Path(os.environ.get("ROBOCURVE_TASKS", "/projects/work/yang-lab/users/tk3817/robocurve/benchmark-tasks/tasks"))


def references(runs, dst):
    """Per task, what a person needs to understand it (dashboard only; no agent is ever given any of this): a video of a
    scripted demo with the parallel grippers that scored 1.0, the task's README and the docstrings of its scorer.
    The video is, in this order: a scripted-demo run of this repo on grippers with score 1.0 (kind 'check'), else
    runs/reference/<task>/video.mp4 with meta.json {"score": 1.0, "source": ...} (the task authors' own demo runner)."""
    import ast
    out = {}
    for task in sorted({r["task"] for r in runs}):
        ref = {}
        own = [r for r in runs if r["task"] == task and r["kind"] == "check" and r.get("model") == "scripted demo" and r.get("score") == 1.0 and r.get("video")
               and r.get("embodiment") in (None, "yam+gripper") and "sharpa" not in r["tag"]]
        ext = ROOT / "runs" / "reference" / task
        if own:
            r = sorted(own, key=lambda r: ("screen" not in r["tag"], r["started"] or ""))[0]
            ref.update({"video": r["video"], "run": r["id"], "score": 1.0, "sim_s": (r.get("sim_time") or [None])[0],
                        "source": "the task file's scripted demo, played through this repo's robot server (three-camera view)"})
        elif (ext / "video.mp4").exists() and (ext / "meta.json").exists():
            meta = json.loads((ext / "meta.json").read_text())
            if meta.get("score") == 1.0:
                (dst / "media").mkdir(exist_ok=True)
                shutil.copy(ext / "video.mp4", dst / "media" / f"ref-{task}.mp4")
                ref.update({"video": f"media/ref-{task}.mp4", "score": 1.0, "source": meta.get("source"), "sim_s": meta.get("sim_s")})
        if "video" in ref:
            ref["demo"] = "Scripted demo with parallel grippers"
        elif task.startswith("rc-dv-"):                       # human teleop demo replayed on the hands, first one that succeeds
            for d in sorted((ROOT / "runs" / "demo_replays" / task[3:]).glob("demo_*")) + sorted((ROOT / "runs" / "pcp" / task[3:] / "demos").glob("demo_*")):
                try:
                    t = json.loads((d / "trial.json").read_text())
                except Exception:
                    continue
                if t.get("success") and (d / "rollout.mp4").exists():
                    (dst / "media").mkdir(exist_ok=True)
                    shutil.copy2(d / "rollout.mp4", dst / "media" / f"ref-{task}.mp4")
                    ref.update({"video": f"media/ref-{task}.mp4", "score": 1.0, "sim_s": (t.get("episode_sim_time") or [None])[0],
                                "demo": "Human teleoperation demo, replayed on this robot",
                                "source": f"DexVerse human teleoperation {d.name.replace('_', ' ')}, replayed on this robot with the hands"})
                    break
        folder = ROBOCURVE_TASKS / task[3:] if task.startswith("rc-") else None
        if folder and folder.is_dir():
            if (folder / "README.md").exists():
                ref["readme"] = clip((folder / "README.md").read_text(), 20000)
            try:
                tj = json.loads((folder / "task.json").read_text())
                ref["task_json"] = {k: tj[k] for k in ("title", "instruction", "description") if k in tj}
            except Exception:
                pass
            files = sorted({r.get("task_file") or "task.py" for r in runs if r["task"] == task} | {"task.py"})
            for f in files:
                try:
                    tree = ast.parse((folder / f).read_text())
                except Exception:
                    continue
                docs = {n.name: ast.get_docstring(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("score", "success")}
                if any(docs.values()):
                    ref["scoring"] = {"file": f, **{k: v for k, v in docs.items() if v}}
                    break
        if ref:
            out[task] = ref
    return out


def harness():
    def read(rel):
        p = ROOT / rel
        return p.read_text() if p.exists() else ""
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h %ad %s", "--date=short"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = "", False
    tasks = {p.parent.name: json.loads(p.read_text()) for p in sorted((ROOT / "tasks").glob("*/task.json"))}
    docs = [("API README the agent reads (clients/mujoco/README.md)", "clients/mujoco/README.md"), ("Robot client (clients/mujoco/robot.py)", "clients/mujoco/robot.py"),
            ("Prompt source (dexicl/agent_prompt.py)", "dexicl/agent_prompt.py"), ("Protocol notes (docs/AGENT.md)", "docs/AGENT.md"),
            ("Robot server (dexicl/robot_server.py)", "dexicl/robot_server.py"), ("Trial runner (dexicl/run_agent_trial.py)", "dexicl/run_agent_trial.py"),
            ("Robocurve tasks: API README the agent reads (clients/yam/README.md)", "clients/yam/README.md"),
            ("Robocurve tasks: robot client (clients/yam/robot.py)", "clients/yam/robot.py"),
            ("Robocurve tasks with Sharpa Wave hands: API README the agent reads (clients/yam_sharpa/README.md)", "clients/yam_sharpa/README.md"),
            ("Robocurve tasks with Sharpa Wave hands: robot client (clients/yam_sharpa/robot.py)", "clients/yam_sharpa/robot.py"),
            ("Robocurve tasks with Sharpa Wave hands: the hands on the YAM arms (dex_agent_bench/yam_sharpa.py)", "dex_agent_bench/yam_sharpa.py"),
            ("Robocurve tasks with Sharpa Wave hands: arm + hand model (tools/yam_sharpa_urdf.py)", "tools/yam_sharpa_urdf.py"),
            ("Robocurve tasks: robot server on Isaac Lab-Arena (dex_agent_bench/yam_server.py)", "dex_agent_bench/yam_server.py"),
            ("Robocurve tasks: trial runner (dex_agent_bench/yam_agent_trial.py)", "dex_agent_bench/yam_agent_trial.py")]
    return {"commit": commit, "dirty": dirty, "tasks": tasks, "docs": [{"title": t, "path": p, "text": read(p)} for t, p in docs]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[str(ROOT / "runs" / "agent_trials")]); ap.add_argument("--out", default=str(ROOT / "runs" / "dashboard"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dst = Path(a.out)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    (dst / "media").mkdir(); (dst / "run").mkdir()
    jobs = [(tj.parent, dst) for root in a.runs for tj in sorted(Path(root).glob("**/trial.json"))
            if "eval" not in tj.parent.parts[-1:] and "_dry" not in tj.parts]
    with Pool(a.workers) as pool:
        runs = [r for r in pool.imap(try_build, jobs, chunksize=4) if r]
    by = {(r["task"], r["tag"], r["dir"]): r for r in runs}
    for r in [r for r in runs if r["tag"].startswith("rescore_")]:      # a replay under a modified metric replaces the original run's score
        o = by.get((r["task"], r["tag"][len("rescore_"):], r["dir"]))
        if o:
            o.update({"rescored": {"score": o["score"], "success": o["success"], "replay": r["id"]}, "score": r["score"], "success": r["success"]})
            f = dst / "run" / f"{o['id']}.json"
            f.write_text(json.dumps({**json.loads(f.read_text()), "rescored": o["rescored"], "score": o["score"], "success": o["success"]}))
            runs.remove(r)
    runs.sort(key=lambda r: (r["task"], r["started"] or ""))
    for r in runs:                                        # the per-run file carries the same condition as the index
        f = dst / "run" / f"{r['id']}.json"
        detail = json.loads(f.read_text()); detail.update({k: r[k] for k in ("cond_name",)}); f.write_text(json.dumps(detail))
    (dst / "runs.json").write_text(json.dumps(runs, indent=1))
    (dst / "harness.json").write_text(json.dumps(harness()))
    (dst / "configs.json").write_text(json.dumps({"current": CF.CURRENT, "configs": CF.CONFIGS,
                                                  "expected": [{"task": t, "group": g, "layouts": ls, "repeats": 5 if g == "Robocurve" else 1} for t, g, ls in CF.expected_runs()]}))
    refs = references(runs, dst)
    (dst / "reference.json").write_text(json.dumps(refs))
    print(f"reference demo video for {sum('video' in v for v in refs.values())} of {len(refs)} tasks; none for: {sorted(t for t in {r['task'] for r in runs} if 'video' not in refs.get(t, {}))}")
    shutil.copy(Path(__file__).with_name("dashboard_page.html"), dst / "index.html")
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    print(f"{len(runs)} runs -> {dst} ({size / 1e6:.1f} MB)")
    for r in runs:
        print(f"  {r['id']:40s} {'success' if r['success'] else 'fail':8s} {r['model']}  wall {r['wall_s']} s  video {'yes' if r['video'] else 'no'}")


if __name__ == "__main__":
    main()
