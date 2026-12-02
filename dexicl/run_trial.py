"""Run one VLM-policy trial through headless Claude Code (`claude -p`) with the MCP sim server.

Usage: python -m dexicl.run_trial --out runs/exp/k3/trial_s1_right --seed 1 --side right --k 3 --model claude-fable-5-1
"""
import argparse, base64, io, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")
from dexicl import prompts as P, actions as A  # noqa: E402
from dexicl.tasks import make_env, CAMERA_LABEL, TASK, DEMO_DIR, MAX_LLM_CALLS  # noqa: E402
from dexicl.demos import load_demos, demo_blocks  # noqa: E402
from dexicl.tasks import MAX_DEMO_IMAGES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PY = Path(os.environ.get("DEXICL_PY", ROOT / ".venv" / "bin" / "python"))   # interpreter for the MCP server (on Torch: the vitra `sim` pixi env)
PRIOR_TOOLS = (("mcp__sim__retrieve_past_experience",) if P.EXPERIENCE_TOOLS == "video" else      # DEXICL_EXPERIENCE_TOOLS, see dexicl.prompts
               ("mcp__sim__retrieve_hand_prior", "mcp__sim__inspect_experience", "mcp__sim__replay_fingers", "mcp__sim__replay_hand"))
# Codex CLI backend (`codex exec`): built-in tools are switched off through feature flags so the agent only sees the sim MCP
# tools, like `claude -p --tools ""`. Checked against codex-cli 0.163.0 (`codex features list`).
CODEX_DISABLED_FEATURES = ("shell_tool", "unified_exec", "view_image", "image_generation", "sleep_tool", "tool_suggest", "apps",
                           "browser_use", "browser_use_external", "computer_use")


def scene_version():
    """Short hash of the files that define the scene and the controller, so a replay can be checked against the trial."""
    import hashlib
    h = hashlib.sha1()
    for f in ("mw_env.py", "pick_env.py", "ipad_env.py", "assembly_env.py", "bottle_env.py", "door_env.py", "dexsuite_env.py", "env.py", "scene.py", "actions.py", "prior.py"):
        pth = Path(__file__).resolve().parent / f
        if pth.exists():
            h.update(pth.read_bytes())
    return h.hexdigest()[:10]


def img_block(arr_or_png):
    if isinstance(arr_or_png, (bytes, bytearray)):
        data = bytes(arr_or_png)
    else:
        b = io.BytesIO(); Image.fromarray(arr_or_png).save(b, format="PNG"); data = b.getvalue()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(data).decode()}}


def initial_observation(seed, side, out):
    env = make_env()
    obs = env.reset(seed=seed, side=side)
    text = obs["text"]
    if A.FINGER_SPACE == "tips":
        from dexicl.prior import FingerPrior, tips_text
        text += "\n" + tips_text(FingerPrior(env), env)
    blocks = [{"type": "text", "text": "Current observation (trial start).\n" + text.split("\n", 1)[1]}]
    Image.fromarray(obs["composite"]).save(out / "obs_0000.png")
    blocks.append({"type": "text", "text": f"cameras {CAMERA_LABEL} (step 0):"})
    blocks.append(img_block(obs["composite"]))
    (out / "obs_0000.txt").write_text(text)
    info = {"instruction": env.instruction, "object_init": env.object_init}
    env.renderer.close()
    return blocks, info


def build_user_message(instruction, demos, obs_blocks):
    content = [{"type": "text", "text": f"Goal: {instruction}"}]
    if A.GRASP_TOOL:
        content.append({"type": "text", "text": "GRASP taxonomy (Feix et al. 2016), the human grasps behind the grasp templates:"})
        content.append(img_block((ROOT / "data" / "grasp_taxonomy_feix2016.png").read_bytes()))
    if demos:
        content.append({"type": "text", "text": (
            f"\nBelow are {len(demos)} expert demonstration(s) of this task on this rig with different initial object "
            "positions" + (" (and possibly the other hand)" if TASK == "can" else " and table heights (and possibly the other hand)" if TASK == "pick" else " and table heights") + ". Each demonstration lists, at every decision step, the observation "
            "(state" + (" and cameras" if TASK in ("can", "pick") else ", with camera images at a subset of the steps") + ") followed by the move_to call the expert issued. Use them to infer the grasp strategy, the "
            "approach geometry and the finger joint values; then solve the new configuration below.")})
        per_demo = max(1, MAX_DEMO_IMAGES // len(demos))
        for i, demo in enumerate(demos):
            content.extend(demo_blocks(demo, i + 1, img_block, max_images=per_demo))
        content.append({"type": "text", "text": "\n=== End of demonstrations. Your trial starts now. ===\n"})
    content.extend(obs_blocks)
    return {"type": "user", "message": {"role": "user", "content": content}}


def build_codex_prompt(instruction, demos, obs_blocks, max_images):
    """Codex takes one text prompt plus attached image files (`-i`), so the content blocks of build_user_message are
    flattened: demo images are saved to files and referenced in the text as [image N]. Returns (text, image_paths)."""
    msg = build_user_message(instruction, demos, obs_blocks)
    parts, images = [], []
    for c in msg["message"]["content"]:
        if c["type"] == "text":
            parts.append(c["text"])
        elif c["type"] == "image":
            images.append(base64.b64decode(c["source"]["data"]))
            parts.append(f"[attached image {len(images)}]")
    return "\n".join(parts), images


def summarize_codex_events(events):
    """`codex exec --json` JSONL: item.completed items (mcp_tool_call / agent_message / reasoning / error) and turn.completed usage."""
    calls, texts, errors = [], [], []
    usage = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}
    result = None
    for e in events:
        t = e.get("type")
        if t == "item.completed":
            it = e.get("item") or {}
            kind = it.get("type", "")
            if "tool_call" in kind or kind in ("mcp_tool_call", "function_call"):
                name = it.get("tool") or it.get("name") or kind
                args = it.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                calls.append({"name": str(name).replace("mcp__sim__", "").replace("sim__", ""), "input": args, "status": it.get("status")})
            elif kind == "agent_message" and (it.get("text") or "").strip():
                texts.append(it["text"])
            elif kind == "error":
                errors.append(it.get("message"))
        elif t == "turn.completed":
            u = e.get("usage") or {}
            usage["input_tokens"] += int(u.get("input_tokens", 0)); usage["output_tokens"] += int(u.get("output_tokens", 0))
            usage["cache_read_input_tokens"] += int(u.get("cached_input_tokens", 0))
            result = {"subtype": "turn.completed", "is_error": False}
        elif t == "turn.failed":
            result = {"subtype": "turn.failed", "is_error": True, "error": (e.get("error") or {}).get("message")}
            errors.append((e.get("error") or {}).get("message"))
        elif t == "error":
            errors.append(e.get("message"))
    if result is not None:
        result["errors"] = errors[-5:]
    return calls, texts, usage, None, result


def parse_stream(path):
    events = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return events


def summarize_events(events):
    calls, texts, usage = [], [], {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}
    rate = None
    result = None
    for e in events:
        t = e.get("type")
        if t == "assistant":
            msg = e["message"]
            for c in msg.get("content", []):
                if c.get("type") == "tool_use":
                    calls.append({"name": c["name"].replace("mcp__sim__", ""), "input": c["input"]})
                elif c.get("type") == "text" and c["text"].strip():
                    texts.append(c["text"])
        elif t == "rate_limit_event":
            rate = e.get("rate_limit_info")
        elif t == "result":
            result = {k: e.get(k) for k in ("subtype", "num_turns", "duration_ms", "total_cost_usd", "is_error")}
            u = e.get("usage") or {}
            for k in usage:
                usage[k] = u.get(k, 0)
    return calls, texts, usage, rate, result


def run_trial(out, seed, side, k, model, demo_dir, max_calls, effort="medium", require_all=True, demo_seeds=None,
              timeout=3600, dry_run=False, claude_bin="claude", prior_port=None, prior_authkey="vitra-prior",
              backend="claude", codex_bin="codex", episodes=1, continue_from=None):
    """continue_from: a finished Codex trial dir; this trial (possibly a different task) then runs in that trial's saved
    conversation, opened by a message that says the environment changed and describes the new scene (task transfer)."""
    out = Path(out).resolve()
    src = json.loads((Path(continue_from) / "trial.json").read_text()) if continue_from else None
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    episode_seeds = [seed + 2 * i for i in range(episodes)]      # same hand parity (odd = right, even = left), new layout each
    demos = load_demos(demo_dir, k, exclude_seed=seed, side=side, seeds=demo_seeds) if k > 0 else []
    obs_blocks, info = initial_observation(seed, side, out)
    user_msg = build_user_message(info["instruction"], demos, obs_blocks)
    (out / "input.jsonl").write_text(json.dumps(user_msg) + "\n")
    prior = prior_port is not None
    sys_prompt = P.system_prompt(max_calls, n_demos=len(demos), prior=prior, episodes=episodes)
    (out / "system_prompt.txt").write_text(sys_prompt)
    mcp_env = {"DEXICL_TRIAL_DIR": str(out), "DEXICL_SEED": str(seed), "DEXICL_SIDE": side, "DEXICL_TASK": TASK,
               "DEXICL_MAX_CALLS": str(max_calls), "DEXICL_REQUIRE_ALL": "1" if require_all else "0",
               "DEXICL_EPISODE_SEEDS": ",".join(map(str, episode_seeds)),
               "MUJOCO_GL": "egl", "PYTHONPATH": str(ROOT)}
    for k_ in ("__EGL_VENDOR_LIBRARY_FILENAMES", "VITRA_ROOT", "DEXICL_FINGER_SPACE", "DEXICL_PRIOR_PROMPT", "DEXICL_MW_GOAL", "DEXICL_HAND_CAM", "DEXICL_EXPERIENCE_TOOLS", "DEXICL_EXPERIENCE_K", "DEXICL_EXPERIENCE_VIEW", "DEXICL_POSE_WORDS", "DEXICL_REFLECT", "DEXICL_STOP_ON_SUCCESS", "DEXICL_IPAD_RULE", "DEXICL_ASSEMBLY_RULE"):
        if k_ in os.environ:
            mcp_env[k_] = os.environ[k_]
    if prior:   # VITRA-1M hand-prior tools (dexicl.prior) served by tools/vitra1m/prior_server.py
        mcp_env.update({"DEXICL_PRIOR_PORT": str(prior_port), "DEXICL_PRIOR_AUTHKEY": prior_authkey})
    mcp_cfg = {"mcpServers": {"sim": {"command": str(PY), "args": ["-m", "dexicl.mcp_server"], "env": mcp_env}}}
    (out / "mcp.json").write_text(json.dumps(mcp_cfg))
    config = {"task": TASK, "seed": seed, "side": side, "k": k, "demo_seeds": [d["seed"] for d in demos], "demo_sides": [d["side"] for d in demos],
              "model": model, "effort": effort, "max_calls": max_calls, "require_all": require_all, "object_init": info["object_init"],
              "instruction": info["instruction"], "prior": prior, "prior_prompt": P.PRIOR_PROMPT if prior else None, "experience_tools": P.EXPERIENCE_TOOLS if prior else None, "experience_k": P.EXPERIENCE_K if prior and P.EXPERIENCE_TOOLS == "video" else None, "experience_view": P.EXPERIENCE_VIEW if prior and P.EXPERIENCE_TOOLS == "video" else None, "finger_space": A.FINGER_SPACE, "grasp_tool": A.GRASP_TOOL, "scene_notes": os.environ.get("DEXICL_SCENE_NOTES", "1"), "pose_words": A.POSE_WORDS, "reflect": P.REFLECT if prior and P.EXPERIENCE_TOOLS == "video" else None, "stop_on_success": os.environ.get("DEXICL_STOP_ON_SUCCESS", "0") == "1", "episodes": episodes, "episode_seeds": episode_seeds, "backend": backend,
              "scene_version": scene_version(), "mw_goal": os.environ.get("DEXICL_MW_GOAL", "full"), "ipad_rule": os.environ.get("DEXICL_IPAD_RULE", "free") if TASK == "ipad" else None, "assembly_rule": os.environ.get("DEXICL_ASSEMBLY_RULE", "free") if TASK == "assembly" else None, "hand_cam": os.environ.get("DEXICL_HAND_CAM", "inhand"), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    if backend == "codex":
        # Codex app-server with the sim tools as dynamic tools (dexicl.codex_client): the system prompt replaces Codex's base
        # instructions, images are interleaved with the text, every built-in tool is disabled, the sim runs in this process.
        text, images = build_codex_prompt(info["instruction"], demos, obs_blocks, MAX_DEMO_IMAGES)
        img_paths = []
        for i, data in enumerate(images, 1):
            pth = out / f"prompt_image_{i:02d}.png"; pth.write_bytes(data); img_paths.append(pth)
        if src:
            text = transfer_preface(src, episodes, max_calls) + text
        (out / "prompt.txt").write_text(text)
        if dry_run:
            return config
        os.environ.update(mcp_env)                       # dexicl.mcp_server reads its trial settings at import
        tools = codex_tools(prior)
        from dexicl.codex_client import run_codex_trial
        t0 = time.time()
        calls, texts, usage, rate, result, rc = run_codex_trial(out, text, img_paths, sys_prompt, model, effort, tools, max_calls * episodes,
                                                                codex_bin=codex_bin, timeout=timeout,
                                                                resume_thread=(src["claude_result"] or {}).get("thread_id") if src else None)
    else:
        if dry_run:
            return config
        cmd = [claude_bin, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--model", model, "--effort", effort, "--system-prompt", sys_prompt, "--tools", "",
               "--mcp-config", str(out / "mcp.json"), "--strict-mcp-config",
               "--allowedTools", "mcp__sim__move_to", "mcp__sim__done", "mcp__sim__give_up", *(("mcp__sim__grasp", "mcp__sim__release") if A.GRASP_TOOL else ()), *(PRIOR_TOOLS if prior else ()),
               "--max-turns", str(episodes * max_calls + episodes + 2), "--setting-sources", "", "--no-session-persistence"]
        env = {k_: v for k_, v in os.environ.items() if k_ not in ("ANTHROPIC_API_KEY", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
        t0 = time.time()
        with open(out / "input.jsonl") as fin, open(out / "stream.jsonl", "w") as fout, open(out / "stderr.txt", "w") as ferr:
            try:
                proc = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=ferr, env=env, cwd=str(out), timeout=timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = -9
        events = parse_stream(out / "stream.jsonl")
        calls, texts, usage, rate, result = summarize_events(events)
    res_path = out / "result.json"
    sim_result = json.loads(res_path.read_text()) if res_path.exists() else None
    if sim_result is None:
        sim_result = replay_score(out, seed, side)
    init_match = None
    if (out / "server_obs_0000.txt").exists():   # state text must match exactly; pixels may differ by GPU nondeterminism
        init_match = (out / "server_obs_0000.txt").read_text() == (out / "obs_0000.txt").read_text()
    ep_res = sorted(out.glob("result_e*.json"))
    summary = {**config, "returncode": rc, "wall_s": round(time.time() - t0, 1), "n_tool_calls": len(calls), "init_match": init_match,
               "episode_results": [json.loads(f.read_text()) for f in ep_res],
               "calls": [c["name"] for c in calls], "usage": usage, "rate_limit": rate, "claude_result": result,
               "final_text": texts[-1][:2000] if texts else "", "sim": sim_result,
               "success": bool(sim_result and sim_result.get("success")),
               "continued_from": str(Path(continue_from).resolve()) if continue_from else None}
    (out / "trial.json").write_text(json.dumps(summary, indent=1))
    return summary


def transfer_preface(src, episodes, max_calls):
    """Opening of a task-transfer trial: the environment changed after the source trial's episodes."""
    notes = P.embodiment_notes()
    scene = "Scene: " + notes.split("Scene: ", 1)[1].split("An inverse-kinematics layer", 1)[0] if "Scene: " in notes else notes
    n_src = len(src.get("episode_results") or [])
    return (f"The previous task is over ({n_src} episode(s) of: {src.get('instruction', '')}). The environment has now changed: "
            f"same robot, same tools, same table and cameras, but a different object and a new task. This new task has {episodes} "
            f"episode(s), each with its own budget of {max_calls} calls. The scene description below replaces the scene "
            f"part of your instructions; everything else in them (embodiment, action space, cameras, tool use) still holds. "
            f"Use what you learned in the previous task where it applies.\n\n{scene}\n")


def codex_tools(prior):
    """{name: (callable, description, input schema)} of the sim tools for the Codex backend (dexicl.mcp_server, already
    configured through os.environ)."""
    from dexicl import mcp_server as S
    tool_fns = {"move_to": S.move_to, "done": S.done, "give_up": S.give_up}
    if A.GRASP_TOOL:
        tool_fns["grasp"] = S.grasp
        tool_fns["release"] = S.release
    if prior and P.EXPERIENCE_TOOLS == "video":
        tool_fns["retrieve_past_experience"] = S.retrieve_past_experience
        if P.REFLECT:
            tool_fns["analyze_failure"] = S.analyze_failure
    elif prior:
        tool_fns.update({"retrieve_hand_prior": S.retrieve_hand_prior, "inspect_experience": S.inspect_experience, "replay_fingers": S.replay_fingers, "replay_hand": S.replay_hand})
    specs = {t.name: t for t in S.mcp._tool_manager.list_tools()}
    return {n: (fn, specs[n].description, specs[n].parameters) for n, fn in tool_fns.items()}


def resume_trial(out, more, prior_port=None, prior_authkey="vitra-prior", timeout=3600, codex_bin="codex"):
    """Continue a finished Codex trial for `more` episodes in its saved conversation (the agent keeps everything it saw).
    Episodes, steps, observations and results are appended in the same trial directory; trial.json and config.json are
    updated so the viewer renders all episodes as one trial. The trial settings (task, tools, reflection, ...) are the
    original ones from mcp.json: __main__ re-executes with them before dexicl.prompts is imported."""
    out = Path(out).resolve()
    t = json.loads((out / "trial.json").read_text())
    thread = (t.get("claude_result") or {}).get("thread_id")
    if t.get("backend") != "codex" or not thread:
        raise SystemExit(f"{out}: not resumable (only Codex trials run with a saved conversation have a thread id)")
    n_old = len(t["episode_results"])
    seeds = t["episode_seeds"][:n_old]
    seeds += [seeds[-1] + 2 * i for i in range(1, more + 1)]       # same hand parity, new layouts
    mcp_env = json.loads((out / "mcp.json").read_text())["mcpServers"]["sim"]["env"]
    mcp_env.update({"DEXICL_EPISODE_SEEDS": ",".join(map(str, seeds)), "DEXICL_EPISODE_START": str(n_old + 1)})
    prior = bool(t.get("prior"))
    if prior:
        if prior_port is None:
            raise SystemExit("this trial used the hand-prior tools: pass --prior-port")
        mcp_env.update({"DEXICL_PRIOR_PORT": str(prior_port), "DEXICL_PRIOR_AUTHKEY": prior_authkey})
    os.environ.update(mcp_env)
    tools = codex_tools(prior)
    from dexicl import mcp_server as S
    from dexicl.codex_client import run_codex_trial
    text, img = S.resume_message(more)
    k = len(t.get("resumes", [])) + 1
    t0 = time.time()
    calls, texts, usage, rate, result, rc = run_codex_trial(out, text, [img], None, t["model"], t["effort"], tools, t["max_calls"] * more,
                                                            codex_bin=codex_bin, timeout=timeout, resume_thread=thread,
                                                            log_name=f"stream_resume{k}.jsonl")
    cfg = json.loads((out / "config.json").read_text())
    cfg.update({"episodes": len(seeds), "episode_seeds": seeds})
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    res_path = out / "result.json"
    if res_path.stat().st_mtime < t0:                    # not rewritten: the agent stopped without ending the last episode
        sim_result = replay_score(out, t["seed"], t["side"])
    else:
        sim_result = json.loads(res_path.read_text())
    seg = {"episodes": more, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "returncode": rc, "wall_s": round(time.time() - t0, 1),
           "n_tool_calls": len(calls), "usage": usage, "rate_limit": rate, "claude_result": result}
    t.update({"episodes": len(seeds), "episode_seeds": seeds, "resumes": t.get("resumes", []) + [seg],
              "n_tool_calls": t["n_tool_calls"] + len(calls), "calls": t["calls"] + [c["name"] for c in calls],
              "usage": usage, "rate_limit": rate, "final_text": texts[-1][:2000] if texts else t.get("final_text", ""),
              "episode_results": [json.loads(f.read_text()) for f in sorted(out.glob("result_e*.json"))],
              "sim": sim_result, "success": bool(sim_result and sim_result.get("success"))})
    (out / "trial.json").write_text(json.dumps(t, indent=1))
    return t


def replay_score(out, seed, side):
    """Score a trial from its step log by deterministic replay (used when the model stopped without done/give_up)."""
    steps_path = Path(out) / "steps.jsonl"
    actions = []   # ("move", targets dict) or ("prior", {side, q})
    if steps_path.exists():
        for line in open(steps_path):
            e = json.loads(line)
            if "prior_replay" in e:
                actions.append(("prior", e["prior_replay"]))
            elif "targets" in e and "rejected" not in e:
                actions.append(("move", e["targets"]))
    cfg = json.loads((Path(out) / "config.json").read_text()) if (Path(out) / "config.json").exists() else {}
    ep_seeds = cfg.get("episode_seeds") or [seed]
    last_ep = max([e.get("episode", 1) for e in (json.loads(l) for l in open(steps_path))] or [1]) if steps_path.exists() else 1
    env = make_env(render=False)
    env.reset(seed=ep_seeds[last_ep - 1], side=side)
    for line in (open(steps_path) if steps_path.exists() else []):   # replay only the last (unfinished) episode
        e = json.loads(line)
        if e.get("episode", 1) != last_ep:
            continue
        if "prior_replay" in e:
            from dexicl.prior import replay_dense
            replay_dense(env, e["prior_replay"]["side"], np.asarray(e["prior_replay"]["q"]), eef=e["prior_replay"].get("eef"))
        elif "targets" in e and "rejected" not in e:
            env.execute(A.dict_to_vec(e["targets"], default=env.cmd))
    env.settle(1.0)
    res = {"reason": "ended_without_done", "seed": seed, "side": side, "calls": len(actions), "object_init": env.object_init, **env.metrics(),
           "episode": last_ep, "n_episodes": len(ep_seeds)}
    (Path(out) / "result.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--side", default="bimanual" if TASK in ("microwave", "ipad", "assembly", "bottle", "door", "cabinet") else "right")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--model", default="claude-fable-5-1")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--demo-dir", default=str(DEMO_DIR))
    ap.add_argument("--max-calls", type=int, default=MAX_LLM_CALLS)
    ap.add_argument("--partial", action="store_true", help="allow partial targets (transcript behaviour)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prior-port", type=int, default=None, help="port of tools/vitra1m/prior_server.py: enables the VITRA-1M hand-prior tools")
    ap.add_argument("--prior-authkey", default="vitra-prior")
    ap.add_argument("--backend", default="claude", choices=("claude", "codex"), help="claude: `claude -p`; codex: `codex exec` (OpenAI models)")
    ap.add_argument("--episodes", type=int, default=1, help="episodes per trial in one conversation (seeds seed, seed+2, ...)")
    ap.add_argument("--continue-from", default=None, help="finished Codex trial dir whose conversation this trial continues (task transfer; --task sets the new task)")
    ap.add_argument("--task", default=None, help="--continue-from: task of the new trial (default: the source trial's task)")
    ap.add_argument("--resume", default=None, help="trial dir of a finished Codex trial to continue in its saved conversation")
    ap.add_argument("--more", type=int, default=5, help="--resume: number of additional episodes")
    a, _ = ap.parse_known_args(["--out", "_", "--seed", "0"] + sys.argv[1:]) if "--resume" in sys.argv else (ap.parse_args(), None)
    if a.resume:
        if os.environ.get("DEXICL_RESUMING") != "1":     # re-run with the trial's own settings so dexicl.prompts sees them
            env_ = json.loads((Path(a.resume) / "mcp.json").read_text())["mcpServers"]["sim"]["env"]
            os.environ.update({k_: v for k_, v in env_.items() if k_ not in ("DEXICL_PRIOR_PORT", "DEXICL_PRIOR_AUTHKEY")})
            os.environ["DEXICL_RESUMING"] = "1"
            os.execv(sys.executable, [sys.executable, "-m", "dexicl.run_trial", *sys.argv[1:]])
        s = resume_trial(a.resume, a.more, prior_port=a.prior_port, prior_authkey=a.prior_authkey)
        print(json.dumps({k_: s.get(k_) for k_ in ("seed", "side", "success", "n_tool_calls", "episodes")}, indent=1))
        sys.exit(0)
    if a.continue_from and os.environ.get("DEXICL_RESUMING") != "1":   # same tool settings as the source conversation
        env_ = json.loads((Path(a.continue_from) / "mcp.json").read_text())["mcpServers"]["sim"]["env"]
        keep = ("DEXICL_FINGER_SPACE", "DEXICL_PRIOR_PROMPT", "DEXICL_HAND_CAM", "DEXICL_EXPERIENCE_TOOLS", "DEXICL_EXPERIENCE_K",
                "DEXICL_EXPERIENCE_VIEW", "DEXICL_POSE_WORDS", "DEXICL_REFLECT", "DEXICL_STOP_ON_SUCCESS")
        os.environ.update({k_: v for k_, v in env_.items() if k_ in keep})
        os.environ["DEXICL_TASK"] = a.task or env_["DEXICL_TASK"]
        os.environ["DEXICL_RESUMING"] = "1"
        os.execv(sys.executable, [sys.executable, "-m", "dexicl.run_trial", *sys.argv[1:]])
    s = run_trial(a.out, a.seed, a.side, a.k, a.model, a.demo_dir, a.max_calls, a.effort, not a.partial, dry_run=a.dry_run,
                  prior_port=a.prior_port, prior_authkey=a.prior_authkey, backend=a.backend, episodes=a.episodes, continue_from=a.continue_from)
    print(json.dumps({k_: v for k_, v in s.items() if k_ in ("seed", "side", "k", "success", "n_tool_calls", "usage", "wall_s", "returncode")}, indent=1))
