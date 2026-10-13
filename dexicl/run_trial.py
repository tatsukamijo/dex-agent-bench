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
PY = ROOT / ".venv" / "bin" / "python"


def img_block(arr_or_png):
    if isinstance(arr_or_png, (bytes, bytearray)):
        data = bytes(arr_or_png)
    else:
        b = io.BytesIO(); Image.fromarray(arr_or_png).save(b, format="PNG"); data = b.getvalue()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(data).decode()}}


def initial_observation(seed, side, out):
    env = make_env()
    obs = env.reset(seed=seed, side=side)
    blocks = [{"type": "text", "text": "Current observation (trial start).\n" + obs["text"].split("\n", 1)[1]}]
    Image.fromarray(obs["composite"]).save(out / "obs_0000.png")
    blocks.append({"type": "text", "text": f"cameras {CAMERA_LABEL} (step 0):"})
    blocks.append(img_block(obs["composite"]))
    (out / "obs_0000.txt").write_text(obs["text"])
    info = {"instruction": env.instruction, "object_init": env.object_init}
    env.renderer.close()
    return blocks, info


def build_user_message(instruction, demos, obs_blocks):
    content = [{"type": "text", "text": f"Goal: {instruction}"}]
    if demos:
        content.append({"type": "text", "text": (
            f"\nBelow are {len(demos)} expert demonstration(s) of this task on this rig with different initial object "
            "positions" + (" (and possibly the other hand)" if TASK == "can" else " and table heights") + ". Each demonstration lists, at every decision step, the observation "
            "(state" + (" and cameras" if TASK == "can" else ", with camera images at a subset of the steps") + ") followed by the move_to call the expert issued. Use them to infer the grasp strategy, the "
            "approach geometry and the finger joint values; then solve the new configuration below.")})
        per_demo = max(1, MAX_DEMO_IMAGES // len(demos))
        for i, demo in enumerate(demos):
            content.extend(demo_blocks(demo, i + 1, img_block, max_images=per_demo))
        content.append({"type": "text", "text": "\n=== End of demonstrations. Your trial starts now. ===\n"})
    content.extend(obs_blocks)
    return {"type": "user", "message": {"role": "user", "content": content}}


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
              timeout=3600, dry_run=False, claude_bin="claude"):
    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    demos = load_demos(demo_dir, k, exclude_seed=seed, side=side, seeds=demo_seeds) if k > 0 else []
    obs_blocks, info = initial_observation(seed, side, out)
    user_msg = build_user_message(info["instruction"], demos, obs_blocks)
    (out / "input.jsonl").write_text(json.dumps(user_msg) + "\n")
    sys_prompt = P.system_prompt(max_calls, n_demos=len(demos))
    (out / "system_prompt.txt").write_text(sys_prompt)
    mcp_cfg = {"mcpServers": {"sim": {"command": str(PY), "args": ["-m", "dexicl.mcp_server"],
                                      "env": {"DEXICL_TRIAL_DIR": str(out), "DEXICL_SEED": str(seed), "DEXICL_SIDE": side, "DEXICL_TASK": TASK,
                                              "DEXICL_MAX_CALLS": str(max_calls), "DEXICL_REQUIRE_ALL": "1" if require_all else "0",
                                              "MUJOCO_GL": "egl", "PYTHONPATH": str(ROOT)}}}}
    (out / "mcp.json").write_text(json.dumps(mcp_cfg))
    config = {"task": TASK, "seed": seed, "side": side, "k": k, "demo_seeds": [d["seed"] for d in demos], "demo_sides": [d["side"] for d in demos],
              "model": model, "effort": effort, "max_calls": max_calls, "require_all": require_all, "object_init": info["object_init"],
              "instruction": info["instruction"], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    if dry_run:
        return config
    cmd = [claude_bin, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--model", model, "--effort", effort, "--system-prompt", sys_prompt, "--tools", "",
           "--mcp-config", str(out / "mcp.json"), "--strict-mcp-config",
           "--allowedTools", "mcp__sim__move_to", "mcp__sim__done", "mcp__sim__give_up",
           "--max-turns", str(max_calls + 2), "--setting-sources", "", "--no-session-persistence"]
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
    summary = {**config, "returncode": rc, "wall_s": round(time.time() - t0, 1), "n_tool_calls": len(calls), "init_match": init_match,
               "calls": [c["name"] for c in calls], "usage": usage, "rate_limit": rate, "claude_result": result,
               "final_text": texts[-1][:2000] if texts else "", "sim": sim_result,
               "success": bool(sim_result and sim_result.get("success"))}
    (out / "trial.json").write_text(json.dumps(summary, indent=1))
    return summary


def replay_score(out, seed, side):
    """Score a trial from its step log by deterministic replay (used when the model stopped without done/give_up)."""
    steps_path = Path(out) / "steps.jsonl"
    targets = []
    if steps_path.exists():
        for line in open(steps_path):
            e = json.loads(line)
            if "targets" in e and "rejected" not in e:
                targets.append(e["targets"])
    env = make_env(render=False)
    env.reset(seed=seed, side=side)
    for t in targets:
        env.execute(A.dict_to_vec(t, default=env.cmd))
    env.settle(1.0)
    res = {"reason": "ended_without_done", "seed": seed, "side": side, "calls": len(targets), "object_init": env.object_init, **env.metrics()}
    (Path(out) / "result.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--side", default="right" if TASK == "can" else "bimanual")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--model", default="claude-fable-5-1")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--demo-dir", default=str(DEMO_DIR))
    ap.add_argument("--max-calls", type=int, default=MAX_LLM_CALLS)
    ap.add_argument("--partial", action="store_true", help="allow partial targets (transcript behaviour)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    s = run_trial(a.out, a.seed, a.side, a.k, a.model, a.demo_dir, a.max_calls, a.effort, not a.partial, dry_run=a.dry_run)
    print(json.dumps({k_: v for k_, v in s.items() if k_ in ("seed", "side", "k", "success", "n_tool_calls", "usage", "wall_s", "returncode")}, indent=1))
