"""Turn one RAX session (third_party/rax, backend `yam`) into run folders the dashboard reads.

    PYTHONPATH=. python rax_backend/to_dashboard.py <session dir> [--tag rax_astra] [--runs runs/agent_trials]

Writes, under runs/agent_trials/rc-<task>/:
    <tag>_session/s1      the agent's session: its transcript, every exploration and rehearsal episode (one video,
                          episodes back to back), the workspace it left (code/, memory/)
    <tag>_L<layout>/s1    one per held-out layout: the submitted program running alone
Can be run on a session that is still going: it writes what exists so far."""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_FIELDS = ("simulator", "benchmark_task", "embodiment", "task_file", "task_title", "instruction", "side", "step_limit", "sim_time_per_episode")
METHOD = ("RAX (robot-agent-exploration.com), its own harness and agent instructions: the agent drives the robot itself through "
          "robot tools for a fixed number of exploration episodes, writes a program, rehearses it, and submits it; the "
          "submitted program then runs alone on held-out layouts")


def jload(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, json.JSONDecodeError):
        return default


def episodes(session):
    """Every simulator episode of the session, oldest first: {dir (the sim folder), reset, summary, result}."""
    out = []
    for reset in session.glob("**/sim/reset.json"):
        d = reset.parent
        r = jload(reset, {})
        out.append({"dir": d, "reset": r, "summary": jload(d / "summary.json", {}), "result": jload(d / "trial" / "result.json", {}),
                    "outcome": jload(d / "evaluation_outcome.json", {})})
    return sorted(out, key=lambda e: e["reset"].get("started_at_unix_s", 0))


def text_of(result):
    """The text of an MCP tool result, images replaced by a marker."""
    parts = []
    for c in (result or {}).get("content") or []:
        parts.append(c.get("text", "") if c.get("type") == "text" else f"[{c.get('type', 'content')}]")
    return "\n".join(parts)


def transcript(session):
    """The Codex session files as the dashboard's stream: (event, epoch seconds) pairs, plus token use and the last message."""
    events, usage, final = [], {}, ""
    for f in sorted((session / "codex-home" / "sessions").glob("**/*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            p = e.get("payload") or {}
            if e.get("type") == "token_usage_record" and p.get("thread_token_usage"):
                usage[p.get("thread_id")] = p["thread_token_usage"]          # running total of that thread
            if e.get("type") != "event_msg" or p.get("type") != "item_completed":
                continue
            it, t0, t1 = p.get("item") or {}, (p.get("started_at_ms") or 0) / 1e3, (p.get("completed_at_ms") or 0) / 1e3
            kind, iid = it.get("type"), it.get("id")
            if kind == "AgentMessage":
                text = "\n".join(c.get("text", "") for c in it.get("content") or [])
                final = text or final
                item = {"type": "agent_message", "text": text}
            elif kind == "CommandExecution":
                cmd = it.get("command")
                item = {"type": "command_execution", "command": cmd[-1] if isinstance(cmd, list) and cmd else str(cmd),
                        "aggregated_output": it.get("aggregated_output") or "", "exit_code": it.get("exit_code")}
            elif kind == "McpToolCall":
                args = json.dumps(it.get("arguments") or {})
                item = {"type": "command_execution", "command": f"[robot tool] {it.get('tool')} {args if len(args) < 3000 else args[:3000] + ' …'}",
                        "aggregated_output": text_of(it.get("result")) or json.dumps(it.get("error") or ""), "exit_code": 0 if it.get("status") == "completed" else 1}
            else:
                continue
            events.append(({"type": "item.started", "item": {"id": iid, "type": item["type"]}}, t0))
            events.append(({"type": "item.completed", "item": {"id": iid, **item}}, t1))
    total = {k: sum(u.get(k, 0) for u in usage.values()) for k in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")}
    return events, {"input_tokens": total["input_tokens"] - total["cached_input_tokens"], "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": total["cached_input_tokens"], "output_tokens": total["output_tokens"],
                    "reasoning_output_tokens": total["reasoning_output_tokens"]}, final


def join_videos(eps, dst, width=640):
    """The episodes' videos back to back in one file; returns each episode's start time in it (seconds)."""
    import imageio
    from PIL import Image
    starts, t, writer, fps = [], 0.0, None, 10
    for e in eps:
        src = e["dir"] / "trial" / "rollout.mp4"
        starts.append(t)
        if not src.exists():
            continue
        try:
            reader = imageio.get_reader(src)
            fps = reader.get_meta_data().get("fps", fps)
        except Exception:                                   # an episode still running: its video is not closed yet
            continue
        for frame in reader:
            im = Image.fromarray(frame)
            if im.width > width:
                im = im.resize((width, int(im.height * width / im.width) // 2 * 2))
            if writer is None:
                writer = imageio.get_writer(dst, fps=fps, codec="libx264", quality=6, macro_block_size=1)
            writer.append_data(__import__("numpy").asarray(im)); t += 1.0 / fps
        reader.close()
    if writer is not None:
        writer.close()
    return starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("--tag", default="rax_astra"); ap.add_argument("--runs", default=str(ROOT / "runs" / "agent_trials"))
    a = ap.parse_args()
    S = Path(a.session).resolve()
    cfg, state, life = jload(S / "configuration.json", {}), jload(S / "state.json", {}), jload(S / "agent-lifecycle.json", {})
    conf = state.get("configuration") or cfg
    task = "rc-" + str(conf.get("task") or cfg.get("task")).replace("_", "-")
    base = Path(a.runs) / task
    other = next((t for t in (jload(p, {}) for p in sorted(base.glob("*/s*/trial.json")) if not p.parts[-3].startswith("rax_"))
                  if all(t.get(k) for k in ("simulator", "instruction", "step_limit", "embodiment"))), {})      # a run of this task that records the task's own facts
    common = {"protocol_version": 2, "harness": "rax", "task": task, **{k: other.get(k) for k in TASK_FIELDS}, "tactile": None,
              "model": conf.get("agent_model") or "gpt-6-astra", "effort": conf.get("agent_effort"), "seed": 1,
              "rax": {"session": str(S), "exploration_episodes": len(conf.get("exploration_seeds") or []), "formal_episodes": conf.get("formal_episodes"),
                      "observation_profile": conf.get("observation_profile"), "task_rules": conf.get("task_rules"), "demonstrations": conf.get("expert_demonstrations", 0),
                      "external_perception": conf.get("external_perception"), "episode_reviews": conf.get("episode_reviews")}}
    if other.get("step_limit"):
        common["sim_time_per_episode"] = other["step_limit"] / 20.0        # RAX episodes run to the task's own limit (20 Hz)
    eps = episodes(S)
    explore, formal = [e for e in eps if e["reset"].get("collection") == 0], [e for e in eps if e["reset"].get("collection") == 1]

    # 1. the agent's session
    d = base / f"{a.tag}_session" / "s1"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    events, usage, final = transcript(S)
    (d / "stream.jsonl").write_text("".join(json.dumps(e) + "\n" for e, _ in events))
    (d / "stream_ts.txt").write_text("\n".join(f"{ts:.3f}" for _, ts in events))
    ws = S / "agent-workspace"
    for name in ("code", "memory"):
        if (ws / name).is_dir():
            shutil.copytree(ws / name, d / "ws" / name, ignore=shutil.ignore_patterns("__pycache__", "*.npz", "*.npy", "*.png", "*.jpg", "*.mp4"))
    (d / "system_prompt.txt").write_text("\n\n".join(f"===== {n} =====\n{(ws / n).read_text()}" for n in ("AGENTS.md", "TASK.md", "MCP_SESSION.md") if (ws / n).exists()))
    if (ws / "START_PROMPT.md").exists():
        shutil.copy(ws / "START_PROMPT.md", d / "prompt.txt")
    starts = join_videos(explore, d / "rollout.mp4") if explore else []
    with open(d / "steps.jsonl", "w") as f:                         # every exploration episode's motions, video times moved to the joined video
        for i, (e, v) in enumerate(zip(explore, starts), 1):
            p = e["dir"] / "trial" / "steps.jsonl"
            for line in p.read_text().splitlines() if p.exists() else []:
                s = json.loads(line); s["episode"] = i
                for k in ("v0", "v1"):
                    if k in s:
                        s[k] = round(s[k] + v, 3)
                f.write(json.dumps(s) + "\n")
    results = [{"episode": i, "layout": e["reset"].get("dv_layout"), "source": e["reset"].get("source"), "success": bool(e["summary"].get("success")),
                "score": e["result"].get("score"), "reason": e["summary"].get("reason"), "sim_time": e["result"].get("sim_time"),
                "steps": e["summary"].get("step_id"), "wall_s": e["result"].get("wall_s"), "instruction": other.get("instruction")} for i, e in enumerate(explore, 1)]
    ts = [t for _, t in events if t]
    import time
    trial = {**common, "mode": "rax-session", "mode_protocol": "RAX (exploration session)", "backend": "codex",
             "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts[0])) if ts else None, "wall_s": round(ts[-1] - ts[0], 1) if ts else None,
             "agent_given": "RAX's AGENTS.md, skills and task card; robot tools (observe RGB-D from three cameras, step, hold, pixel to position, rotation math); "
                            "no demonstrations, no example code, no scoring rule", "agent_tools": "RAX robot tools (MCP) + sandboxed shell",
             "episodes": len(explore), "episode_seeds": list(range(1, len(explore) + 1)), "episode_results": results, "usage": usage, "final_text": final,
             "returncode": life.get("returncode", life.get("exit_code")), "lifecycle": life.get("state") or life.get("status"),
             "submitted": bool(formal), "success": bool(formal) and all(e["summary"].get("success") for e in formal), "score": None,
             "outcome": (f"submitted a program; it ran on {len(formal)} held-out layouts, {sum(bool(e['summary'].get('success')) for e in formal)} succeeded" if formal else
                         "no program submitted, so nothing ran on the held-out layouts" + ("" if state.get("active") is None and life.get("status") == "exited" else " (session not finished)")),
             "manual_success_episode": (state.get("interactive_success") or {}).get("episode"), "registered_bundles": len(state.get("bundles") or {})}
    (d / "trial.json").write_text(json.dumps(trial, indent=1))
    print(f"session -> {d}: {len(events) // 2} transcript items, {len(explore)} exploration episodes, {len(formal)} held-out episodes")

    # 2. the submitted program on each held-out layout; its frozen source if the session names it, else the workspace's code
    sub = next((v for k, v in state.items() if "submit" in k and isinstance(v, (str, dict))), None)
    sub = sub.get("bundle") if isinstance(sub, dict) else sub
    bundle = S / "bundles" / str(sub) if sub and (S / "bundles" / str(sub)).is_dir() else d / "ws" / "code"
    for e in formal:
        layout = e["reset"].get("dv_layout")
        fd = base / f"{a.tag}_L{int(layout):02d}" / "s1"
        if fd.exists():
            shutil.rmtree(fd)
        shutil.copytree(e["dir"] / "trial", fd)
        r = e["result"]
        ep = {"episode": 1, "success": bool(e["summary"].get("success")), "score": r.get("score"), "reason": r.get("reason") or e["summary"].get("reason"),
              "sim_time": r.get("sim_time"), "steps": r.get("steps"), "commands": r.get("commands"), "wall_s": r.get("wall_s"), "seed": 1, "instruction": other.get("instruction")}
        ft = {**common, "mode": "rax-program", "mode_protocol": "RAX (submitted program)", "backend": "none", "episodes": 1, "episode_seeds": [1], "dv_layout": layout,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(e["reset"].get("started_at_unix_s", 0))), "wall_s": r.get("wall_s"),
              "policy_bundle": str(bundle), "agent_given": "nothing: the submitted program runs alone", "agent_tools": "none",
              "episode_results": [ep], "sim": ep, "usage": {}, "final_text": "", "score": ep["score"], "success": ep["success"],
              "simulator_startup_s": e["reset"].get("reset_seconds")}
        (fd / "trial.json").write_text(json.dumps(ft, indent=1))
        print(f"layout {layout} -> {fd}: {'success' if ep['success'] else 'fail'}")


if __name__ == "__main__":
    main()
