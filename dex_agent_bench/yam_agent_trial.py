"""Zero-shot coding-agent trial on a Robocurve benchmark task (two YAM arms with parallel grippers, Isaac Lab-Arena).

    python -m dex_agent_bench.yam_agent_trial --task-dir <benchmark-tasks>/tasks/<task> --out <dir> --model gpt-6-astra --backend codex
    python -m dex_agent_bench.yam_agent_trial --task-dir ... --out <dir> --demo        # no agent: the task file's scripted demo

One scene, no practice: the agent works in a container with a shell (dex_agent_bench.agent_runtime) and reaches the robot
only through the client, with dex_agent_bench/yam_server.py as the robot server (started with the Isaac environment's Python, which needs a GPU) and
clients/yam/ as the client. The agent is told the task's `instruction` from its task.json and nothing else about the
scene: not the task file's docstring, not task.json's `setup`. The simulated-time limit is the task's own step limit
(task.json `run_limit`, at 20 Hz) unless --sim-time is given. The run folder (
trial.json, result.json, steps.jsonl, stream.jsonl, rollout.mp4), so dex_agent_bench.dashboard shows it.
"""
import argparse, hashlib, json, os, re, secrets, shutil, signal, subprocess, sys, tempfile, threading, time
from pathlib import Path

from dex_agent_bench import agent_prompt as AP, agent_runtime as RT, configs as CF

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "clients" / "yam"
CONTROL_HZ = 20.0


WS_ROOT = Path(os.environ.get("DEXBENCH_YAM_WS_ROOT", "/scratch/tk3817/claude_tmp/yam_ws"))   # live workspaces: a path that does not name the task


def build_client(src, dst, features):
    """The client folder the agent is given: `src` with the blocks of the features that are off cut out. A block is
    the lines from one holding `[name` to one holding `name]` (comment lines in robot.py and README.md); the marker
    lines themselves are always dropped."""
    dst.mkdir(parents=True, exist_ok=True)
    known = ("tactile", "force", "episodes")
    for f in sorted(src.iterdir()):
        if f.is_dir() or f.name.startswith("."):
            continue
        out, skip = [], None
        for line in f.read_text().splitlines(keepends=True):
            t = line.strip()
            opened = next((k for k in known if t in (f"# [{k}", f"<!-- [{k} -->")), None)
            closed = next((k for k in known if t in (f"# {k}]", f"<!-- {k}] -->")), None)
            if opened:
                skip = opened if (opened not in features and skip is None) else skip
            elif closed:
                skip = None if skip == closed else skip
            elif skip is None:
                out.append(line)
        (dst / f.name).write_text("".join(out))
    return dst


def step_limit(task_json):
    """The leading number of task.json's run_limit ("2,400 steps (2 minutes at 20 Hz)", "1,800 controls ...", 800)."""
    m = re.match(r"\s*(\d[\d,]*)", str(task_json.get("run_limit", "")))
    return int(m.group(1).replace(",", "")) if m else None


def stop_server(srv, grace=20):
    try:
        srv.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        srv.kill()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass


def bounded(fn, timeout):
    """fn() in a thread: its result, or None if it has not returned after `timeout` seconds."""
    box = []
    th = threading.Thread(target=lambda: box.append(fn()), daemon=True); th.start(); th.join(timeout)
    return box[0] if box else None


def start_server(out, env, wait_s=None):
    """The server under the Isaac environment (scripts/isaac_env.sh moves HOME so Isaac's caches stay off the quota'd home)."""
    log = open(out / "robot_server.log", "w")
    sh = f"source {ROOT}/scripts/isaac_env.sh && exec python {ROOT}/dex_agent_bench/yam_server.py --port 0"
    p = subprocess.Popen(["bash", "-c", sh], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(out))
    t0 = time.time()
    wait_s = wait_s or float(os.environ.get("DEXBENCH_YAM_START_WAIT", "900"))
    while time.time() - t0 < wait_s:
        txt = (out / "robot_server.log").read_text(errors="replace")
        if "ROBOT ready on 127.0.0.1:" in txt:
            return p, int(txt.split("ROBOT ready on 127.0.0.1:")[1].split()[0]), round(time.time() - t0, 1)
        if p.poll() is not None:
            break
        time.sleep(2)
    p.kill()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass
    raise RuntimeError("robot server failed to start:\n" + (out / "robot_server.log").read_text(errors="replace")[-3000:])


NET_TOOLS = ",WebSearch,WebFetch"
NET_RE = re.compile(r"(\bpip3? (?:install|download)|-m pip install|\bcurl |\bwget |\bgit clone|huggingface|urllib\.request|requests\.(?:get|post)|urlopen)")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def commit_of(folder):
    """The git commit a folder is at, "+" added if tracked files in it differ; None outside git."""
    git = lambda *a: subprocess.run(["git", "-C", str(folder), *a], capture_output=True, text=True, timeout=60)
    try:
        r = git("rev-parse", "--short=12", "HEAD")
        return r.stdout.strip() + ("+" if git("diff", "--quiet", "HEAD", "--", ".").returncode else "") if r.returncode == 0 else None
    except Exception:
        return None


def agent_cli(backend):
    """"Codex 0.180.0": the agent program and its version, part of what a result is compared under."""
    exe = [str(RT.CODEX_BIN_DIR / "codex"), "--version"] if backend == "codex" else [str(RT.CLAUDE_BIN), "--version"]
    try:
        v = re.search(r"\d+\.\d+\.\d+", subprocess.run(exe, capture_output=True, text=True, timeout=60).stdout)
    except Exception:
        v = None
    return ("Codex" if backend == "codex" else "Claude Code") + (" " + v.group(0) if v else "")


def network_use(stream):
    """What the session did on the internet, for checking the prompt's rule afterwards: install and download commands, web searches, pages opened."""
    use = {"commands": [], "web": []}
    if not Path(stream).exists():
        return use
    for line in open(stream, errors="replace"):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        it = e.get("item") if isinstance(e.get("item"), dict) else {}
        if e.get("type") == "item.completed" and it.get("type") == "command_execution":
            use["commands"] += [l.strip()[:300] for l in re.split(r"\n|;|&&", it.get("command") or "") if NET_RE.search(l)]
        elif e.get("type") == "item.completed" and "web" in str(it.get("type") or "") + str(it.get("tool") or ""):
            act = it.get("action") or {}
            use["web"].append({"action": act.get("type"), "query": (it.get("query") or "")[:300], "url": act.get("url"),
                               "domains": sorted({r.get("domain") for r in it.get("results") or [] if isinstance(r, dict) and r.get("domain")})})
        msg = e.get("message") if isinstance(e.get("message"), dict) else {}
        for c in (msg.get("content") if isinstance(msg.get("content"), list) else []):
            if isinstance(c, dict) and c.get("type") == "tool_use":
                inp = c.get("input") or {}
                if c.get("name") in ("WebSearch", "WebFetch"):
                    use["web"].append(json.dumps(inp)[:400])
                use["commands"] += [l.strip()[:300] for l in re.split(r"\n|;|&&", str(inp.get("command") or "")) if NET_RE.search(l)]
    return use


SEED_NOTE = """

## Code you start with

The folder `human_video_skills/` in your workspace holds Python code for controlling the hands, with a README. Another
coding-agent session wrote it beforehand from videos of people doing similar manipulation with their own hands (the
hand poses were reconstructed from the videos and mapped to this robot hand's joints). That session had no robot and no
simulator: none of the code has ever been run on this robot, and it was not written for this exact task or scene.
Whether and how you use it is up to you.
"""


def run(task_dir, out, seed=1, model="gpt-6-astra", backend="codex", sim_time=None, timeout=1200, effort="medium", max_turns=600, task_file="task.py",
        wrap=False, depth=True, jitter=0.0, demo=False, stub=False, hand=None, tactile=None, episodes=1, internet=True):
    """`hand="sharpa"`: each arm carries a Sharpa Wave hand instead of its gripper (dex_agent_bench/yam_sharpa.py); `demo` then
    runs the server's self-test, since the task files' scripted demos are written for the gripper. `tactile="obs"`
    (hands only): the fingertips report their contact force; `"force"`: also `set_fingertip_force`; `demo` is then the
    server's force test."""
    if tactile and not hand:
        raise ValueError("tactile needs --hand")
    task_dir, out = Path(task_dir).resolve(), Path(out).resolve()
    tj = json.loads((task_dir / "task.json").read_text())
    instruction, name = tj["instruction"], "rc-" + task_dir.name
    steps = step_limit(tj)
    if not sim_time and not steps:
        raise ValueError(f"{task_dir.name}: no step count in task.json run_limit ({tj.get('run_limit')!r}); pass --sim-time")
    sim_time = float(sim_time) if sim_time else steps / CONTROL_HZ
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    WS_ROOT.mkdir(parents=True, exist_ok=True)
    ws = Path(tempfile.mkdtemp(prefix="ws_", dir=WS_ROOT)); home = ws / "home"     # moved to <out>/ws when the session is over
    (home / ".claude").mkdir(parents=True); (home / ".codex").mkdir(parents=True); (ws / "client").mkdir()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))    # so the cleanup below also runs when the job is cancelled
    token, key = secrets.token_hex(16), secrets.token_hex(16)
    env = {**os.environ, "DEXBENCH_TRIAL_DIR": str(out), "DEXBENCH_SEED": str(seed), "DEXBENCH_INSTRUCTION": instruction, "DEXBENCH_EPISODE_SIM_TIME": str(sim_time),
           "DEXBENCH_AGENT_TOKEN": token, "DEXBENCH_RUNNER_KEY": key, "DEXBENCH_YAM_DEPTH": "1" if depth else "0", "DEXBENCH_YAM_TASK": str(task_dir / task_file)}
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "MUJOCO_GL", "__EGL_VENDOR_LIBRARY_FILENAMES"):
        env.pop(k, None)                                   # the server runs in the Isaac environment, not this one
    if wrap:                                               # tasks whose library assets moved (wrap_task.py)
        env.update({"RC_ORIG_TASK": str(task_dir / task_file), "RC_FIX_DIR": str(task_dir.parent / "bench-vise"), "DEXBENCH_YAM_TASK": str(ROOT / "dex_agent_bench" / "wrap_task.py")})
    if jitter is not None:
        env["DEXBENCH_YAM_JITTER"] = str(jitter)
    if demo:
        env["DEXBENCH_YAM_ALLOW_DEMO"] = "1"
    if stub:
        env["DEXBENCH_YAM_STUB"] = "1"
    client_dir = CLIENT_DIR
    if hand:
        env["DEXBENCH_YAM_HAND"] = hand
        env.setdefault("DEXBENCH_YAM_SHARPA_DIR", str(ROOT / "data" / "yam_sharpa"))
        feats = {"obs": ("tactile",), "force": ("tactile", "force")}.get(tactile, ()) + (("episodes",) if episodes > 1 else ())
        client_dir = build_client(ROOT / "clients" / f"yam_{hand}", Path(tempfile.mkdtemp(prefix="cl_", dir=WS_ROOT)), feats)
        if tactile:
            env["DEXBENCH_YAM_TACTILE"] = tactile
    robot = (AP.YAM_SHARPA_FORCE if tactile == "force" else AP.YAM_SHARPA_TOUCH if tactile else AP.YAM_SHARPA) if hand else AP.YAM
    assert episodes == 1 or hand, "several episodes per session: only with --hand (the gripper client's README does not describe them)"
    env["DEXBENCH_YAM_EPISODES"] = str(episodes)
    sys_prompt = AP.zero_shot_prompt(instruction, sim_time, timeout, episodes=episodes, robot=robot, same_scene=True, internet=internet and not demo)
    seed_dir = None if demo else os.environ.get("DEXBENCH_YAM_SEED_DIR")     # code put into the workspace before the session (the human-video condition)
    if seed_dir:
        shutil.copytree(seed_dir, ws / "human_video_skills", ignore=shutil.ignore_patterns("__pycache__", "home", "*.jsonl"))
        sys_prompt += SEED_NOTE
    (out / "system_prompt.txt").write_text(sys_prompt); (out / "prompt.txt").write_text(AP.KICKOFF)
    given = {"instruction": "task.json `instruction` only", "images": "640x360 RGB, three cameras", "depth": bool(depth), "camera_calibration": True,
             "contacts": {"obs": "fingertip contact force, 5 per hand", "force": "fingertip contact force, 5 per hand; fingertip force control"}.get(tactile, "none"), "end_effector": f"{hand} hand, 22 joints per arm" if hand else "parallel gripper", "object_jitter_m": jitter if jitter is not None else "adapter default (0.03, seeded)"}   # the benchmark's own runs use 0
    served = RT.local_endpoint(model) if model in RT.SERVED_MODELS and not demo else None
    if model in RT.SERVED_MODELS and not demo and not (served and RT.endpoint_info(served)):
        raise RuntimeError(f"no server is answering for {model}")
    net_tools = "" if not internet else ",WebFetch" if served else NET_TOOLS       # WebSearch only exists on Anthropic's servers
    config = {"protocol_version": 2, "mode_protocol": "zero-shot", "mode": "coding-agent", "simulator": "Isaac Lab-Arena (yam_arena)", "task": name,
              "benchmark_task": task_dir.name, "embodiment": f"yam+{hand}" if hand else "yam+gripper", "tactile": tactile, "task_file": task_file, "task_title": tj.get("title"), "instruction": instruction, "seed": seed, "side": "bimanual",
              "model": ("force test" if tactile else "self-test" if hand else "scripted demo") if demo else model, "effort": effort, "backend": "none" if demo else ("codex" if backend == "codex" else "claude-code"),
              "episodes": episodes, "episode_seeds": [seed] * episodes, "sim_time_per_episode": sim_time, "step_limit": steps, "session_wall_s": timeout, "max_turns": max_turns,
              "agent_given": given, "agent_tools": "codex shell" if backend == "codex" else RT.CLAUDE_TOOLS + net_tools, "prior": False,
              "internet": bool(internet) and not demo,
              "commits": {"harness": commit_of(ROOT / "dex_agent_bench"), "task": commit_of(task_dir), "yam_arena": commit_of(ROOT / "third_party" / "yam-isaac-lab-arena")},
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if demo and os.environ.get("DEXBENCH_YAM_POLICY"):
        config.update({"mode": "code-policy", "mode_protocol": "pixel-code-policy", "model": os.environ.get("DEXBENCH_YAM_POLICY_LABEL", "pixel code policy"),
                       "policy_bundle": os.environ["DEXBENCH_YAM_POLICY"], "policy_source": json.loads(os.environ.get("DEXBENCH_YAM_POLICY_SOURCE") or "{}"),
                       "agent_given": {**given, "instruction": "none", "images": "320x180 RGB, the views the policy declares", "depth": False, "camera_calibration": False, "contacts": "none"}})
    elif demo and os.environ.get("DEXBENCH_YAM_REPLAY"):
        config.update({"mode": "demo-replay", "model": "human teleop demo (replayed)"})
    if seed_dir:
        config.update({"seeded_with": os.environ.get("DEXBENCH_YAM_SEED_LABEL", "code in human_video_skills/"), "seed_dir": seed_dir})
    for k in ("DEXBENCH_DV_LAYOUT",):
        if os.environ.get(k) is not None:
            config["dv_layout"] = int(os.environ[k])
    (out / "config.json").write_text(json.dumps(config, indent=1))
    srv, port, startup_s = start_server(out, env)
    config["simulator_startup_s"] = startup_s
    rc, t0, calls, texts, usage, result = None, time.time(), [], [], {}, None
    cred_src = cred_dst = None
    try:
        shutil.copy(out / "server_obs_0000.png", out / "obs_0000.png"); shutil.copy(out / "server_obs_0000.txt", out / "obs_0000.txt")
        if demo:
            if os.environ.get("DEXBENCH_YAM_POLICY"):         # no agent: run a written Pixel Code Policy (yam_server.policy)
                r = RT.server_call(port, token, {"op": "policy", "key": key, "bundle": os.environ["DEXBENCH_YAM_POLICY"], "config": os.environ["DEXBENCH_YAM_POLICY_CONFIG"],
                                                 "runtime": os.environ["DEXBENCH_YAM_POLICY_RUNTIME"]}, timeout=1800)
            elif os.environ.get("DEXBENCH_YAM_REPLAY"):       # no agent: replay another run's logged commands (yam_server.replay)
                r = RT.server_call(port, token, {"op": "replay", "key": key, "path": os.environ["DEXBENCH_YAM_REPLAY"], "diag": os.environ.get("DEXBENCH_YAM_REPLAY_DIAG")}, timeout=1800)
            else:
                r = RT.server_call(port, token, {"op": "forcetest" if tactile else "selftest" if hand else "demo", "key": key}, timeout=1800)
            if "error" in r:
                config["demo_error"] = r["error"]; print("demo:", r["error"], file=sys.stderr)
        else:
            binds = ["--bind", f"{RT.DEPS_DIR}:/workspace/client/_deps:ro"] if RT.DEPS_DIR.is_dir() else []
            extra = {}
            if internet:                                    # pip needs room: the container's /tmp is a 64 MB tmpfs
                (home / "tmp").mkdir(parents=True, exist_ok=True)
                extra.update({"TMPDIR": "/workspace/home/tmp", "PIP_CACHE_DIR": "/workspace/home/.cache/pip", "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
            if backend == "codex":
                (ws / "AGENTS.md").write_text(sys_prompt)
                cred_src, cred_dst = Path.home() / ".codex" / "auth.json", home / ".codex" / "auth.json"
                binds += ["--bind", f"{RT.CODEX_BIN_DIR}:/opt/codex/bin:ro"]
                extra.update({"PATH": "/opt/codex/bin:/usr/local/bin:/usr/bin:/bin", "CODEX_HOME": "/workspace/home/.codex"})
                argv = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox",
                        "-C", "/workspace", "-m", model, "-c", 'web_search="live"' if internet else 'web_search="disabled"', "-c", f'model_reasoning_effort="{effort}"',
                        *sum((["--disable", f] for f in RT.CODEX_DISABLED_FEATURES), []), "-o", "/workspace/home/last_message.txt", sys_prompt + "\n\n" + AP.KICKOFF]
            else:
                cred_src, cred_dst = Path.home() / ".claude" / ".credentials.json", home / ".claude" / ".credentials.json"
                if RT.CLAUDE_TOKEN_FILE.exists() or served:
                    cred_src = cred_dst = None
                (home / ".claude.json").write_text(json.dumps({"hasCompletedOnboarding": True, "numStartups": 1, "autoUpdates": False, "theme": "dark"}))
                binds += ["--bind", f"{RT.CLAUDE_BIN}:/usr/local/bin/claude:ro"]
                extra.update({"PATH": "/usr/local/bin:/usr/bin:/bin", "CLAUDE_CONFIG_DIR": "/workspace/home/.claude", "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1"})
                argv = ["claude", "-p", AP.KICKOFF, "--output-format", "stream-json", "--verbose", "--model", model, "--effort", effort,
                        "--system-prompt", sys_prompt, "--tools", RT.CLAUDE_TOOLS + net_tools, "--dangerously-skip-permissions", "--max-turns", str(max_turns),
                        "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config"]
            cmd = RT.container_cmd(ws, client_dir, home, "__PORT__", "__TOKEN__", binds, extra, argv)
            cmd.insert(cmd.index("exec") + 1, "--pid")          # own process list: the server's environment is not readable from inside
            (out / "agent_cmd.json").write_text(json.dumps(cmd, indent=1))
            if cred_src:
                shutil.copy(cred_src, cred_dst)
            rc = RT.run_agent([c.replace("__PORT__", str(port)).replace("__TOKEN__", token) for c in cmd], out, timeout)
        def finalize():
            try:
                return RT.server_call(port, token, {"op": "finalize", "key": key}, timeout=150)
            except Exception as e:
                return {"error": str(e)}
        r = bounded(finalize, 200)
        if not r or "error" in r:
            print("finalize failed:", r, file=sys.stderr)
    finally:
        try:
            if cred_dst is not None:
                RT.remove_credentials(home, cred_src, cred_dst)
        finally:
            stop_server(srv)                                    # the simulator is gone before this function returns
            try:
                if hand:                                        # what the agent was given, for the record
                    shutil.move(str(client_dir), str(out / "client_given"))
                shutil.move(str(ws), str(out / "ws"))
            except Exception as e:
                print("workspace not moved:", e, file=sys.stderr)
    ws = out / "ws"; home = ws / "home"
    wall = round(time.time() - t0, 1)
    installed = sorted({p.name[:-len(".dist-info")].replace("-", " ", 1) for p in home.glob(".local/lib/python*/site-packages/*.dist-info")})
    for junk in (".local", ".cache", "tmp"):                # what pip put there is named in trial.json, not kept
        shutil.rmtree(home / junk, ignore_errors=True)
    if not demo:
        events = RT.parse_stream(out / "stream.jsonl")
        calls, texts, usage, _, result = (RT.summarize_codex_events if backend == "codex" else RT.summarize_events)(events)
        if backend == "codex" and (home / "last_message.txt").exists():
            texts.append((home / "last_message.txt").read_text())
    log = [json.loads(l) for l in open(out / "steps.jsonl")] if (out / "steps.jsonl").exists() else []
    kinds = ["episode_end" if "episode_end" in s else "note" if "cmd" not in s else "command" for s in log]
    sim = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
    info = json.loads((out / "server_info.json").read_text()) if (out / "server_info.json").exists() else {}
    mount = (info.get("wrist_camera_mount") or {}).get("pos_in_wrist_frame")
    cfg, variant = CF.match(config, "palm" in (info.get("wrist_cameras") or "") and bool(mount) and mount[2] < 0)
    config.update({"config": cfg, "config_variant": variant, "agent_cli": agent_cli(backend) if not demo else None,
                   "prompt_sha": sha(sys_prompt.replace(instruction, "<instruction>")), "readme_sha": sha((out / "client_given" / "README.md").read_text() if (out / "client_given" / "README.md").exists() else "")})
    if served:
        config["served_model"] = {k: served[k] for k in ("model", "weights", "job")}
        # the model died under the session: no score, so the run is repeated; an episode the agent or the scorer had ended stands
        if (not sim or sim.get("reason") == "session_ended") and (RT.local_endpoint(model) != served or not RT.endpoint_info(served)):
            config["invalid"] = "the model server was gone when the session ended"; sim = None
            if (out / "result.json").exists():
                (out / "result.json").rename(out / "result_invalid.json")
    summary = {**config, "packages_installed": installed, "network_use": network_use(out / "stream.jsonl"), "returncode": rc, "wall_s": wall, "n_tool_calls": len(calls), "agent_tool_calls": [c["name"] for c in calls],
               "robot_commands": {k: kinds.count(k) for k in set(kinds)}, "usage": usage, "claude_result": result, "final_text": texts[-1][:2000] if texts else "",
               "episode_results": [json.loads(f.read_text()) for f in sorted(out.glob("result_e*.json"))], "sim": sim,
               "episode_wall_s": (sim or {}).get("episode_wall_s", []), "episode_sim_time": (sim or {}).get("episode_sim_time", []),
               "score": (sim or {}).get("score"), "success": bool(sim and sim.get("success"))}
    (out / "trial.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True, help="a task folder of third_party/benchmark-tasks/tasks or tasks_dexverse (holds task.json and the task file)")
    ap.add_argument("--task-file", default="task.py"); ap.add_argument("--wrap", action="store_true", help="load through robocurve jobs/wrap_task.py")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="gpt-6-astra"); ap.add_argument("--backend", default="codex", choices=["claude", "codex"]); ap.add_argument("--effort", default=None, help="default: medium, or the level set for a served model")
    ap.add_argument("--sim-time", type=float, default=None, help="simulated seconds; default: the task's step limit at 20 Hz")
    ap.add_argument("--timeout", type=int, default=1200, help="wall-clock seconds for the agent session"); ap.add_argument("--max-turns", type=int, default=600)
    ap.add_argument("--no-depth", action="store_true"); ap.add_argument("--jitter", type=float, default=0.0, help="object position jitter in metres (default 0, as the benchmark's own runs)")
    ap.add_argument("--demo", action="store_true", help="no agent: play the task file's scripted demo through the server")
    ap.add_argument("--stub", action="store_true", help="no simulator (kinematics only): for testing the plumbing without a GPU")
    ap.add_argument("--hand", default=None, choices=["sharpa"], help="each arm carries this hand instead of its gripper; --demo then runs the server's self-test")
    ap.add_argument("--tactile", default=None, choices=["obs", "force"], help="hands only: fingertip contact forces in the observation (obs), and fingertip force control too (force); --demo then runs the server's force test")
    ap.add_argument("--no-internet", action="store_true", help="web search off, no room for pip installs, no internet sentence in the prompt")
    ap.add_argument("--episodes", type=int, default=1, help="episodes in one agent session, each from the same starting scene (hands only)")
    a = ap.parse_args()
    s = run(a.task_dir, a.out, a.seed, a.model, a.backend, a.sim_time, a.timeout, a.effort or RT.SERVED_MODELS.get(a.model, "medium"), a.max_turns, a.task_file, a.wrap, not a.no_depth, a.jitter, a.demo, a.stub, a.hand, a.tactile, a.episodes, not a.no_internet)
    print(json.dumps({k: s.get(k) for k in ("task", "model", "seed", "success", "score", "wall_s", "simulator_startup_s", "episode_sim_time", "episode_wall_s",
                                             "robot_commands", "n_tool_calls", "returncode")}, indent=1))
