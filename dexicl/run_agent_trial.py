"""Coding-agent trial (protocol 2): an agent with a shell works a robot task through code and commands of its own.

    DEXICL_TASK=pick python -m dexicl.run_agent_trial --out <dir> --seed 1 --side right --model claude-opus-5-5

--mode zero-shot (default): one scene (layout seed --seed), no practice and no reset. The agent runs inside an Apptainer
    container, reaches the robot only through clients/mujoco/ (a socket to dexicl.robot_server on this node), writes and
    runs whatever it likes and iterates until it calls done or give_up or the episode's simulated time is used up. The
    result is whether the task's scorer counts the scene as a success at that moment. --episodes N > 1 puts N scenes in
    one session (later ones are then no longer zero-shot).
--mode policy (optional, never run with a model so far): a practice phase with free resets and scoring feedback, after
    which the agent's /workspace/policy.py is run without it on --eval-seeds (logs in <out>/eval).
The prompts are in dexicl.agent_prompt; docs/AGENT.md describes the protocol and what each switch changes.
Needs: the python311.sif image, clients/mujoco/_deps (numpy, pillow for the container's python), the claude or codex binary.
"""
import argparse, json, os, secrets, shutil, subprocess, sys, time
from multiprocessing.connection import Client
from pathlib import Path

from dexicl import actions as A, agent_prompt as AP, task_spec
from dexicl.tasks import TASK
from dexicl.run_trial import summarize_events, parse_stream, scene_version

PROTOCOL_VERSION = 2
ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "clients" / "mujoco"
EXPERIENCE_DIR = ROOT / "clients" / "mujoco_experience"
SIF = Path(os.environ.get("DEXICL_SIF", "/scratch/tk3817/sim/containers/python311.sif"))
PY = Path(os.environ.get("DEXICL_PY", "/scratch/tk3817/vitra/.pixi/envs/sim/bin/python"))
CLAUDE_BIN = Path(os.environ.get("DEXICL_CLAUDE_BIN", Path.home() / ".local/bin/claude")).resolve()
CODEX_BIN_DIR = Path(os.environ.get("DEXICL_CODEX_BIN_DIR", "/scratch/tk3817/sim/rax/tools/codex-0.180.0/bin"))   # static musl `codex` + helpers
CODEX_DISABLED_FEATURES = ("browser_use", "browser_use_external", "computer_use", "image_generation", "multi_agent", "plugins", "apps",
                           "skill_search", "in_app_local_automation")   # the agent gets the shell and the workspace only
CLAUDE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"                          # no web tools, no subagents (the Codex run has them off too)
APPTAINER = shutil.which("apptainer") or shutil.which("apptainer", path="/share/apps/apptainer/bin:/usr/bin:/usr/local/bin") or "/share/apps/apptainer/bin/apptainer"
SERVER_SWITCHES = {"DEXICL_FEEDBACK": "full", "DEXICL_AGENT_IMG": "448", "DEXICL_AGENT_DEPTH": "1", "DEXICL_AGENT_CAMERA_INFO": "1",
                   "DEXICL_AGENT_CONTACTS": "named"}                     # what the agent is given; recorded in config.json
CREDENTIALS = (".claude/.credentials.json", ".codex/auth.json")
CLAUDE_TOKEN_FILE = Path.home() / ".claude" / "bench_token"                # long-lived token; when present no login file is copied into the run
CLAUDE_TOKEN_MAP = Path(__file__).resolve().parents[1] / "runs" / "claude_token_by_model.json"             # optional {model: file name in ~/.claude}: another account for that model

SERVE_DIR = Path(__file__).resolve().parents[1] / "runs" / "serve"         # address files written by scripts/serving/serve_model.sbatch
SERVED_MODELS = {"qwen4-35b-a3b": "high"}                                 # models that never use a Claude login: their effort level (Qwen4 has no medium)


def claude_token_file(cmd):
    try:
        return Path.home() / ".claude" / json.loads(CLAUDE_TOKEN_MAP.read_text())[cmd[cmd.index("--model") + 1]]
    except (OSError, KeyError, ValueError, IndexError):
        return CLAUDE_TOKEN_FILE


def local_endpoint(model):
    """{base_url, key, model, weights, job} of a model we serve ourselves (scripts/serving/serve_model.sbatch), or None."""
    f = SERVE_DIR / f"{model}.json"
    return json.loads(f.read_text()) if f.exists() else None


def endpoint_info(ep):
    """The served model's entry of /v1/models, or None when the server does not answer."""
    import urllib.request
    try:
        req = urllib.request.Request(ep["base_url"] + "/v1/models", headers={"Authorization": "Bearer " + ep["key"]})
        return json.load(urllib.request.urlopen(req, timeout=20))["data"][0]
    except Exception:
        return None


def claude_env(cmd):
    """Login of a Claude Code session: our own server's address and key for a served model, else the account's token."""
    model = cmd[cmd.index("--model") + 1] if "--model" in cmd else ""
    if model in SERVED_MODELS:
        ep = local_endpoint(model); info = endpoint_info(ep) if ep else None
        if not info:
            raise RuntimeError(f"no server is answering for {model}")
        env = {"ANTHROPIC_BASE_URL": ep["base_url"], "ANTHROPIC_AUTH_TOKEN": ep["key"], "CLAUDE_CODE_SUBAGENT_MODEL": model,
               "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(info["max_model_len"]), "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
               "CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY": "1"}         # results come back in call order: the model's prompt format has no call ids
        env.update({f"ANTHROPIC_DEFAULT_{k}_MODEL": model for k in ("HAIKU", "SONNET", "OPUS", "FABLE")})
    elif CLAUDE_TOKEN_FILE.exists():
        env = {"CLAUDE_CODE_OAUTH_TOKEN": claude_token_file(cmd).read_text().strip()}
    else:
        env = {}
    return {"APPTAINERENV_" + k: v for k, v in env.items()}


def summarize_codex_events(events):
    """`codex exec --json` JSONL -> the same (calls, texts, usage, rate, result) shape as summarize_events."""
    calls, texts = [], []
    usage = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0}
    result, errors = None, []
    for e in events:
        t = e.get("type")
        if t == "item.completed":
            it = e.get("item") or {}
            k = it.get("type")
            if k == "command_execution":
                calls.append({"name": "command", "input": {"command": it.get("command"), "exit_code": it.get("exit_code"), "status": it.get("status")}})
            elif k in ("file_change", "mcp_tool_call", "web_search", "todo_list"):
                calls.append({"name": k, "input": {kk: vv for kk, vv in it.items() if kk not in ("id", "type")}})
            elif k == "agent_message" and (it.get("text") or "").strip():
                texts.append(it["text"])
        elif t == "turn.completed":
            u = e.get("usage") or {}
            usage["input_tokens"] += u.get("input_tokens", 0); usage["cache_read_input_tokens"] += u.get("cached_input_tokens", 0)
            usage["cache_creation_input_tokens"] += u.get("cache_write_input_tokens", 0); usage["output_tokens"] += u.get("output_tokens", 0)
            usage["reasoning_output_tokens"] += u.get("reasoning_output_tokens", 0)
            result = {"subtype": "turn.completed", "is_error": False}
        elif t in ("error", "turn.failed"):
            errors.append(e); result = {"subtype": t, "is_error": True, "message": str(e.get("message") or e.get("error") or e)[:500]}
    if result is not None and errors:
        result["errors"] = [str(x)[:300] for x in errors[:5]]
    return calls, texts, usage, None, result


def start_robot_server(out, env):
    log = open(out / "robot_server.log", "w")
    p = subprocess.Popen([str(PY), "-m", "dexicl.robot_server", "--port", "0"], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
    t0 = time.time()
    while time.time() - t0 < 300:
        txt = (out / "robot_server.log").read_text()
        if "ROBOT ready on 127.0.0.1:" in txt:
            return p, int(txt.split("ROBOT ready on 127.0.0.1:")[1].split()[0])
        if p.poll() is not None:
            break
        time.sleep(1)
    p.kill(); raise RuntimeError("robot server failed to start:\n" + (out / "robot_server.log").read_text()[-2000:])


ROBOT_MODEL = {"sharpa_wave_urdf": Path(os.environ.get("SHARPA_URDF_ROOT", "/scratch/tk3817/sim/sharpa-urdf-usd-xml/wave_01")),
               "franka_panda_mjcf": ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda"}


def server_call(port, token, req, timeout=30):
    """One request to a robot server from the harness."""
    c = Client(("127.0.0.1", port), authkey=token.encode())
    try:
        c.send(req)
        return c.recv() if c.poll(timeout) else {"error": "no answer"}
    finally:
        c.close()


AFTER_END_S = 300      # an agent still running this long after its episode was scored is stopped


def run_agent(cmd, out, timeout):
    """Run the agent with its event stream in stream.jsonl and the arrival time of every line (epoch seconds) in
    stream_ts.txt, so the dashboard can tell which robot motions happened during which of the agent's commands."""
    import threading
    with open(out / "stderr.txt", "w") as ferr:
        env = HOST_ENV()
        if "claude" in cmd:                                          # through the environment, never the command line
            env.update(claude_env(cmd))
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=ferr, env=env)

        def pump():
            with open(out / "stream.jsonl", "wb") as fout, open(out / "stream_ts.txt", "w") as fts:
                for line in p.stdout:
                    fout.write(line); fout.flush(); fts.write(f"{time.time():.2f}\n"); fts.flush()
        th = threading.Thread(target=pump, daemon=True); th.start()
        try:
            t0, ended = time.time(), None
            while True:
                try:
                    rc = p.wait(timeout=5); break
                except subprocess.TimeoutExpired:
                    now = time.time()
                    ended = ended or (now if (Path(out) / "result.json").exists() else None)
                    if now - t0 > timeout or (ended and now - ended > AFTER_END_S):
                        raise
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(); rc = -9
        th.join(timeout=30)
    return rc


def remove_credentials(home, src=None, dst=None):
    """Delete the login files from the run folder. If the agent's CLI refreshed its login during the session (a rotated
    refresh token would leave the user's own file stale), the refreshed file is first put back where it came from."""
    try:
        if src and dst and Path(dst).exists() and Path(src).exists() and Path(dst).read_bytes() != Path(src).read_bytes():
            json.loads(Path(dst).read_text())                      # only a complete file
            tmp = Path(str(src) + ".tmp"); shutil.copy(dst, tmp); os.chmod(tmp, 0o600); os.replace(tmp, src)
    except Exception as e:
        print("login file not copied back:", e, file=sys.stderr)
    for rel in CREDENTIALS:
        try:
            (Path(home) / rel).unlink()
        except FileNotFoundError:
            pass


def seed_workspace(ws, workspace_from, out):
    """A new workspace: the previous trial's files if --workspace-from, else the policy and notes skeletons."""
    if workspace_from:
        src = Path(workspace_from).resolve()
        src = src / "ws" if (src / "ws").is_dir() else src
        assert src.is_dir(), f"--workspace-from: no workspace at {src}"
        assert out != src and out not in src.parents, "--workspace-from points inside --out, which is cleared first"
        skip = {"home", "client", "client_experience", "robot_model", "__pycache__", "policy_runs"}
        tmp = out.parent / (out.name + ".ws_from")
        if tmp.exists(): shutil.rmtree(tmp)
        shutil.copytree(src, tmp, ignore=lambda d, names: [n for n in names if Path(d) == src and n in skip], symlinks=False)
        return tmp
    return None


def container_cmd(ws, home, port, token, binds, extra_env, argv):
    env = f"SIM_PORT={port},SIM_TOKEN={token},PYTHONPATH=/workspace/client/_deps:/workspace/client{extra_env.pop('_PYTHONPATH', '')},TERM=dumb"
    env += "".join(f",{k}={v}" for k, v in extra_env.items())
    return [APPTAINER, "exec", "--contain", "--cleanenv", "--pwd", "/workspace", "--home", f"{home}:/workspace/home", "--env", env,
            "--bind", f"{ws}:/workspace", "--bind", f"{CLIENT_DIR}:/workspace/client:ro", *binds, str(SIF), *argv]


HOST_ENV = lambda: {"PATH": os.environ["PATH"] + ":/share/apps/apptainer/bin", "HOME": os.environ["HOME"],
                    "APPTAINER_CACHEDIR": os.environ.get("APPTAINER_CACHEDIR", "/scratch/tk3817/.apptainer")}


def evaluate_policy(out, ws, side, eval_seeds, sim_time, wall_s, base_env, model_binds, config):
    """Run <ws>/policy.py on held-out layouts with no agent: returns the per-seed results (a missing policy fails them all)."""
    ev = out / "eval"; ev.mkdir()
    res = {"seeds": eval_seeds, "success": [False] * len(eval_seeds), "success_rate": 0.0, "episodes": [], "error": None}
    if not (ws / "policy.py").exists():
        res["error"] = "no /workspace/policy.py"; return res
    ews = ev / "ws"
    shutil.copytree(ws, ews, ignore=lambda d, names: [n for n in names if Path(d) == ws and n in ("home", "client", "client_experience", "robot_model")])
    (ev / "home").mkdir(); (ews / "home").mkdir(exist_ok=True)
    for name in ROBOT_MODEL:
        (ews / "robot_model" / name).mkdir(parents=True, exist_ok=True)
    (ews / "client").mkdir(exist_ok=True)
    token, key = secrets.token_hex(16), secrets.token_hex(16)
    env = {**base_env, "DEXICL_TRIAL_DIR": str(ev), "DEXICL_SIDE": side, "DEXICL_INSTRUCTION": task_spec.instruction(TASK, side), "DEXICL_SEED": str(eval_seeds[0]), "DEXICL_EPISODE_SEEDS": ",".join(map(str, eval_seeds)),
           "DEXICL_PRACTICE_SIM_TIME": "0", "DEXICL_EPISODE_SIM_TIME": str(sim_time), "DEXICL_FEEDBACK": "none", "DEXICL_GATED": "1",
           "DEXICL_RUNNER_KEY": key, "DEXICL_AGENT_TOKEN": token}
    env.pop("DEXICL_PRIOR_PORT", None)                      # a policy has no experience database
    srv, port = start_robot_server(ev, env)
    t0 = time.time()
    try:
        cmd = container_cmd(ews, ev / "home", port, token, model_binds, {"PATH": "/usr/local/bin:/usr/bin:/bin", "DEXICL_RUNNER_KEY": key},
                            ["python3", "/workspace/client/run_policy.py", "--eval", "--policy", "/workspace/policy.py", "--timeout", str(wall_s),
                             "--log-dir", "/workspace/policy_runs"])
        with open(ev / "runner.jsonl", "w") as fout, open(ev / "runner_stderr.txt", "w") as ferr:
            try:
                subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr, env=HOST_ENV(), timeout=len(eval_seeds) * (wall_s + 120) + 300)
            except subprocess.TimeoutExpired:
                res["error"] = "the evaluation runner timed out"
        try:
            server_call(port, token, {"op": "finalize", "key": key})   # scores an episode the runner left open
        except Exception as e:
            res["error"] = res["error"] or f"finalize failed: {e}"
    finally:
        srv.terminate()
    rows = []
    for line in open(ev / "runner.jsonl"):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    done = sorted(ev.glob("result_e*.json"))
    per = [json.loads(f.read_text()) for f in done]
    ok = [bool(r.get("success")) for r in per] + [False] * (len(eval_seeds) - len(per))
    res.update({"success": ok[:len(eval_seeds)], "success_rate": round(sum(ok[:len(eval_seeds)]) / len(eval_seeds), 3), "wall_s": round(time.time() - t0, 1),
                "episodes": [{**{k: v for k, v in r.items() if k in ("seed", "reason", "sim_time", "commands", "success", "clearance", "held")},
                              **({k: v for k, v in rows[i].items() if k in ("returncode", "timed_out", "wall_s")} if i < len(rows) else {})}
                             for i, r in enumerate(per)]})
    # a trial.json so that dexicl.trial_viewer can replay the evaluation
    (ev / "trial.json").write_text(json.dumps({**config, "mode": "policy-eval", "seed": eval_seeds[0], "episode_seeds": eval_seeds, "policy_eval": res,
                                               "success": all(res["success"])}, indent=1))
    return res


def run(out, seed, side, model, practice_time=0.0, episodes=1, sim_time=180.0, eval_seeds=(101, 103, 105, 107, 109), eval_wall_s=600.0,
        queries=40, prior_port=None, prior_authkey="vitra-prior", timeout=7200, effort="medium", max_turns=600, dry_run=False, backend="claude",
        workspace_from=None, skip_eval=False, mode="zero-shot"):
    assert mode in ("zero-shot", "policy"), mode
    if mode == "zero-shot":                       # one scene, no practice, nothing evaluated afterwards
        practice_time, skip_eval, episodes = 0.0, True, max(1, episodes)
    else:
        practice_time = practice_time or 1200.0
    out = Path(out).resolve()
    eval_seeds = list(eval_seeds)
    practice_seeds = [201 + 2 * i for i in range(24)]
    episode_seeds = [seed + 2 * i for i in range(episodes)]
    assert mode != "policy" or (not (set(eval_seeds) & set(practice_seeds)) and not (set(eval_seeds) & set(episode_seeds))), "evaluation seeds must be held out"
    assert practice_time > 0 or episodes > 0, "nothing for the agent to do: --practice-time 0 and --episodes 0"
    carried = seed_workspace(out / "ws", workspace_from, out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ws = out / "ws"
    if carried:
        carried.rename(ws)
    home = ws / "home"
    (home / ".claude").mkdir(parents=True); (home / ".codex").mkdir(parents=True)
    token, key = secrets.token_hex(16), secrets.token_hex(16)
    switches = {k: os.environ.get(k, v) for k, v in SERVER_SWITCHES.items()}
    base_env = {**os.environ, **switches, "DEXICL_TASK": TASK, "DEXICL_FINGER_SPACE": A.FINGER_SPACE, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
                "PYTHONPATH": str(ROOT)}
    env = {**base_env, "DEXICL_TRIAL_DIR": str(out), "DEXICL_SEED": str(seed), "DEXICL_SIDE": side,
           "DEXICL_EPISODE_SEEDS": ",".join(map(str, episode_seeds)), "DEXICL_EPISODE_SIM_TIME": str(sim_time), "DEXICL_EPISODE_QUERIES": str(queries),
           "DEXICL_PRACTICE_SIM_TIME": str(practice_time), "DEXICL_PRACTICE_SEEDS": ",".join(map(str, practice_seeds)),
           "DEXICL_AGENT_TOKEN": token, "DEXICL_RUNNER_KEY": key, "DEXICL_GATED": "0"}
    if prior_port:
        env.update({"DEXICL_PRIOR_PORT": str(prior_port), "DEXICL_PRIOR_AUTHKEY": prior_authkey})
    else:
        env.pop("DEXICL_PRIOR_PORT", None)
    instruction = task_spec.instruction(TASK, side)          # tasks/<task>/task.json: all the agent is told about the task
    env["DEXICL_INSTRUCTION"] = instruction
    if mode == "zero-shot":
        sys_prompt = AP.zero_shot_prompt(instruction, sim_time, timeout, episodes, bool(prior_port), queries)
    else:
        sys_prompt = AP.policy_prompt(instruction, practice_time, len(eval_seeds), sim_time, eval_wall_s, timeout, episodes, sim_time,
                                      switches["DEXICL_FEEDBACK"], bool(prior_port), queries)
    (out / "system_prompt.txt").write_text(sys_prompt)
    config = {"protocol_version": PROTOCOL_VERSION, "mode_protocol": mode, "task": TASK, "instruction": instruction, "seed": seed, "side": side, "k": 0, "model": model, "effort": effort,
              "practice_sim_time": practice_time, "practice_seeds": practice_seeds, "episodes": episodes, "episode_seeds": episode_seeds,
              "sim_time_per_episode": sim_time, "eval_seeds": eval_seeds if mode == "policy" else [], "eval_wall_s_per_episode": eval_wall_s, "session_wall_s": timeout,
              "max_turns": max_turns, "queries_per_episode": queries if prior_port else 0, "prior": bool(prior_port),
              "prior_prompt": "coding" if prior_port else None, "finger_space": A.FINGER_SPACE, "agent_given": switches,
              "agent_tools": CLAUDE_TOOLS if backend != "codex" else "codex shell", "workspace_from": str(workspace_from) if workspace_from else None,
              "backend": "codex" if backend == "codex" else "claude-code", "mode": "coding-agent", "scene_version": scene_version(),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    if mode == "policy" and not (ws / "policy.py").exists():
        (ws / "policy.py").write_text(AP.POLICY_TEMPLATE)
    (out / "prompt.txt").write_text(AP.KICKOFF)
    for name in ROBOT_MODEL:
        (ws / "robot_model" / name).mkdir(parents=True, exist_ok=True)      # mount points
    (ws / "client").mkdir(exist_ok=True)
    model_binds = sum((["--bind", f"{p}:/workspace/robot_model/{name}:ro"] for name, p in ROBOT_MODEL.items() if p.exists()), [])
    agent_binds = list(model_binds)
    extra = {}
    if prior_port:
        (ws / "client_experience").mkdir(exist_ok=True)
        agent_binds += ["--bind", f"{EXPERIENCE_DIR}:/workspace/client_experience:ro"]; extra["_PYTHONPATH"] = ":/workspace/client_experience"
    if backend == "codex":
        # Codex CLI (static binary) non-interactively; no --system-prompt, so the protocol goes into AGENTS.md (read by Codex from the
        # workspace) and ahead of the kick-off. Its own sandbox is off: the container is the sandbox.
        (ws / "AGENTS.md").write_text(sys_prompt)
        cred_src, cred_dst = Path.home() / ".codex" / "auth.json", home / ".codex" / "auth.json"
        agent_binds += ["--bind", f"{CODEX_BIN_DIR}:/opt/codex/bin:ro"]
        extra.update({"PATH": "/opt/codex/bin:/usr/local/bin:/usr/bin:/bin", "CODEX_HOME": "/workspace/home/.codex"})
        argv = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox",
                "-C", "/workspace", "-m", model, "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{effort}"',
                *sum((["--disable", f] for f in CODEX_DISABLED_FEATURES), []), "-o", "/workspace/home/last_message.txt", sys_prompt + "\n\n" + AP.KICKOFF]
    else:
        cred_src, cred_dst = Path.home() / ".claude" / ".credentials.json", home / ".claude" / ".credentials.json"
        if CLAUDE_TOKEN_FILE.exists():
            cred_src = cred_dst = None
        (home / ".claude.json").write_text(json.dumps({"hasCompletedOnboarding": True, "numStartups": 1, "autoUpdates": False, "theme": "dark"}))
        agent_binds += ["--bind", f"{CLAUDE_BIN}:/usr/local/bin/claude:ro"]
        extra.update({"PATH": "/usr/local/bin:/usr/bin:/bin", "CLAUDE_CONFIG_DIR": "/workspace/home/.claude", "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1"})
        argv = ["claude", "-p", AP.KICKOFF, "--output-format", "stream-json", "--verbose", "--model", model, "--effort", effort,
                "--system-prompt", sys_prompt, "--tools", CLAUDE_TOOLS, "--dangerously-skip-permissions", "--max-turns", str(max_turns),
                "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config"]
    cmd = container_cmd(ws, home, "__PORT__", "__TOKEN__", agent_binds, extra, argv)
    (out / "agent_cmd.json").write_text(json.dumps(cmd, indent=1))      # the token is filled in at launch and not written to disk
    if dry_run:
        return config
    srv, port = start_robot_server(out, env)
    rc, t0 = None, time.time()
    try:
        if (out / "server_obs_0000.png").exists():
            shutil.copy(out / "server_obs_0000.png", out / "obs_0000.png"); shutil.copy(out / "server_obs_0000.txt", out / "obs_0000.txt")
        if cred_src:
            shutil.copy(cred_src, cred_dst)
        live = [c.replace("__PORT__", str(port)).replace("__TOKEN__", token) for c in cmd]
        rc = run_agent(live, out, timeout)
        try:
            server_call(port, token, {"op": "finalize", "key": key})      # scores what was in progress and writes result.json
        except Exception as e:
            print("finalize failed:", e, file=sys.stderr)
    finally:
        remove_credentials(home, cred_src, cred_dst)                       # before anything else runs, and whatever happened above
        srv.terminate()
    wall = round(time.time() - t0, 1)
    events = parse_stream(out / "stream.jsonl")
    calls, texts, usage, rate, result = (summarize_codex_events if backend == "codex" else summarize_events)(events)
    if backend == "codex" and (home / "last_message.txt").exists():
        texts.append((home / "last_message.txt").read_text())
    steps = [json.loads(l) for l in open(out / "steps.jsonl")] if (out / "steps.jsonl").exists() else []
    cmd_kinds = ["retrieve" if "retrieve" in s else "inspect" if "inspect" in s else "force_targets" if "force_targets" in s else "note" if "note" in s and "cmd" not in s
                 else "episode_end" if "episode_end" in s else "command" for s in steps]
    sim_result = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
    code_files = sorted(str(p.relative_to(ws)) for p in ws.rglob("*.py") if not ({"home", "client", "client_experience", "robot_model"} & set(p.relative_to(ws).parts)))
    policy_eval = None
    if not skip_eval:
        try:
            policy_eval = evaluate_policy(out, ws, side, eval_seeds, sim_time, eval_wall_s, base_env, model_binds, config)
        except Exception as e:
            policy_eval = {"seeds": eval_seeds, "success": [False] * len(eval_seeds), "success_rate": 0.0, "episodes": [], "error": f"{type(e).__name__}: {e}"}
    seeds_run = (sim_result or {}).get("episode_seeds") or config["practice_seeds"][:1]
    summary = {**config, "episode_seeds": seeds_run,          # every layout the session went through, in order (what the viewer replays)
               "test_episode_seeds": episode_seeds, "returncode": rc, "wall_s": wall, "n_tool_calls": len(calls), "agent_tool_calls": [c["name"] for c in calls],
               "robot_commands": {k: cmd_kinds.count(k) for k in set(cmd_kinds)}, "calls": [k for k in cmd_kinds if k != "episode_end"],
               "usage": usage, "rate_limit": rate, "claude_result": result, "final_text": texts[-1][:2000] if texts else "", "code_files": code_files,
               "episode_results": [json.loads(f.read_text()) for f in sorted(out.glob("result_e*.json"))], "sim": sim_result,
               "practice": {"sim_time_used": (sim_result or {}).get("practice_sim_time"), "resets": (sim_result or {}).get("episode_phase", []).count("practice")},
               "test_success": (sim_result or {}).get("test_success", []), "policy_eval": policy_eval,
               "episode_wall_s": (sim_result or {}).get("episode_wall_s", []), "episode_sim_time": (sim_result or {}).get("episode_sim_time", []),
               "success": (bool(policy_eval and policy_eval["success"] and all(policy_eval["success"])) if mode == "policy"
                           else bool(sim_result and sim_result.get("test_success") and all(sim_result["test_success"])))}
    (out / "trial.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=1, help="layout seed of the scene (of the first one with --episodes > 1)")
    ap.add_argument("--side", default="bimanual" if TASK in ("microwave", "ipad", "assembly", "bottle", "door", "cabinet") else "right")
    ap.add_argument("--model", default="claude-opus-5-5"); ap.add_argument("--effort", default="medium")
    ap.add_argument("--backend", default="claude", choices=["claude", "codex"], help="codex: OpenAI Codex CLI (e.g. --model gpt-6-astra)")
    ap.add_argument("--mode", default="zero-shot", choices=["zero-shot", "policy"], help="zero-shot: one scene, no practice, the agent works until done; "
                    "policy: practice, then its policy.py on held-out layouts")
    ap.add_argument("--episodes", type=int, default=None, help="scenes in the session (seeds seed, seed+2, ...); default 1 in zero-shot mode, 0 in policy mode")
    ap.add_argument("--sim-time", type=float, default=180.0, help="simulated seconds of robot motion per episode")
    ap.add_argument("--practice-time", type=float, default=0.0, help="policy mode: simulated seconds for the whole practice phase (default 1200)")
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[101, 103, 105, 107, 109], help="policy mode: held-out layouts the policy is run on")
    ap.add_argument("--eval-wall", type=float, default=600.0, help="policy mode: wall-clock seconds per evaluation episode")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--workspace-from", default=None, help="an earlier trial directory (or its ws/): start from its workspace files")
    ap.add_argument("--timeout", type=int, default=7200, help="wall-clock seconds for the agent session"); ap.add_argument("--max-turns", type=int, default=600)
    ap.add_argument("--prior-port", type=int, default=None, help="optional: port of the experience server (off by default)")
    ap.add_argument("--prior-authkey", default="vitra-prior"); ap.add_argument("--queries", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true", help="write config.json, system_prompt.txt and the agent command; start nothing")
    a = ap.parse_args()
    eps = a.episodes if a.episodes is not None else (1 if a.mode == "zero-shot" else 0)
    s = run(a.out, a.seed, a.side, a.model, a.practice_time, eps, a.sim_time, a.eval_seeds, a.eval_wall, a.queries, a.prior_port, a.prior_authkey,
            a.timeout, a.effort, a.max_turns, a.dry_run, a.backend, a.workspace_from, a.skip_eval, a.mode)
    print(json.dumps({k: v for k, v in s.items() if k in ("task", "side", "seed", "success", "episode_wall_s", "episode_sim_time", "policy_eval", "test_success", "practice", "n_tool_calls", "robot_commands", "usage",
                                                           "wall_s", "returncode", "code_files")}, indent=1))
