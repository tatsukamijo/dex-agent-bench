"""Runs a coding agent (Claude Code or Codex) in an Apptainer container next to a robot server.

Holds the container command, the agents' logins, the address of a model we serve ourselves, and readers for the event
streams both CLIs write. Needs the python311.sif image and the claude or codex binary.
"""
import json, os, shutil, subprocess, sys, time
from multiprocessing.connection import Client
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS_DIR = ROOT / "clients" / "_deps"                                    # numpy and pillow for the container's python
SIF = Path(os.environ.get("DEXBENCH_SIF", "/scratch/tk3817/sim/containers/python311.sif"))
CLAUDE_BIN = Path(os.environ.get("DEXBENCH_CLAUDE_BIN", Path.home() / ".local/bin/claude")).resolve()
CODEX_BIN_DIR = Path(os.environ.get("DEXBENCH_CODEX_BIN_DIR", "/scratch/tk3817/sim/rax/tools/codex-0.180.0/bin"))   # static musl `codex` + helpers
CODEX_DISABLED_FEATURES = ("browser_use", "browser_use_external", "computer_use", "image_generation", "multi_agent", "plugins", "apps",
                           "skill_search", "in_app_local_automation")   # the agent gets the shell and the workspace only
CLAUDE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"                          # no web tools, no subagents (the Codex run has them off too)
APPTAINER = shutil.which("apptainer") or shutil.which("apptainer", path="/share/apps/apptainer/bin:/usr/bin:/usr/local/bin") or "/share/apps/apptainer/bin/apptainer"
CREDENTIALS = (".claude/.credentials.json", ".codex/auth.json")
CLAUDE_TOKEN_FILE = Path.home() / ".claude" / "bench_token"                # long-lived token; when present no login file is copied into the run
CLAUDE_TOKEN_MAP = ROOT / "runs" / "claude_token_by_model.json"             # optional {model: file name in ~/.claude}: another account for that model

SERVE_DIR = ROOT / "runs" / "serve"         # address files written by scripts/serving/serve_model.sbatch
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


def parse_stream(path):
    """The events of a stream.jsonl; unreadable lines are skipped."""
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
    """Claude Code's stream-json -> (calls, texts, usage, rate limit, result)."""
    calls, texts, usage = [], [], {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}
    rate = None
    result = None
    for e in events:
        t = e.get("type")
        if t == "assistant":
            msg = e["message"]
            for c in msg.get("content", []):
                if c.get("type") == "tool_use":
                    calls.append({"name": c["name"], "input": c["input"]})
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


def container_cmd(ws, client_dir, home, port, token, binds, extra_env, argv):
    env = f"SIM_PORT={port},SIM_TOKEN={token},PYTHONPATH=/workspace/client/_deps:/workspace/client,TERM=dumb"
    env += "".join(f",{k}={v}" for k, v in extra_env.items())
    return [APPTAINER, "exec", "--contain", "--cleanenv", "--pwd", "/workspace", "--home", f"{home}:/workspace/home", "--env", env,
            "--bind", f"{ws}:/workspace", "--bind", f"{client_dir}:/workspace/client:ro", *binds, str(SIF), *argv]


HOST_ENV = lambda: {"PATH": os.environ["PATH"] + ":/share/apps/apptainer/bin", "HOME": os.environ["HOME"],
                    "APPTAINER_CACHEDIR": os.environ.get("APPTAINER_CACHEDIR", "/scratch/tk3817/.apptainer")}
