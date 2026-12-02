"""Run one trial through the Codex app-server (JSON-RPC over stdio) with the sim tools as *dynamic tools*.

Why not `codex exec` + MCP: codex-cli >= 0.142 always defers MCP tools behind a server-side `tool_search`, and on the
ChatGPT-login route the model's `tool_search` call comes back to the client, which rejects it ("unsupported call"), so the
agent never sees move_to. Dynamic tools are client-provided function tools (deferLoading=false) that the app-server asks
the client to execute (`item/tool/call`), so the sim runs in this process (dexicl.mcp_server functions, same logs/files).

Protocol (codex-cli 0.163.0, `codex app-server generate-ts`): initialize -> thread/start{model, baseInstructions, cwd,
sandbox, approvalPolicy, ephemeral, dynamicTools} -> turn/start{threadId, input:[text|localImage]} -> notifications
(item/completed, thread/tokenUsage/updated, account/rateLimits/updated, turn/completed) and server requests
(item/tool/call -> {contentItems:[inputText|inputImage(data url)], success}).
"""
import base64, json, os, queue, random, subprocess, threading, time
from pathlib import Path

DISABLED_FEATURES = ("shell_tool", "unified_exec", "view_image", "image_generation", "sleep_tool", "tool_suggest", "apps",
                     "browser_use", "browser_use_external", "computer_use", "multi_agent")


class AppServer:
    def __init__(self, codex_bin="codex", extra_args=(), log_path=None, env=None):
        self.p = subprocess.Popen([codex_bin, "app-server", *extra_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(log_path.with_suffix(".stderr.txt"), "w") if log_path else subprocess.DEVNULL,
                                  text=True, env=env, bufsize=1)
        self.q = queue.Queue()
        self.pending = []                 # messages received while waiting for a request's reply, in arrival order
        self.log = open(log_path, "w") if log_path else None
        threading.Thread(target=self._reader, daemon=True).start()
        self.next_id = 1

    def _reader(self):
        for line in self.p.stdout:
            self.q.put(line)
        self.q.put(None)

    def send(self, obj):
        line = json.dumps(obj)
        if self.log:
            self.log.write(">> " + line + "\n"); self.log.flush()
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()

    def recv(self, timeout):
        if self.pending:
            return self.pending.pop(0)
        line = self.q.get(timeout=timeout)
        if line is None:
            raise EOFError("app-server closed")
        if self.log:
            self.log.write("<< " + line); self.log.flush()
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return {"_raw": line}

    def request(self, method, params, timeout=120):
        rid = self.next_id; self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = self.q.get(timeout=max(0.1, timeout - (time.time() - t0)))
            if line is None:
                raise EOFError("app-server closed")
            if self.log:
                self.log.write("<< " + line); self.log.flush()
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if m.get("id") == rid and "method" not in m:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m.get("result")
            self.pending.append(m)        # notifications / server requests that arrived meanwhile keep their order
        raise TimeoutError(method)

    def respond(self, rid, result):
        self.send({"jsonrpc": "2.0", "id": rid, "result": result})

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        self.p.terminate()
        if self.log:
            self.log.close()


def _content_items(blocks):
    """mcp_server tool return value (list of str / mcp Image / plain str) -> dynamic tool contentItems."""
    if isinstance(blocks, str):
        blocks = [blocks]
    items = []
    for b in blocks:
        if isinstance(b, str):
            items.append({"type": "inputText", "text": b})
        elif hasattr(b, "data"):            # mcp.server.fastmcp.Image
            fmt = getattr(b, "_format", None) or "png"
            items.append({"type": "inputImage", "imageUrl": f"data:image/{fmt};base64," + base64.b64encode(b.data).decode()})
        else:
            items.append({"type": "inputText", "text": str(b)})
    return items


def run_codex_trial(out, prompt_text, image_paths, sys_prompt, model, effort, tools, max_calls, codex_bin="codex",
                    timeout=3600, cwd=None, resume_thread=None, log_name="stream.jsonl"):
    """tools: {name: (callable, description, input_schema)}. Returns (calls, texts, usage, rate, result, rc).
    The thread is saved by Codex (~/.codex/sessions); result["thread_id"] lets run_trial --resume continue it later with
    resume_thread (the saved thread keeps its instructions and dynamic tools; `tools` then only maps names to callables)."""
    out = Path(out)
    cwd = Path(cwd or out / "cwd"); cwd.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    args = []   # app-server flags: feature flags and config overrides as in `codex exec` (no --ignore-user-config here)
    for f in DISABLED_FEATURES:
        args += ["--disable", f]
    args += ["-c", f"model_reasoning_effort={json.dumps(effort)}", "-c", 'approval_policy="never"']
    # Several app-servers starting at the same moment on different nodes can fail to open the shared ~/.codex SQLite
    # state over NFS ("failed to initialize sqlite state runtime", 2026-10-26: 2 of 3 simultaneous jobs): retry the
    # start with a jittered wait instead of scoring a trial that never ran.
    for attempt in range(6):
        srv = AppServer(codex_bin, args, log_path=out / log_name, env=env)
        try:
            srv.request("initialize", {"clientInfo": {"name": "dexicl", "title": "dexicl trial runner", "version": "0.1"},
                                       "capabilities": {"experimentalApi": True}})   # dynamicTools is an experimental API
            break
        except EOFError:
            time.sleep(2)                                    # let the dying app-server flush its stderr before reading it
            srv.close()
            errf = (out / log_name).with_suffix(".stderr.txt")
            err = errf.read_text() if errf.exists() else ""
            if "state runtime" not in err or attempt == 5:
                raise
            wait = 15 + random.uniform(0, 30) * (attempt + 1)
            print(f"codex app-server failed to start ({err.strip()[:120]}); retry {attempt + 1}/5 in {wait:.0f}s", flush=True)
            time.sleep(wait)
    calls, texts, errors, rate_snapshots = [], [], [], []
    usage = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0}
    result = None
    rc = 0
    thread_id = thread_path = None
    t0 = time.time()
    try:
        srv.send({"jsonrpc": "2.0", "method": "initialized"})
        specs = [{"type": "function", "name": n, "description": d, "inputSchema": s, "deferLoading": False} for n, (_, d, s) in tools.items()]
        if resume_thread:
            th = srv.request("thread/resume", {"threadId": resume_thread, "excludeTurns": True})
        else:
            th = srv.request("thread/start", {"model": model, "cwd": str(cwd), "sandbox": "read-only", "approvalPolicy": "never",
                                              "ephemeral": False, "baseInstructions": sys_prompt, "dynamicTools": specs})
        thread_id = th["thread"]["id"] if isinstance(th.get("thread"), dict) else th.get("threadId") or th.get("id")
        thread_path = th["thread"].get("path") if isinstance(th.get("thread"), dict) else None
        inp = [{"type": "text", "text": prompt_text}] + [{"type": "localImage", "path": str(p)} for p in image_paths]
        srv.request("turn/start", {"threadId": thread_id, "input": inp, "effort": effort})
        while time.time() - t0 < timeout:
            try:
                m = srv.recv(timeout=60)
            except queue.Empty:
                continue
            meth = m.get("method")
            if meth == "item/tool/call":                      # ---- execute a sim tool in-process
                prm = m["params"]; name = prm["tool"]; args_ = prm.get("arguments") or {}
                if isinstance(args_, str):
                    try:
                        args_ = json.loads(args_)
                    except json.JSONDecodeError:
                        args_ = {}
                calls.append({"name": name, "input": args_})
                fn = tools.get(name, (None,))[0]
                if fn is None:
                    srv.respond(m["id"], {"contentItems": [{"type": "inputText", "text": f"unknown tool {name}"}], "success": False})
                    continue
                try:
                    blocks = fn(**args_)
                    srv.respond(m["id"], {"contentItems": _content_items(blocks), "success": True})
                except TypeError as ex:
                    srv.respond(m["id"], {"contentItems": [{"type": "inputText", "text": f"{name} rejected: bad arguments ({ex})"}], "success": False})
                except Exception as ex:
                    errors.append(f"{name}: {type(ex).__name__}: {ex}")
                    srv.respond(m["id"], {"contentItems": [{"type": "inputText", "text": f"{name} failed: {type(ex).__name__}: {ex}"}], "success": False})
                if len(calls) > max_calls + 5:              # the sim already ended the trial; stop a runaway loop
                    srv.request("turn/interrupt", {"threadId": thread_id, "turnId": prm.get("turnId")}, timeout=30)
            elif meth in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval", "item/permissions/requestApproval"):
                srv.respond(m["id"], {"decision": "decline"})
            elif meth == "item/tool/requestUserInput":
                srv.respond(m["id"], {"answers": {}})
            elif meth == "item/completed":
                it = (m.get("params") or {}).get("item") or {}
                if it.get("type") == "agentMessage" and (it.get("text") or "").strip():
                    texts.append(it["text"])
            elif meth == "thread/tokenUsage/updated":
                u = ((m.get("params") or {}).get("tokenUsage") or {})
                tot = u.get("total") or u
                usage.update({"input_tokens": int(tot.get("inputTokens", 0)), "cache_read_input_tokens": int(tot.get("cachedInputTokens", 0)),
                              "output_tokens": int(tot.get("outputTokens", 0)), "reasoning_output_tokens": int(tot.get("reasoningOutputTokens", 0))})
            elif meth == "account/rateLimits/updated":
                rate_snapshots.append((m.get("params") or {}).get("rateLimits"))
            elif meth == "turn/completed":
                turn = (m.get("params") or {}).get("turn") or {}
                result = {"subtype": "turn." + str(turn.get("status", "completed")), "is_error": turn.get("status") == "failed",
                          "error": (turn.get("error") or {}).get("message") if isinstance(turn.get("error"), dict) else turn.get("error")}
                break
            elif meth == "error":
                errors.append(json.dumps(m.get("params"))[:500])
            elif "id" in m and "method" in m:                 # unknown server request: refuse so the server does not hang
                srv.respond(m["id"], {})
        else:
            rc = -9
            result = {"subtype": "timeout", "is_error": True}
    except Exception as ex:
        errors.append(f"client: {type(ex).__name__}: {ex}")
        result = {"subtype": "client_error", "is_error": True, "error": str(ex)}
        rc = 1
    finally:
        srv.close()
    if result is not None:
        result.update({"errors": errors[-5:], "thread_id": thread_id, "thread_path": thread_path})
    rate = rate_snapshots[-1] if rate_snapshots else None
    return calls, texts, usage, rate, result, rc
