"""Does a model we serve work inside Claude Code: tool calls over several turns, images returned by the Read tool, reasoning, no Claude login.
    python scripts/serving/check_served_model.py <model> [effort]      (prints PASS/FAIL per check; run it on the node the simulators use)"""
import json, random, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PIL import Image, ImageDraw, ImageFont
from dex_agent_bench import agent_runtime as RT

model, effort = sys.argv[1], (sys.argv[2:] or ["high"])[0]
ep = RT.local_endpoint(model); info = RT.endpoint_info(ep) if ep else None
print("server", bool(info), "context", (info or {}).get("max_model_len"))
out = Path(tempfile.mkdtemp(dir="/scratch/tk3817/claude_tmp", prefix="served_")); ws = out / "ws"; home = ws / "home"; (home / ".claude").mkdir(parents=True); (ws / "client").mkdir()
N = 4; nums, cols = [str(random.randint(1000, 9999)) for _ in range(N)], random.sample(["red", "green", "blue", "yellow", "black", "orange"], N)
for i in range(N):
    im = Image.new("RGB", (640, 360), "white"); d = ImageDraw.Draw(im)
    d.rectangle([400, 60, 600, 300], fill=cols[i])
    t = Image.new("RGB", (60, 14), "white"); ImageDraw.Draw(t).text((4, 1), nums[i], fill="black"); im.paste(t.resize((360, 84), Image.NEAREST), (20, 130))
    im.resize((640 * (3 if i == 0 else 1), 360 * (3 if i == 0 else 1))).save(ws / f"view_{i}.png")          # the first is slow to read
(home / ".claude.json").write_text(json.dumps({"hasCompletedOnboarding": True}))
prompt = ("Open view_0.png, view_1.png, view_2.png and view_3.png with the Read tool, all four in one parallel batch of calls. Each shows a number and a coloured rectangle. Look at them yourself, do not process them with code. "
          "Then, in a separate Bash call, compute the sum of the four numbers with python3, and write answer.json: {\"numbers\": [a, b, c, d], \"colours\": [a, b, c, d], \"sum\": s}.")
cmd = RT.container_cmd(ws, ws / "client", home, "0", "x", ["--bind", f"{RT.CLAUDE_BIN}:/usr/local/bin/claude:ro"], {"PATH": "/usr/local/bin:/usr/bin:/bin", "CLAUDE_CONFIG_DIR": "/workspace/home/.claude", "DISABLE_AUTOUPDATER": "1"},
                       ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose", "--model", model, "--effort", effort, "--tools", RT.CLAUDE_TOOLS,
                        "--dangerously-skip-permissions", "--max-turns", "20", "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config"])
t0 = time.time(); rc = RT.run_agent(cmd, out, 600)
ev = [json.loads(l) for l in open(out / "stream.jsonl") if l.strip().startswith("{")]
try: ans = json.loads((ws / "answer.json").read_text())
except Exception as e: ans = {"error": str(e)}
blocks = [b for e in ev if e.get("type") == "assistant" for b in e["message"]["content"]]
models = {e["message"].get("model") for e in ev if e.get("type") == "assistant"}
uses = [b["id"] for b in blocks if b["type"] == "tool_use"]; back = [b["tool_use_id"] for e in ev if e.get("type") == "user" and isinstance(e["message"]["content"], list) for b in e["message"]["content"] if b.get("type") == "tool_result"]
checks = {"results in call order": uses == back, "exit code 0": rc == 0, "numbers read from the images (2 wrong digits allowed)": sum(x != y for x, y in zip("".join(map(str, ans.get("numbers", []))).ljust(4 * N, "?"), "".join(nums))) <= 2, "colours read": [str(c).lower() for c in ans.get("colours", [])] == cols,
          "sum": ans.get("sum") == sum(map(int, ans.get("numbers", []) or [-1])), "tool calls >= 3": sum(b["type"] == "tool_use" for b in blocks) >= 3,
          "reasoning present": any(b["type"] == "thinking" and b.get("thinking") for b in blocks), "only our model answered": models <= {model}, "no Claude rate-limit events": not any(e.get("type") == "rate_limit_event" for e in ev)}
for k, v in checks.items(): print("PASS" if v else "FAIL", k)
print("truth", nums, cols, "answer", ans, "models", models, f"{time.time()-t0:.0f}s", out)
print("usage", next((e.get("usage") for e in ev if e.get("type") == "result"), None)); print((out / "stderr.txt").read_text()[-600:])
sys.exit(0 if all(checks.values()) else 1)
