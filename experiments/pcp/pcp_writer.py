"""Pixel Code Policy (Jiang et al., arXiv 2611.40331), step 3: one coding-agent session that writes a policy from
demonstrations, offline. No simulator, no robot server, no task description: the agent gets the authors' prompt as it
is (its two placeholders filled in), this platform's technical interface, the demonstrations (Zarr), the authors'
generic reader and runtime, and a Python with NumPy, OpenCV, SciPy and Zarr.

    python -m experiments.pcp.pcp_writer --demos <task.zarr> --config <task_config.json> --out <run folder> [--model gpt-6-astra] [--effort xhigh] [--timeout 14400]

The run folder gets prompt.md, stream.jsonl (+ stream_ts.txt), config.json, writer.json and ws/ (the workspace; the policy
is in ws/candidate_1). Same container and agent command as dex_agent_bench.yam_agent_trial.
"""
import argparse, json, os, shutil, sys, tempfile, time
from pathlib import Path

os.environ.setdefault("DEXICL_TASK", "pick")
from dexicl import run_agent_trial as RT
from dexicl.run_trial import parse_stream

ROOT = Path(__file__).resolve().parents[2]
PCP = Path(os.environ.get("PCP_REPO", "/projects/work/yang-lab/users/tk3817/sim/pcp/PixelCodePolicy"))
DEPS = Path(os.environ.get("PCP_DEPS", "/projects/work/yang-lab/users/tk3817/sim/pcp/deps311"))
WS_ROOT = Path(os.environ.get("DEXICL_YAM_WS_ROOT", "/scratch/tk3817/claude_tmp/yam_ws"))
PLACEHOLDERS = ("`<path-to-demonstrations>`", "`<output-directory>`")


def build_prompt(interface):
    """scripts/make_task_prompt.py of the authors' repository, with this platform's technical interface appended."""
    prompt = (PCP / "prompt" / "pixel_code_policy_prompt.md").read_text()
    for p in PLACEHOLDERS:
        assert p in prompt, p
    prompt = prompt.replace(PLACEHOLDERS[0], "`/workspace/demonstrations/task.zarr`").replace(PLACEHOLDERS[1], "`/workspace/candidate_1`")
    return prompt.rstrip() + "\n\n---\n\n" + Path(interface).read_text().rstrip() + "\n"


def run(demos, config, out, model="gpt-6-astra", effort="xhigh", timeout=14400, interface=None, task=None):
    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    WS_ROOT.mkdir(parents=True, exist_ok=True)
    ws = Path(tempfile.mkdtemp(prefix="pw_", dir=WS_ROOT)); home = ws / "home"
    (home / ".codex").mkdir(parents=True)
    (ws / "demonstrations").mkdir()
    shutil.copytree(demos, ws / "demonstrations" / "task.zarr")
    tc = json.loads(Path(config).read_text()); tc["task"] = "task"                    # the task's name says what it is: not given
    (ws / "demonstrations" / "task_config.json").write_text(json.dumps(tc, indent=1))
    common = PCP / "claude_exploration_setup" / "common"                 # the authors' reader and runtime, generic over the robot layout
    shutil.copytree(common / "pixel_policy", ws / "pixel_policy"); shutil.copy(common / "pcp_runtime.py", ws / "pcp_runtime.py")
    prompt = build_prompt(interface or ROOT / "experiments" / "pcp" / "technical_interface_yam58.md")
    (out / "prompt.md").write_text(prompt)
    cfg = {"mode": "pixel-code-policy-writer", "model": model, "effort": effort, "backend": "codex", "session_wall_s": timeout, "demonstrations": str(demos),
           "task_config": json.loads(Path(config).read_text()), "pcp_repo": str(PCP), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "agent_given": "the authors' prompt + this platform's technical interface; demonstrations (Zarr); pixel_policy reader; pcp_runtime.py; NumPy, OpenCV, SciPy, Zarr. No simulator, no task description."}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    env = ("PYTHONPATH=/workspace/deps:/workspace,TERM=dumb,PATH=/opt/codex/bin:/usr/local/bin:/usr/bin:/bin,CODEX_HOME=/workspace/home/.codex,"
           "OMP_NUM_THREADS=8,OPENBLAS_NUM_THREADS=8")
    argv = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox",
            "-C", "/workspace", "-m", model, "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{effort}"',
            *sum((["--disable", f] for f in RT.CODEX_DISABLED_FEATURES), []), "-o", "/workspace/home/last_message.txt", prompt]
    (ws / "deps").mkdir()
    cmd = [RT.APPTAINER, "exec", "--contain", "--cleanenv", "--pid", "--pwd", "/workspace", "--home", f"{home}:/workspace/home", "--env", env,
           "--bind", f"{ws}:/workspace", "--bind", f"{DEPS}:/workspace/deps:ro", "--bind", f"{RT.CODEX_BIN_DIR}:/opt/codex/bin:ro", str(RT.SIF), *argv]
    (out / "agent_cmd.json").write_text(json.dumps(cmd[:-1] + ["<prompt.md>"], indent=1))
    cred_src, cred_dst = Path.home() / ".codex" / "auth.json", home / ".codex" / "auth.json"
    t0, rc = time.time(), None
    try:
        shutil.copy(cred_src, cred_dst)
        rc = RT.run_agent(cmd, out, timeout)
    finally:
        RT.remove_credentials(home, cred_src, cred_dst)
        try:
            shutil.move(str(ws), str(out / "ws"))
        except Exception as e:
            print("workspace not moved:", e, file=sys.stderr)
    ws = out / "ws"
    events = parse_stream(out / "stream.jsonl")
    calls, texts, usage, _, result = RT.summarize_codex_events(events)
    cand = ws / "candidate_1"
    files = sorted(str(p.relative_to(cand)) for p in cand.rglob("*") if p.is_file()) if cand.exists() else []
    summary = {**cfg, "returncode": rc, "wall_s": round(time.time() - t0, 1), "n_tool_calls": len(calls), "usage": usage,
               "final_text": (texts[-1][:4000] if texts else ""), "candidate_files": files[:200],
               "policy_written": (cand / "policy.py").exists() and (cand / "manifest.json").exists()}
    (out / "writer.json").write_text(json.dumps(summary, indent=1))
    n_demo = len(json.loads((Path(demos) / ".zattrs").read_text()).get("episodes", []))
    (out / "trial.json").write_text(json.dumps({                 # the run dashboard lists any folder with a trial.json
        "protocol_version": 2, "mode": "pixel-code-policy-writer", "mode_protocol": "pixel-code-policy (writing session)", "task": task or "?", "embodiment": "yam+sharpa",
        "model": model, "effort": effort, "backend": "codex", "seed": None, "started": cfg["started"], "session_wall_s": timeout, "agent_given": cfg["agent_given"],
        "agent_tools": "codex shell, offline", "returncode": rc, "wall_s": summary["wall_s"], "usage": usage, "final_text": summary["final_text"],
        "policy_source": {"demonstrations": f"{n_demo} recorded demonstrations (RGB from three cameras, robot states, commanded targets)", "writer": f"{model}, reasoning effort {effort}, one session"},
        "success": summary["policy_written"], "score": None, "episode_results": []}, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-astra"); ap.add_argument("--effort", default="xhigh"); ap.add_argument("--timeout", type=int, default=14400)
    ap.add_argument("--interface", default=None); ap.add_argument("--task", default=None, help="dashboard task id, e.g. rc-dv-stack-cube (never shown to the agent)")
    a = ap.parse_args()
    s = run(a.demos, a.config, a.out, a.model, a.effort, a.timeout, a.interface, a.task)
    print(json.dumps({k: s[k] for k in ("returncode", "wall_s", "n_tool_calls", "usage", "policy_written", "candidate_files")}, indent=1)[:3000])
