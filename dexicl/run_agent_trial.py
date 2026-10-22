"""Coding-agent trial: the agent runs inside an Apptainer container with a shell and a workspace, and reaches the robot
and the experience database only through agent_client/ (sockets to dexicl.robot_server + the prior server on this node).

    python -m dexicl.run_agent_trial --out <dir> --seed 1 --side right --episodes 3 --model claude-opus-5-5 --prior-port <port>
Needs: the python311.sif image, agent_client/_deps (numpy, pillow for the container's python), the claude binary.
"""
import argparse, json, os, secrets, shutil, subprocess, sys, time
from pathlib import Path

from dexicl import prompts as P, actions as A
from dexicl.tasks import TASK
from dexicl.run_trial import summarize_events, parse_stream, replay_score, scene_version

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "agent_client"
SIF = Path(os.environ.get("DEXICL_SIF", "/scratch/tk3817/sim/containers/python311.sif"))
PY = Path(os.environ.get("DEXICL_PY", "/scratch/tk3817/vitra/.pixi/envs/sim/bin/python"))
CLAUDE_BIN = Path(os.environ.get("DEXICL_CLAUDE_BIN", Path.home() / ".local/bin/claude")).resolve()
CODEX_BIN_DIR = Path(os.environ.get("DEXICL_CODEX_BIN_DIR", "/projects/work/yang-lab/users/tk3817/.pixi/envs/nodejs/lib/node_modules/@openai/codex/"
                                    "node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin"))   # static musl `codex` + helpers
CODEX_DISABLED_FEATURES = ("browser_use", "browser_use_external", "computer_use", "image_generation", "multi_agent", "plugins", "apps",
                           "skill_search", "in_app_local_automation")   # the agent gets the shell, the workspace and the two client modules only
APPTAINER = shutil.which("apptainer") or shutil.which("apptainer", path="/share/apps/apptainer/bin:/usr/bin:/usr/local/bin") or "/share/apps/apptainer/bin/apptainer"

AGENT_PROTOCOL = """You are controlling a simulated bimanual robot ('sharpa_bimanual') by writing and running Python code in /workspace.
The robot and the human-experience database are reachable ONLY through the client library in /workspace/client (read
/workspace/client/README.md first; it documents every call). The robot is exposed at the joint level like a real
position-controlled robot: raw joint state, torques, fingertip forces, cameras, and joint position targets applied over a
duration you choose; kinematics helpers and the robot's model files are available if you want them. Observing is free.
Each episode has a budget of {sim_time:.0f} s of simulated robot time and {queries} experience queries. Give each command a
`note` (one or two sentences for the human watching: what you see, why you move). Cameras come back as image arrays: save
them to files and open the files to look. Write whatever code helps (controllers, servo loops, helpers, analysis of the
experience database); keep it in /workspace, it persists across episodes.
{episodes_line}Call r.done(summary, hindsight) when the goal is achieved and r.give_up(reason, hindsight) when it cannot be.
Experience: a massive record of prior human experience, hundreds of thousands of short egocentric clips of human hands
doing everyday tasks with their 3D hand motion, searchable by words. Use it as a prior for how to grasp: look at the
clips' frames and fingertip trajectories, command those fingertip postures, or replay a clip's finger motion. This is
required, not optional: in every episode, before your first attempt to close the hand on the object, search the
experience for the manipulation you are about to do and base your grasp on it; say in your notes which clip you follow.

Embodiment notes:
"""


def system_prompt(sim_time, queries, episodes):
    ep = ("" if episodes <= 1 else f"This trial has {episodes} episodes in this one session: done/give_up (or an exhausted budget) ends the "
          "episode, the scene resets with a new object layout and the next episode's first observation is returned; each episode has its "
          "own budget. This is a new embodiment and new sensors for you: treat the early episodes as practice and do better later. ")
    notes = P.EMBODIMENT_NOTES_MICROWAVE if TASK == "microwave" else P.EMBODIMENT_NOTES_PICK if TASK == "pick" else P.EMBODIMENT_NOTES
    # the notes describe the move_to action space of the tool-call protocol; in this mode the agent commands joints directly
    notes = notes.split("- left_x / right_x", 1)[0] + ("The task frame used by ik()/fk() and <side>_grasp_site: origin on the rail between the bases at arm-base "
        "height, +x forward over the table, +y left, +z up; yaw/pitch/roll are relative to the start orientation (palms down, fingers forward), "
        "applied in that order; positive pitch tips the fingers down, positive roll tilts the hand toward +y.\n") + "- Fingertip" + notes.split("- Fingertip", 1)[1] if "- Fingertip" in notes else notes
    notes = notes.split("State layout:", 1)[0].rstrip() + "\nThe observation fields (joint angles, torques, fingertip positions and forces, grasp-site poses) are documented in /workspace/client/README.md.\n"
    return AGENT_PROTOCOL.format(sim_time=sim_time, queries=queries, episodes_line=ep) + notes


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


def run(out, seed, side, episodes, model, sim_time, queries, prior_port, prior_authkey, timeout, effort="medium", max_turns=400, dry_run=False,
        backend="claude"):
    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ws = out / "ws"; (ws / "home" / ".claude").mkdir(parents=True); (ws / "home" / ".codex").mkdir(parents=True)
    token = secrets.token_hex(16)
    episode_seeds = [seed + 2 * i for i in range(episodes)]
    env = {k: v for k, v in os.environ.items()}
    env.update({"DEXICL_TRIAL_DIR": str(out), "DEXICL_SEED": str(seed), "DEXICL_SIDE": side, "DEXICL_TASK": TASK,
                "DEXICL_EPISODE_SEEDS": ",".join(map(str, episode_seeds)), "DEXICL_EPISODE_SIM_TIME": str(sim_time), "DEXICL_EPISODE_QUERIES": str(queries),
                "DEXICL_FINGER_SPACE": A.FINGER_SPACE, "DEXICL_AGENT_TOKEN": token, "MUJOCO_GL": "egl", "PYTHONPATH": str(ROOT)})
    if prior_port:
        env.update({"DEXICL_PRIOR_PORT": str(prior_port), "DEXICL_PRIOR_AUTHKEY": prior_authkey})
    sys_prompt = system_prompt(sim_time, queries, episodes)
    (out / "system_prompt.txt").write_text(sys_prompt)
    config = {"task": TASK, "seed": seed, "side": side, "k": 0, "model": model, "effort": effort, "sim_time_per_episode": sim_time, "queries_per_episode": queries,
              "prior": bool(prior_port), "prior_prompt": "coding", "finger_space": A.FINGER_SPACE, "episodes": episodes, "episode_seeds": episode_seeds,
              "backend": "codex" if backend == "codex" else "claude-code", "mode": "coding-agent", "scene_version": scene_version(),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    # workspace: task file + a private HOME with the agent's credentials
    task_md = (f"# Task\n\nRead /workspace/client/README.md first.\n\nGoal: see `Robot().spec()['instruction']` (and the observation text). "
               f"Episodes: {episodes} (the object layout changes). Budget per episode: {sim_time:.0f} s of simulated robot time and {queries} experience "
               "queries. Use `python3`; numpy and pillow are available. Robot model files: /workspace/robot_model.\n")
    (ws / "TASK.md").write_text(task_md)
    prompt = ("Solve the robot task. Start by reading /workspace/TASK.md and /workspace/client/README.md, then observe, look at the camera "
              "images, search the experience database, and write and run your code. Report briefly at the end.")
    (out / "prompt.txt").write_text(prompt)
    model_binds = sum((["--bind", f"{p}:/workspace/robot_model/{name}:ro"] for name, p in ROBOT_MODEL.items() if p.exists()), [])
    common_env = f"SIM_PORT=__PORT__,SIM_TOKEN={token},PYTHONPATH=/workspace/client/_deps:/workspace/client,TERM=dumb"
    if backend == "codex":
        # Codex CLI (static binary) non-interactively; no --system-prompt, so the protocol goes into AGENTS.md (read by Codex from the
        # workspace) and ahead of the task prompt. Its own sandbox is off: the container is the sandbox.
        shutil.copy(Path.home() / ".codex" / "auth.json", ws / "home" / ".codex" / "auth.json")
        (ws / "AGENTS.md").write_text(sys_prompt)
        full_prompt = sys_prompt + "\n\n" + prompt
        cmd = [APPTAINER, "exec", "--contain", "--cleanenv", "--pwd", "/workspace", "--home", f"{ws / 'home'}:/workspace/home",
               "--env", common_env + ",PATH=/opt/codex/bin:/usr/local/bin:/usr/bin:/bin,CODEX_HOME=/workspace/home/.codex",
               "--bind", f"{ws}:/workspace", "--bind", f"{CLIENT_DIR}:/workspace/client:ro", "--bind", f"{CODEX_BIN_DIR}:/opt/codex/bin:ro", *model_binds,
               str(SIF), "codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox",
               "-C", "/workspace", "-m", model, "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{effort}"',
               *sum((["--disable", f] for f in CODEX_DISABLED_FEATURES), []), "-o", "/workspace/home/last_message.txt", full_prompt]
    else:
        shutil.copy(Path.home() / ".claude" / ".credentials.json", ws / "home" / ".claude" / ".credentials.json")
        (ws / "home" / ".claude.json").write_text(json.dumps({"hasCompletedOnboarding": True, "numStartups": 1, "autoUpdates": False, "theme": "dark"}))
        cmd = [APPTAINER, "exec", "--contain", "--cleanenv", "--pwd", "/workspace", "--home", f"{ws / 'home'}:/workspace/home",
               "--env", common_env + ",PATH=/usr/local/bin:/usr/bin:/bin,CLAUDE_CONFIG_DIR=/workspace/home/.claude,DISABLE_AUTOUPDATER=1,DISABLE_TELEMETRY=1",
               "--bind", f"{ws}:/workspace", "--bind", f"{CLIENT_DIR}:/workspace/client:ro", "--bind", f"{CLAUDE_BIN}:/usr/local/bin/claude:ro", *model_binds,
               str(SIF), "claude", "-p", prompt, "--output-format", "stream-json", "--verbose", "--model", model, "--effort", effort,
               "--system-prompt", sys_prompt, "--dangerously-skip-permissions", "--max-turns", str(max_turns), "--no-session-persistence",
               "--setting-sources", ""]
    (out / "agent_cmd.json").write_text(json.dumps(cmd, indent=1))
    if dry_run:
        return config
    (ws / "robot_model").mkdir(exist_ok=True)
    for name in ROBOT_MODEL:
        (ws / "robot_model" / name).mkdir(exist_ok=True)      # mount points
    srv, port = start_robot_server(out, env)
    try:
        if (out / "server_obs_0000.png").exists():
            shutil.copy(out / "server_obs_0000.png", out / "obs_0000.png"); shutil.copy(out / "server_obs_0000.txt", out / "obs_0000.txt")
        cmd = [c.replace("__PORT__", str(port)) for c in cmd]
        t0 = time.time()
        with open(out / "stream.jsonl", "w") as fout, open(out / "stderr.txt", "w") as ferr:
            try:
                rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr, timeout=timeout,
                                    env={"PATH": os.environ["PATH"] + ":/share/apps/apptainer/bin", "HOME": os.environ["HOME"],
                                         "APPTAINER_CACHEDIR": os.environ.get("APPTAINER_CACHEDIR", "/scratch/tk3817/.apptainer")}).returncode
            except subprocess.TimeoutExpired:
                rc = -9
    finally:
        srv.terminate()
    events = parse_stream(out / "stream.jsonl")
    calls, texts, usage, rate, result = (summarize_codex_events if backend == "codex" else summarize_events)(events)
    if backend == "codex" and (ws / "home" / "last_message.txt").exists():
        texts.append((ws / "home" / "last_message.txt").read_text())
    steps = [json.loads(l) for l in open(out / "steps.jsonl")] if (out / "steps.jsonl").exists() else []
    cmd_kinds = ["retrieve" if "retrieve" in s else "inspect" if "inspect" in s else "note" if "note" in s and "cmd" not in s
                 else "episode_end" if "episode_end" in s else "command" for s in steps]
    res_path = out / "result.json"
    sim_result = json.loads(res_path.read_text()) if res_path.exists() else replay_score(out, seed, side)
    code_files = sorted(str(p.relative_to(ws)) for p in ws.rglob("*.py") if "home" not in p.parts)
    summary = {**config, "returncode": rc, "wall_s": round(time.time() - t0, 1), "n_tool_calls": len(calls), "agent_tool_calls": [c["name"] for c in calls],
               "robot_commands": {k: cmd_kinds.count(k) for k in set(cmd_kinds)}, "calls": [k for k in cmd_kinds if k != "episode_end"],
               "usage": usage, "rate_limit": rate, "claude_result": result, "final_text": texts[-1][:2000] if texts else "", "code_files": code_files,
               "episode_results": [json.loads(f.read_text()) for f in sorted(out.glob("result_e*.json"))], "sim": sim_result,
               "success": bool(sim_result and sim_result.get("success"))}
    (out / "trial.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--side", default="bimanual" if TASK == "microwave" else "right")
    ap.add_argument("--episodes", type=int, default=3); ap.add_argument("--model", default="claude-opus-5-5"); ap.add_argument("--effort", default="medium")
    ap.add_argument("--sim-time", type=float, default=180.0, help="simulated seconds of robot motion per episode")
    ap.add_argument("--queries", type=int, default=40, help="experience queries per episode"); ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--prior-port", type=int, default=None); ap.add_argument("--prior-authkey", default="vitra-prior")
    ap.add_argument("--timeout", type=int, default=5400); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backend", default="claude", choices=["claude", "codex"], help="codex: OpenAI Codex CLI (e.g. --model gpt-6-astra)")
    a = ap.parse_args()
    s = run(a.out, a.seed, a.side, a.episodes, a.model, a.sim_time, a.queries, a.prior_port, a.prior_authkey, a.timeout, a.effort, a.max_turns, a.dry_run,
            backend=a.backend)
    print(json.dumps({k: v for k, v in s.items() if k in ("seed", "side", "success", "n_tool_calls", "robot_commands", "usage", "wall_s", "returncode", "code_files")}, indent=1))
