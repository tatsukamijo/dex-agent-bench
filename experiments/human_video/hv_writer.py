"""Human-video condition, step 1: one offline coding-agent session that writes hand-control code from videos of people.

The agent gets the task's instruction, a bundle of retrieved human clips (frames, reconstructed MANO hand joints, the
same motion mapped to the robot hand's 22 joints: runs/human_prior/<task>, built from VITRA-1M) and the robot client a
live agent gets (README + robot.py, to write against). It has no robot server and no simulator: nothing it writes is
run on the robot here. What it leaves in /workspace/human_video_skills is later put into a live agent's workspace
(dex_agent_bench.yam_agent_trial, DEXICL_YAM_SEED_DIR).

    python -m experiments.human_video.hv_writer --task-dir tasks_dexverse/<task> --clips runs/human_prior/<task> --out <run folder> [--model gpt-6-astra] [--effort medium] [--timeout 3600]
"""
import argparse, json, os, shutil, sys, tempfile, time
from pathlib import Path

os.environ.setdefault("DEXICL_TASK", "pick")
from dexicl import run_agent_trial as RT
from dexicl.run_trial import parse_stream
from dex_agent_bench.yam_agent_trial import build_client, DEPS_DIR

ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = Path(os.environ.get("DEXICL_YAM_WS_ROOT", "/scratch/tk3817/claude_tmp/yam_ws"))

PROMPT = """You are preparing hand-control code for a robot, from videos of people.

## The robot and the task
Two 6-joint arms on a table, each carrying a five-fingered hand with 22 joints. Later, a coding agent will control this
robot through the Python client in `/workspace/client` (read its README.md and robot.py: they are exactly what that
agent gets) to do this task:

    {instruction}

You have NO robot and NO simulator now: the client cannot connect to anything, so do not try to run robot commands.
You will not see the scene.

## What you have
`/workspace/human_videos/` holds short clips of people doing similar manipulation with their own hands, retrieved from
a large egocentric video collection. Start with its README.md. Per clip: frames, the reconstructed 3D hand joints over
time, and the same motion mapped to this robot hand's 22 joint angles. The people, objects and scenes differ from the
robot's task; the reconstruction and the mapping are imperfect.

## What to write
In `/workspace/human_video_skills/`, write Python code that the later agent can import to control the hands for this
task: finger motions and hand shapes for the phases the task needs (for example opening, closing on an object, holding,
releasing), expressed in the terms the client takes, plus a README.md that says what each piece does, which clips it
came from, what you could not determine from the videos, and what the later agent should check first on the robot.
Base it on what the clips show, and say where you had to guess. Check what you can offline (shapes, joint limits from
the client, that the code imports and runs without a robot). Python has NumPy and Pillow.

When you are done, reply with a short summary.
"""


def run(task_dir, clips, out, model="gpt-6-astra", effort="medium", timeout=3600):
    task_dir, out = Path(task_dir).resolve(), Path(out).resolve()
    tj = json.loads((task_dir / "task.json").read_text())
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    WS_ROOT.mkdir(parents=True, exist_ok=True)
    ws = Path(tempfile.mkdtemp(prefix="hv_", dir=WS_ROOT)); home = ws / "home"
    (home / ".codex").mkdir(parents=True); (ws / "client").mkdir(); (ws / "human_video_skills").mkdir()
    shutil.copytree(clips, ws / "human_videos", ignore=shutil.ignore_patterns("_*", "retrieval_log.json"))
    client = build_client(ROOT / "clients" / "yam_sharpa", Path(tempfile.mkdtemp(prefix="cl_", dir=WS_ROOT)), ("tactile", "force"))
    prompt = PROMPT.format(instruction=tj["instruction"])
    (out / "prompt.txt").write_text(prompt); (out / "system_prompt.txt").write_text("")
    cfg = {"protocol_version": 2, "mode": "human-video-skill-writer", "mode_protocol": "human-video skill writing (offline)", "task": "rc-" + task_dir.name, "embodiment": "yam+sharpa",
           "instruction": tj["instruction"], "task_title": tj.get("title"), "model": model, "effort": effort, "backend": "codex", "seed": None, "session_wall_s": timeout,
           "agent_given": "the task instruction; retrieved human clips (frames, MANO hand joints, joints mapped to the robot hand); the robot client README and robot.py. No robot, no simulator, no scene images.",
           "agent_tools": "codex shell, offline", "clips": str(clips), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    env = "PYTHONPATH=/workspace/client/_deps:/workspace,TERM=dumb,PATH=/opt/codex/bin:/usr/local/bin:/usr/bin:/bin,CODEX_HOME=/workspace/home/.codex,OMP_NUM_THREADS=4"
    argv = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox",
            "-C", "/workspace", "-m", model, "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{effort}"',
            *sum((["--disable", f] for f in RT.CODEX_DISABLED_FEATURES), []), "-o", "/workspace/home/last_message.txt", prompt]
    cmd = [RT.APPTAINER, "exec", "--contain", "--cleanenv", "--pid", "--pwd", "/workspace", "--home", f"{home}:/workspace/home", "--env", env,
           "--bind", f"{ws}:/workspace", "--bind", f"{client}:/workspace/client:ro", "--bind", f"{DEPS_DIR}:/workspace/client/_deps:ro",
           "--bind", f"{RT.CODEX_BIN_DIR}:/opt/codex/bin:ro", str(RT.SIF), *argv]
    cred_src, cred_dst = Path.home() / ".codex" / "auth.json", home / ".codex" / "auth.json"
    t0, rc = time.time(), None
    try:
        shutil.copy(cred_src, cred_dst)
        rc = RT.run_agent(cmd, out, timeout)
    finally:
        RT.remove_credentials(home, cred_src, cred_dst)
        try:
            shutil.rmtree(ws / "human_videos", ignore_errors=True)      # the clips stay in runs/human_prior; the run keeps what the agent wrote
            shutil.move(str(ws), str(out / "ws"))
        except Exception as e:
            print("workspace not moved:", e, file=sys.stderr)
    calls, texts, usage, _, _ = RT.summarize_codex_events(parse_stream(out / "stream.jsonl"))
    skills = out / "ws" / "human_video_skills"
    files = sorted(str(p.relative_to(skills)) for p in skills.rglob("*") if p.is_file() and "__pycache__" not in p.parts) if skills.exists() else []
    trial = {**cfg, "returncode": rc, "wall_s": round(time.time() - t0, 1), "n_tool_calls": len(calls), "usage": usage, "final_text": texts[-1][:4000] if texts else "",
             "skill_files": files, "success": any(f.endswith(".py") for f in files), "score": None, "episode_results": []}
    (out / "trial.json").write_text(json.dumps(trial, indent=1))
    return trial


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True); ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-astra"); ap.add_argument("--effort", default="medium"); ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    t = run(a.task_dir, a.clips, a.out, a.model, a.effort, a.timeout)
    print(json.dumps({k: t[k] for k in ("returncode", "wall_s", "n_tool_calls", "usage", "skill_files", "success")}, indent=1)[:3000])
