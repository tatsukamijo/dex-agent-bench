"""MCP stdio server exposing move_to / done / give_up for one trial of the Sharpa bimanual env.
Configured through environment variables (set by run_trial.py):
  DEXICL_TRIAL_DIR, DEXICL_SEED, DEXICL_SIDE, DEXICL_MAX_CALLS, DEXICL_REQUIRE_ALL (1/0), DEXICL_TASK (can|microwave)
"""
import io, json, os, sys, time
from pathlib import Path
import numpy as np
from mcp.server.fastmcp import FastMCP, Image
from PIL import Image as PILImage

os.environ.setdefault("MUJOCO_GL", "egl")
from dexicl.tasks import make_env, CAMERA_LABEL  # noqa: E402
from dexicl import actions as A  # noqa: E402
from dexicl import prompts as P  # noqa: E402

TRIAL_DIR = Path(os.environ.get("DEXICL_TRIAL_DIR", "runs/_adhoc"))
SEED = int(os.environ.get("DEXICL_SEED", "0"))
SIDE = os.environ.get("DEXICL_SIDE", "right")
MAX_CALLS = int(os.environ.get("DEXICL_MAX_CALLS", str(P.MAX_LLM_CALLS)))
REQUIRE_ALL = os.environ.get("DEXICL_REQUIRE_ALL", "1") == "1"
TRIAL_DIR.mkdir(parents=True, exist_ok=True)

mcp = FastMCP("sim")
STATE = {"env": None, "calls": 0, "ended": False, "log": []}


def env():
    if STATE["env"] is None:
        e = make_env()
        obs = e.reset(seed=SEED, side=SIDE)
        (TRIAL_DIR / "server_obs_0000.png").write_bytes(png(obs["composite"]))
        (TRIAL_DIR / "server_obs_0000.txt").write_text(obs["text"])
        STATE["env"] = e
    return STATE["env"]


def png(arr):
    b = io.BytesIO()
    PILImage.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


def obs_blocks(e, approver_msgs=(), prefix=""):
    obs = e.observe(approver_msgs)
    step = obs["step"]
    blocks = [prefix + obs["text"]]
    data = png(obs["composite"])
    (TRIAL_DIR / f"obs_{step:04d}.png").write_bytes(data)
    blocks.append(f"cameras {CAMERA_LABEL} (step {step}):")
    blocks.append(Image(data=data, format="png"))
    return blocks, obs


def write_result(reason, extra=None):
    e = env()
    e.settle(1.0)
    res = {"reason": reason, "seed": SEED, "side": SIDE, "calls": STATE["calls"], "object_init": e.object_init,
           **e.metrics(), **(extra or {})}
    (TRIAL_DIR / "result.json").write_text(json.dumps(res, indent=1))
    STATE["ended"] = True
    return res


def log_step(entry):
    STATE["log"].append(entry)
    with open(TRIAL_DIR / "steps.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


@mcp.tool(description=P.move_to_description(REQUIRE_ALL))
def move_to(targets: dict, note: str) -> list:
    STATE["calls"] += 1
    if STATE["ended"]:
        return ["The trial has already ended; no further motion is possible."]
    e = env()
    if STATE["calls"] > MAX_CALLS:
        write_result("budget_exhausted")
        return [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
    unknown = [k for k in targets if k not in A.DIM_INDEX]
    missing = [n for n in A.DIM_NAMES if n not in targets]
    bad = [k for k, v in targets.items() if k in A.DIM_INDEX and not isinstance(v, (int, float))]
    if unknown or bad or (REQUIRE_ALL and missing):
        msg = "move_to rejected; no motion executed."
        if unknown:
            msg += f" Unknown dimension names: {unknown[:8]}."
        if bad:
            msg += f" Non-numeric values for: {bad[:8]}."
        if REQUIRE_ALL and missing:
            msg += f" Missing {len(missing)} of 56 required dimensions, e.g. {missing[:6]}. Every call must specify all 56."
        log_step({"call": STATE["calls"], "step": e.step_count, "rejected": msg, "targets": targets, "note": note})
        blocks, obs = obs_blocks(e, [msg], prefix="")
        return blocks
    vec = A.dict_to_vec(targets, default=e.cmd)
    rep = e.execute(vec)
    blocks, obs = obs_blocks(e, rep["approver"])
    log_step({"call": STATE["calls"], "step": obs["step"], "targets": A.vec_to_dict(e.cmd), "requested": targets, "note": note,
              "n_steps": rep["n_steps"], "approver": rep["approver"], "state": obs["state"], "object_pos": obs["object_pos"],
              "success_now": e.success(), **({"door_angle": round(e.door_angle(), 4), "inside": e.hot_dog_inside(), "pressed": bool(e.pressed)} if hasattr(e, "door_angle") else {})})
    report = f"executing move_to over {rep['n_steps']} steps ({rep['seconds']:.1f}s)\n\n"
    blocks[0] = report + blocks[0]
    return blocks


@mcp.tool(description="Declare the task finished. The trial ends; a scorer judges success.")
def done(summary: str, hindsight: str) -> str:
    STATE["calls"] += 1
    if not STATE["ended"]:
        write_result("done", {"summary": summary, "hindsight": hindsight})
    return "Trial ended (done). The scorer will judge the outcome. Do not write anything further."


@mcp.tool(description="Stop trying; the task cannot be completed. The trial ends.")
def give_up(reason: str, hindsight: str) -> str:
    STATE["calls"] += 1
    if not STATE["ended"]:
        write_result("give_up", {"give_up_reason": reason, "hindsight": hindsight})
    return "Trial ended (give_up). Do not write anything further."


if __name__ == "__main__":
    mcp.run(transport="stdio")
