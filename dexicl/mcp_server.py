"""MCP stdio server exposing move_to / done / give_up for one trial of the Sharpa bimanual env.
Configured through environment variables (set by run_trial.py):
  DEXICL_TRIAL_DIR, DEXICL_SEED, DEXICL_SIDE, DEXICL_MAX_CALLS, DEXICL_REQUIRE_ALL (1/0), DEXICL_TASK (can|microwave)
"""
import io, json, os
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
# Multi-episode trials: after done / give_up / an exhausted episode budget the scene resets to the next layout and the new
# initial observation is returned in the same conversation, so later episodes can build on what the earlier ones showed.
EPISODE_SEEDS = [int(x) for x in os.environ.get("DEXICL_EPISODE_SEEDS", str(SEED)).split(",") if x.strip()]
N_EPISODES = len(EPISODE_SEEDS)
STOP_ON_SUCCESS = os.environ.get("DEXICL_STOP_ON_SUCCESS", "0") == "1"   # end the trial at the first successful episode
EPISODE_START = int(os.environ.get("DEXICL_EPISODE_START", "1"))   # > 1: a resumed trial (run_trial --resume) continuing here

mcp = FastMCP("sim")
STATE = {"env": None, "calls": 0, "ended": False, "log": [], "fingertip_ik": None,
         "episode": EPISODE_START, "ep_calls": 0, "episodes": []}        # calls = total; ep_calls = within the current episode
if EPISODE_START > 1:      # resumed trial: the earlier episodes' results and call count come from the trial directory
    STATE["episodes"] = [json.loads((TRIAL_DIR / f"result_e{i:02d}.json").read_text()) for i in range(1, EPISODE_START)]
    STATE["calls"] = sum(r["calls"] for r in STATE["episodes"])
TIPS = A.FINGER_SPACE == "tips"          # agent commands fingertip positions; dexicl.fingertips solves the joints


def fingertip_ik():
    if STATE["fingertip_ik"] is None:
        from dexicl.fingertips import FingertipIK
        STATE["fingertip_ik"] = FingertipIK()
    return STATE["fingertip_ik"]


def obs_text(e, obs):
    """Observation text; in fingertip mode the measured fingertip positions of both hands are appended."""
    if not TIPS:
        return obs["text"]
    from dexicl.fingertips import tips_text
    return obs["text"] + "\n" + tips_text(fingertip_ik(), e)


def env():
    if STATE["env"] is None:
        e = make_env()
        obs = e.reset(seed=EPISODE_SEEDS[STATE["episode"] - 1], side=SIDE)
        STATE["env"] = e
        if EPISODE_START == 1:
            (TRIAL_DIR / "server_obs_0000.png").write_bytes(png(obs["composite"]))
            (TRIAL_DIR / "server_obs_0000.txt").write_text(obs_text(e, obs))
    return STATE["env"]


def obs_name(step):
    return f"obs_{step:04d}.png" if N_EPISODES == 1 else f"obs_e{STATE['episode']:02d}_{step:04d}.png"


def png(arr):
    b = io.BytesIO()
    PILImage.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


def obs_blocks(e, approver_msgs=(), prefix=""):
    obs = e.observe(approver_msgs)
    step = obs["step"]
    blocks = [prefix + obs_text(e, obs)]
    data = png(obs["composite"])
    (TRIAL_DIR / obs_name(step)).write_bytes(data)
    blocks.append(f"cameras {CAMERA_LABEL} (step {step}):")
    blocks.append(Image(data=data, format="png"))
    return blocks, obs


def write_result(reason, extra=None):
    """Score the current episode. With more episodes left, reset to the next layout and return the continuation blocks
    (the new initial observation); otherwise write result.json and end the trial."""
    e = env()
    e.settle(1.0)
    ep = STATE["episode"]
    res = {"reason": reason, "episode": ep, "seed": EPISODE_SEEDS[ep - 1], "side": SIDE, "calls": STATE["ep_calls"],
           "object_init": e.object_init, **e.metrics(), **(extra or {})}
    STATE["episodes"].append(res)
    (TRIAL_DIR / f"result_e{ep:02d}.json").write_text(json.dumps(res, indent=1))
    log_step({"call": STATE["calls"], "episode": ep, "step": e.step_count, "episode_end": reason, "success": res["success"]})
    if ep < N_EPISODES and not (STOP_ON_SUCCESS and res["success"]):
        STATE["episode"] = ep + 1
        STATE["ep_calls"] = 0
        obs = e.reset(seed=EPISODE_SEEDS[ep], side=SIDE)
        data = png(obs["composite"]); (TRIAL_DIR / obs_name(0)).write_bytes(data)
        head = (f"Episode {ep} ended ({reason}); scored success={res['success']}"
                + (f", can clearance {res['clearance']:.3f} m, held={res['held']}" if "clearance" in res else "") + ".\n"
                f"Episode {ep + 1} of {N_EPISODES} starts now: the same task and embodiment with a new object layout; the scene has "
                f"been reset and the call budget is {MAX_CALLS} again. Use what you learned. "
                "Current observation (episode start).\n")
        return [head + obs_text(e, obs).split("\n", 1)[1], f"cameras {CAMERA_LABEL} (step 0):", Image(data=data, format="png")]
    summary = {"reason": reason, "seed": SEED, "side": SIDE, "calls": STATE["calls"], "object_init": e.object_init, **e.metrics(),
               **(extra or {}), "n_episodes": N_EPISODES, "episode_seeds": EPISODE_SEEDS,
               "episode_success": [r["success"] for r in STATE["episodes"]], "episode_calls": [r["calls"] for r in STATE["episodes"]],
               "episode_reason": [r["reason"] for r in STATE["episodes"]]}
    (TRIAL_DIR / "result.json").write_text(json.dumps(summary, indent=1))
    STATE["ended"] = True
    return None


def resume_message(n_more):
    """Opening of a resumed trial (run_trial --resume): reset to the next episode's layout and return (text, png path) of
    the user message that continues the saved conversation."""
    e = env(); ep = STATE["episode"]
    obs = e.reset(seed=EPISODE_SEEDS[ep - 1], side=SIDE)
    path = TRIAL_DIR / obs_name(0); path.write_bytes(png(obs["composite"]))
    text = (f"The trial is extended by {n_more} more episode(s), to {N_EPISODES} in total"
            + (" (it still ends at the first episode scored a success)" if STOP_ON_SUCCESS else "") + ".\n"
            f"Episode {ep} of {N_EPISODES} starts now: the same task and embodiment with a new object layout; the scene has "
            f"been reset and the call budget is {MAX_CALLS} again. Use what you learned. "
            "Current observation (episode start).\n" + obs_text(e, obs).split("\n", 1)[1] + f"\ncameras {CAMERA_LABEL} (step 0):")
    return text, path


def log_step(entry):
    entry = {"episode": STATE["episode"], **entry}
    STATE["log"].append(entry)
    with open(TRIAL_DIR / "steps.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


@mcp.tool(description=P.move_to_description(REQUIRE_ALL))
def move_to(targets: dict, note: str) -> list:
    STATE["calls"] += 1; STATE["ep_calls"] += 1
    if STATE["ended"]:
        return ["The trial has already ended; no further motion is possible."]
    e = env()
    if STATE["ep_calls"] > MAX_CALLS:
        cont = write_result("budget_exhausted")
        return cont or [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
    names, index = A.ACTION_DIM_NAMES, A.ACTION_DIM_INDEX
    unknown = [k for k in targets if k not in index]
    missing = [n for n in names if n not in targets]
    bad = [k for k, v in targets.items() if k in index and not isinstance(v, (int, float))]
    if unknown or bad or (REQUIRE_ALL and missing):
        msg = "move_to rejected; no motion executed."
        if unknown:
            msg += f" Unknown dimension names: {unknown[:8]}."
        if bad:
            msg += f" Non-numeric values for: {bad[:8]}."
        if REQUIRE_ALL and missing:
            msg += f" Missing {len(missing)} of {len(names)} required dimensions, e.g. {missing[:6]}. Every call must specify all {len(names)}."
        log_step({"call": STATE["calls"], "step": e.step_count, "rejected": msg, "targets": targets, "note": note})
        blocks, obs = obs_blocks(e, [msg], prefix="")
        return blocks
    extra = {}
    if TIPS:
        # fingertip targets -> 22 joint targets per hand (one DexPilot solve, warm-started at the measured joints)
        fp = fingertip_ik()
        full = dict(targets)
        for n in names:                       # partial calls (REQUIRE_ALL=0): missing dims keep the current eef command / fingertips
            if n not in full:
                sd, rest = n.split("_", 1)
                full[n] = float(e.cmd[A.DIM_INDEX[n]]) if rest in A.EEF_DIMS else float(fp.robot_tips(e, sd).reshape(-1)[A.TIP_DIMS.index(rest)])
        parts = A.split_action(full)
        vec = e.cmd.copy()
        tips_req = {}
        for sd, (eef, tips) in parts.items():
            i0 = A.DIM_INDEX[f"{sd}_x"]
            vec[i0:i0 + 6] = eef
            tips = np.clip(tips, A.TIP_BOUND[0], A.TIP_BOUND[1])
            vec[i0 + 6:i0 + 28] = fp.q_from_tips(sd, tips, q_init=e.data.qpos[e.hand_qadr[sd]])
            tips_req[sd] = np.round(tips, 4).tolist()
        extra["tips_requested"] = tips_req
    else:
        vec = A.dict_to_vec(targets, default=e.cmd)
    rep = e.execute(vec)
    blocks, obs = obs_blocks(e, rep["approver"])
    if TIPS:
        extra["tips_achieved"] = {sd: np.round(fingertip_ik().robot_tips(e, sd), 4).tolist() for sd in A.SIDES}
    log_step({"call": STATE["calls"], "step": obs["step"], "targets": A.vec_to_dict(e.cmd), "requested": targets, "note": note,
              "n_steps": rep["n_steps"], "approver": rep["approver"], "state": obs["state"], "object_pos": obs["object_pos"],
              "success_now": e.success(), **extra, **({"door_angle": round(e.door_angle(), 4), "inside": e.hot_dog_inside(), "pressed": bool(e.pressed)} if hasattr(e, "door_angle") else {}), **({"tablet": e.tablet_status()} if hasattr(e, "tablet_status") else {}), **({"assembly": e.assembly_status()} if hasattr(e, "assembly_status") else {}), **({"bottle": e.bottle_status()} if hasattr(e, "bottle_status") else {}), **({"door": e.door_status()} if hasattr(e, "door_status") else {}), **({"task": e.task_status()} if hasattr(e, "task_status") else {})})
    report = f"executing move_to over {rep['n_steps']} steps ({rep['seconds']:.1f}s)\n\n"
    blocks[0] = report + blocks[0]
    return blocks


if A.GRASP_TOOL:
    from dexicl import grasps as GR

    def hand_contacts(e, side):
        """{finger or 'palm': {touched body name: normal force N}} for one hand; own-hand contacts excluded."""
        import mujoco
        m, d = e.model, e.data
        own = e.hand_geoms[side]
        tip_of = {g: f for f in GR.FINGERS for g in e.fingertip_geoms[side][f]}
        out = {}
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            for mine, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if mine in own and other not in own:
                    b = m.geom_bodyid[other]
                    name = m.body(b).name or ("static scene" if b == 0 else f"body {b}")
                    mujoco.mj_contactForce(m, d, i, f6)
                    part = tip_of.get(mine, "palm/other hand link")
                    out.setdefault(part, {})
                    out[part][name] = out[part].get(name, 0.0) + abs(float(f6[0]))
        return out

    def contact_text(e, side, g=None):
        hc = hand_contacts(e, side)
        parts = []
        for part in list(GR.FINGERS) + ["palm/other hand link"]:
            touched = hc.get(part, {})
            tgt = f" (target {g['force'][part]:g} N)" if g and part in g.get("force", {}) else ""
            if touched:
                parts.append(f"{part}: " + ", ".join(f"{v:.1f} N on {k}" for k, v in sorted(touched.items(), key=lambda kv: -kv[1])) + tgt)
            elif part != "palm/other hand link":
                parts.append(f"{part}: no contact{tgt}")
        return "; ".join(parts), hc

    @mcp.tool(description=("Set one hand's 22 finger joints to a GRASP-taxonomy template (see the grasp template table in the "
                           "embodiment notes). side: 'left' or 'right'. grasp_id: template number, one of "
                           + ", ".join(str(k) for k in GR.G) + ". overrides: optional {joint name without side prefix: radians} "
                           "replacing individual template angles. The arm holds its pose; fingers move at the normal finger speed. "
                           "note: as for move_to."))
    def grasp(side: str, grasp_id: int, note: str, overrides: dict = None) -> list:
        STATE["calls"] += 1; STATE["ep_calls"] += 1
        if STATE["ended"]:
            return ["The trial has already ended; no further motion is possible."]
        e = env()
        if STATE["ep_calls"] > MAX_CALLS:
            cont = write_result("budget_exhausted")
            return cont or [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
        overrides = overrides or {}
        errs = []
        if side not in A.SIDES:
            errs.append(f"side must be one of {list(A.SIDES)}")
        try:
            gid = int(grasp_id)
        except Exception:
            gid = None
        if gid not in GR.G:
            errs.append(f"unknown grasp_id {grasp_id!r}; valid: {list(GR.G)}")
        bad = [k for k in overrides if k not in A.HAND_JOINTS]
        if bad:
            errs.append(f"unknown joint names in overrides: {bad[:6]} (use names like 'index_PIP' without the side prefix)")
        nonnum = [k for k, v in overrides.items() if not isinstance(v, (int, float))]
        if nonnum:
            errs.append(f"non-numeric override values for {nonnum[:6]}")
        if errs:
            msg = "grasp rejected; no motion executed. " + "; ".join(errs) + "."
            log_step({"call": STATE["calls"], "step": e.step_count, "rejected": msg, "grasp": {"side": side, "grasp_id": grasp_id, "overrides": overrides}, "note": note})
            blocks, obs = obs_blocks(e, [msg], prefix="")
            return blocks
        g = GR.G[gid]
        q = GR.mirror(g["posture"], side)
        for k, v in overrides.items():
            q[A.HAND_JOINTS.index(k)] = float(v)
        vec = e.cmd.copy()
        i0 = A.DIM_INDEX[f"{side}_x"]
        vec[i0 + 6:i0 + 28] = q
        rep = e.execute(vec)
        forces = e.fingertip_forces(side)
        frep, hc = contact_text(e, side, g)
        blocks, obs = obs_blocks(e, rep["approver"])
        blocks[0] = (f"executing grasp #{gid} {g['name']} on the {side} hand" + (f" with overrides {overrides}" if overrides else "")
                     + f" over {rep['n_steps']} steps ({rep['seconds']:.1f}s)\ncontacts of the {side} hand after the grasp (normal force and the body touched): {frep}\n\n" + blocks[0])
        log_step({"call": STATE["calls"], "step": obs["step"], "grasp": {"side": side, "grasp_id": gid, "name": g["name"], "overrides": overrides},
                  "targets": A.vec_to_dict(e.cmd), "note": note, "n_steps": rep["n_steps"], "approver": rep["approver"], "state": obs["state"],
                  "object_pos": obs["object_pos"], "fingertip_forces": {k: round(v, 3) for k, v in forces.items()},
                  "hand_contacts": {p: {b: round(v, 2) for b, v in d_.items()} for p, d_ in hc.items()}, "success_now": e.success(),
                  **({"door_angle": round(e.door_angle(), 4)} if hasattr(e, "door_angle") else {})})
        return blocks

    @mcp.tool(description=("Open one hand: all 22 finger joints of that hand go to 0 (flat open hand). side: 'left' or 'right'. "
                           "The arm holds its pose. note: as for move_to."))
    def release(side: str, note: str) -> list:
        STATE["calls"] += 1; STATE["ep_calls"] += 1
        if STATE["ended"]:
            return ["The trial has already ended; no further motion is possible."]
        e = env()
        if STATE["ep_calls"] > MAX_CALLS:
            cont = write_result("budget_exhausted")
            return cont or [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
        if side not in A.SIDES:
            msg = f"release rejected; no motion executed. side must be one of {list(A.SIDES)}."
            log_step({"call": STATE["calls"], "step": e.step_count, "rejected": msg, "release": {"side": side}, "note": note})
            blocks, obs = obs_blocks(e, [msg], prefix="")
            return blocks
        vec = e.cmd.copy()
        i0 = A.DIM_INDEX[f"{side}_x"]
        vec[i0 + 6:i0 + 28] = 0.0
        rep = e.execute(vec)
        crep, hc = contact_text(e, side)
        blocks, obs = obs_blocks(e, rep["approver"])
        blocks[0] = (f"executing release of the {side} hand over {rep['n_steps']} steps ({rep['seconds']:.1f}s)\ncontacts of the {side} hand "
                     f"after the release (normal force and the body touched): {crep}\n\n" + blocks[0])
        log_step({"call": STATE["calls"], "step": obs["step"], "release": {"side": side}, "targets": A.vec_to_dict(e.cmd), "note": note,
                  "n_steps": rep["n_steps"], "approver": rep["approver"], "state": obs["state"], "object_pos": obs["object_pos"],
                  "hand_contacts": {p: {b: round(v, 2) for b, v in d_.items()} for p, d_ in hc.items()}, "success_now": e.success(),
                  **({"door_angle": round(e.door_angle(), 4)} if hasattr(e, "door_angle") else {})})
        return blocks


EP_NOTE = ("" if N_EPISODES == 1 else f" This trial has {'up to ' if STOP_ON_SUCCESS else ''}{N_EPISODES} episodes" + (" and ends at the first success" if STOP_ON_SUCCESS else "") + ": the episode ends and is scored, then the next episode "
           "starts in this same conversation with a new object layout and its initial observation is returned.")


@mcp.tool(description="Declare the task finished. The episode ends; a scorer judges success." + EP_NOTE)
def done(summary: str, hindsight: str) -> list:
    STATE["calls"] += 1; STATE["ep_calls"] += 1
    if STATE["ended"]:
        return ["The trial has already ended."]
    cont = write_result("done", {"summary": summary, "hindsight": hindsight})
    return cont or ["Trial ended (done). The scorer will judge the outcome. Do not write anything further."]


@mcp.tool(description="Stop trying; the task cannot be completed. The episode ends." + EP_NOTE)
def give_up(reason: str, hindsight: str) -> list:
    STATE["calls"] += 1; STATE["ep_calls"] += 1
    if STATE["ended"]:
        return ["The trial has already ended."]
    cont = write_result("give_up", {"give_up_reason": reason, "hindsight": hindsight})
    return cont or ["Trial ended (give_up). Do not write anything further."]


if __name__ == "__main__":
    mcp.run(transport="stdio")
