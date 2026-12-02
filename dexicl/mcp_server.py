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
# Multi-episode trials: after done / give_up / an exhausted episode budget the scene resets to the next layout and the new
# initial observation is returned in the same conversation, so later episodes can build on what the earlier ones showed.
EPISODE_SEEDS = [int(x) for x in os.environ.get("DEXICL_EPISODE_SEEDS", str(SEED)).split(",") if x.strip()]
N_EPISODES = len(EPISODE_SEEDS)
STOP_ON_SUCCESS = os.environ.get("DEXICL_STOP_ON_SUCCESS", "0") == "1"   # end the trial at the first successful episode
EPISODE_START = int(os.environ.get("DEXICL_EPISODE_START", "1"))   # > 1: a resumed trial (run_trial --resume) continuing here

mcp = FastMCP("sim")
STATE = {"env": None, "calls": 0, "ended": False, "log": [], "finger_prior": None,
         "episode": EPISODE_START, "ep_calls": 0, "episodes": []}        # calls = total; ep_calls = within the current episode
if EPISODE_START > 1:      # resumed trial: the earlier episodes' results and call count come from the trial directory
    STATE["episodes"] = [json.loads((TRIAL_DIR / f"result_e{i:02d}.json").read_text()) for i in range(1, EPISODE_START)]
    STATE["calls"] = sum(r["calls"] for r in STATE["episodes"])
TIPS = A.FINGER_SPACE == "tips"          # agent commands fingertip positions; DexPilot (dexicl.prior) solves the joints


def finger_prior():
    if STATE["finger_prior"] is None:
        from dexicl import prior as PR
        STATE["finger_prior"] = PR.FingerPrior(env())
    return STATE["finger_prior"]


def obs_text(e, obs):
    """Observation text; in fingertip mode the measured fingertip positions of both hands are appended."""
    if not TIPS:
        return obs["text"]
    from dexicl.prior import tips_text
    return obs["text"] + "\n" + tips_text(finger_prior(), e)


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
        STATE["reflect_pending"] = P.REFLECT and PRIOR_PORT is not None and not res["success"]
        head = (f"Episode {ep} ended ({reason}); scored success={res['success']}"
                + (f", can clearance {res['clearance']:.3f} m, held={res['held']}" if "clearance" in res else "") + ".\n"
                f"Episode {ep + 1} of {N_EPISODES} starts now: the same task and embodiment with a new object layout; the scene has "
                f"been reset and the call budget is {MAX_CALLS} again. Use what you learned. "
                + (reflect_head(ep) if STATE["reflect_pending"] else "")
                + "Current observation (episode start).\n")
        return [head + obs_text(e, obs).split("\n", 1)[1], f"cameras {CAMERA_LABEL} (step 0):", Image(data=data, format="png")]
    summary = {"reason": reason, "seed": SEED, "side": SIDE, "calls": STATE["calls"], "object_init": e.object_init, **e.metrics(),
               **(extra or {}), "n_episodes": N_EPISODES, "episode_seeds": EPISODE_SEEDS,
               "episode_success": [r["success"] for r in STATE["episodes"]], "episode_calls": [r["calls"] for r in STATE["episodes"]],
               "episode_reason": [r["reason"] for r in STATE["episodes"]]}
    (TRIAL_DIR / "result.json").write_text(json.dumps(summary, indent=1))
    STATE["ended"] = True
    return None


def reflect_head(ep):
    return (f"Episode {ep} failed, so first call analyze_failure: say what went wrong and why, and search for how to do the "
            "part that failed; moves are rejected until you have. ")


def resume_message(n_more):
    """Opening of a resumed trial (run_trial --resume): reset to the next episode's layout and return (text, png path) of
    the user message that continues the saved conversation."""
    e = env(); ep = STATE["episode"]
    obs = e.reset(seed=EPISODE_SEEDS[ep - 1], side=SIDE)
    path = TRIAL_DIR / obs_name(0); path.write_bytes(png(obs["composite"]))
    last = STATE["episodes"][-1]
    STATE["reflect_pending"] = P.REFLECT and PRIOR_PORT is not None and not last["success"]
    text = (f"The trial is extended by {n_more} more episode(s), to {N_EPISODES} in total"
            + (" (it still ends at the first episode scored a success)" if STOP_ON_SUCCESS else "") + ".\n"
            f"Episode {ep} of {N_EPISODES} starts now: the same task and embodiment with a new object layout; the scene has "
            f"been reset and the call budget is {MAX_CALLS} again. Use what you learned. "
            + (reflect_head(ep - 1) if STATE["reflect_pending"] else "")
            + "Current observation (episode start).\n" + obs_text(e, obs).split("\n", 1)[1] + f"\ncameras {CAMERA_LABEL} (step 0):")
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
    if STATE.get("reflect_pending"):
        msg = (f"move_to rejected; no motion executed. Episode {STATE['episode'] - 1} failed: call analyze_failure(what_happened, "
               "cause, instruction) before the first move of this episode.")
        log_step({"call": STATE["calls"], "step": e.step_count, "rejected": msg, "targets": targets, "note": note})
        blocks, obs = obs_blocks(e, [msg], prefix="")
        return blocks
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
        fp = finger_prior()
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
        extra["tips_achieved"] = {sd: np.round(finger_prior().robot_tips(e, sd), 4).tolist() for sd in A.SIDES}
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


PRIOR_PORT = os.environ.get("DEXICL_PRIOR_PORT")   # set by run_trial --prior-port: VITRA-1M hand-prior tools (dexicl.prior)
if PRIOR_PORT:
    from dexicl import prior as PR
    STATE.update({"prior_client": None, "finger_prior": None, "priors": {}})
    if EPISODE_START > 1 and (TRIAL_DIR / "steps.jsonl").exists():   # resumed: keep clip ids (P1, P2, ...) unique across the resume
        for line in open(TRIAL_DIR / "steps.jsonl"):
            for h in json.loads(line).get("hits") or []:
                if h.get("id"):
                    STATE["priors"][h["id"]] = h

    def prior_client():
        if STATE["prior_client"] is None:
            STATE["prior_client"] = PR.PriorClient(PRIOR_PORT, os.environ.get("DEXICL_PRIOR_AUTHKEY", "vitra-prior"))
        return STATE["prior_client"]

    def prior():
        return prior_client(), finger_prior()     # the legacy replay tools need the MuJoCo finger retargeting too

    # DEXICL_EXPERIENCE_TOOLS (dexicl.prompts): "video" registers retrieve_past_experience only; "legacy" registers the
    # four older tools below. The legacy functions stay importable either way, just unregistered.
    EXPERIENCE_TOOLS = P.EXPERIENCE_TOOLS
    legacy_tool = mcp.tool if EXPERIENCE_TOOLS == "legacy" else (lambda **kw: (lambda fn: fn))
    EXP_FRAMES, EXP_COLS, EXP_LONG_SIDE = 8, 4, 320     # frames per clip, tiles per row, px per tile (long side)
    EXP_K = P.EXPERIENCE_K                               # clips per call (DEXICL_EXPERIENCE_K); the agent cannot change it

    if EXPERIENCE_TOOLS == "video":
        @mcp.tool(description=P.RETRIEVE_PAST_EXPERIENCE_DESCRIPTION)
        def retrieve_past_experience(instruction: str) -> list:
            """The best-matching human clips: one caption line + one contact-sheet image per clip. DEXICL_EXPERIENCE_VIEW=raw
            gives the raw video frames only; =annotated (default) crops them to the hands, draws the reconstructed hands and adds
            per-hand motion numbers (tools/vitra1m/annotate.py). The search is never filtered by hand and always returns EXP_K
            clips, so the agent cannot narrow what it sees; which hand each person used is stated in the caption and visible in
            the frames, and the agent is asked to choose its arm from that. The exact JPEGs the agent received are saved as
            exp_<id>_<episode>.jpg."""
            STATE["calls"] += 1; STATE["ep_calls"] += 1
            if STATE["ended"]:
                return ["The trial has already ended."]
            if STATE["ep_calls"] > MAX_CALLS:
                cont = write_result("budget_exhausted")
                return cont or [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
            return experience_blocks(instruction)

        def experience_blocks(instruction, tool="retrieve_past_experience", extra_log=None):
            """Search + contact sheets for one retrieval; logged as one step with the tool name and any extra fields."""
            client = prior_client()        # video retrieval needs only the search client (works for DexSuite tasks too)
            annotated = P.EXPERIENCE_VIEW == "annotated"
            t0 = time.perf_counter()
            try:                                         # search + all sheets in one round trip, rendered in parallel server-side
                r_all = client.experience(instruction, k=EXP_K, n=EXP_FRAMES, long_side=EXP_LONG_SIDE, cols=EXP_COLS, annotate=annotated)
            except Exception as ex:
                return [f"{tool} failed: {type(ex).__name__}: {ex}"]
            latency = round(time.perf_counter() - t0, 3)
            hits, sheets = r_all["hits"], r_all["sheets"]
            if not hits:
                log_step({"call": STATE["calls"], "step": env().step_count, "tool": tool, "retrieve": instruction, "k": EXP_K, "hits": [], **(extra_log or {})})
                return ["No matching past experience found."]
            n_left = sum(h["hand"] == "left" for h in hits); n_right = len(hits) - n_left
            blocks = [f"Past human experience matching \"{instruction}\": {len(hits)} clip(s), most relevant first; {n_right} with the right "
                      f"hand and {n_left} with the left hand (the search is not filtered by hand). Each image shows {EXP_FRAMES} frames of "
                      f"that clip's egocentric video from its start to its end (left to right, top row then bottom row)."
                      + (" " + P.EXPERIENCE_LEGEND if annotated else "")]
            ids = []
            for h, r in zip(hits, sheets):
                pid = f"P{len(STATE['priors']) + 1}"
                STATE["priors"][pid] = h
                seen = any(q["episode"] == h["episode"] and q["hand"] == h["hand"] for q in list(STATE["priors"].values())[:-1])
                rec = {"id": pid, "episode": h["episode"], "hand": h["hand"], "score": round(float(h.get("score", 0.0)), 3), "text": h["text"],
                       "duration_s": h.get("duration_s"), "n_frames": h.get("n_frames"), "sheet": None, "seen_before": seen}
                blocks.append(f"{pid}: \"{h['text']}\" ({h['hand']} hand, {h.get('duration_s')} s)"
                              + "".join(f"\n   {line}" for line in r.get("lines", [])))
                if "error" in r:
                    blocks.append(f"   (video frames unavailable: {r['error']})")
                else:
                    name = f"exp_{pid}_{h['episode']}.jpg"
                    (TRIAL_DIR / name).write_bytes(r["jpeg"])
                    rec.update({"sheet": name, "frames": r["frames"], "sheet_size": r.get("size"), "overlay": r.get("overlay"),
                                "lines": r.get("lines"), "crop": r.get("crop")})
                    blocks.append(Image(data=r["jpeg"], format="jpeg"))
                ids.append(rec)
            log_step({"call": STATE["calls"], "step": env().step_count, "tool": tool, "retrieve": instruction, "k": EXP_K,
                      "view": P.EXPERIENCE_VIEW, "latency_s": latency, "server_timing_s": r_all.get("timing_s"), "hits": ids, **(extra_log or {})})
            return blocks

        if P.REFLECT:
            @mcp.tool(description=P.ANALYZE_FAILURE_DESCRIPTION)
            def analyze_failure(what_happened: str, cause: str, instruction: str) -> list:
                """Reflection after a failed episode (DEXICL_REFLECT): records the agent's failure analysis and runs a retrieval
                with its failure-specific query; unblocks move_to for the new episode."""
                STATE["calls"] += 1; STATE["ep_calls"] += 1
                if STATE["ended"]:
                    return ["The trial has already ended."]
                if STATE["ep_calls"] > MAX_CALLS:
                    cont = write_result("budget_exhausted")
                    return cont or [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
                first = bool(STATE.get("reflect_pending"))
                STATE["reflect_pending"] = False
                return experience_blocks(instruction, tool="analyze_failure",
                                         extra_log={"analysis": {"what_happened": what_happened, "cause": cause}, "required": first})

    @legacy_tool(description=P.RETRIEVE_PRIOR_DESCRIPTION)
    def retrieve_hand_prior(instruction: str, hand: str = "", k: int = 5) -> str:
        STATE["calls"] += 1; STATE["ep_calls"] += 1
        if STATE["ended"]:
            return "The trial has already ended."
        if STATE["ep_calls"] > MAX_CALLS:
            cont = write_result("budget_exhausted")
            return cont[0] if cont else f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."
        hand = hand or (SIDE if SIDE in A.SIDES else "")
        client, fp = prior()
        try:
            hits = client.search(instruction, hand=hand or None, k=int(k))
        except Exception as ex:
            return f"retrieve_hand_prior failed: {type(ex).__name__}: {ex}"
        lines, ids = [], []
        side = SIDE if SIDE in A.SIDES else (hand if hand in A.SIDES else "right")
        for h in hits:
            pid = f"P{len(STATE['priors']) + 1}"
            STATE["priors"][pid] = h
            kf = None
            if TIPS:   # robot-equivalent fingertip keyframes of the episode, in the frame the agent observes and commands
                f = client.get(h["episode"], h["hand"])
                kf = fp.tips_keyframes(side, f["joints"], f["kept"], f["fps"], human_hand=h["hand"], segment="all")
                h["tips_keyframes"] = np.round(kf, 4).tolist()
            ids.append({"id": pid, "episode": h["episode"], "hand": h["hand"], "score": round(h["score"], 3), "text": h["text"],
                        "duration_s": h.get("duration_s"), "n_frames": h.get("n_frames"), "tip_aperture_cm": h.get("tip_aperture_cm"),
                        **({"tips_keyframes": h["tips_keyframes"]} if kf is not None else {})})
            lines.append(PR.describe_hit(pid, h, kf))
        log_step({"call": STATE["calls"], "step": env().step_count, "retrieve": instruction, "hand": hand, "hits": ids})
        if not lines:
            return "No matching human hand episode found."
        return ("Human hand episodes matching the instruction (egocentric video, reconstructed 3D hand; finger motion only, "
                "replayable with replay_fingers" + ("; fingertip positions are in the same wrist frame and metres as "
                "state[<side>_fingertips_m] and your move_to fingertip targets" if TIPS else "") + "):\n" + "\n".join(lines))

    @legacy_tool(description=P.INSPECT_EXPERIENCE_DESCRIPTION)
    def inspect_experience(prior_id: str, what: str = "trajectory"):
        STATE["calls"] += 1; STATE["ep_calls"] += 1
        if STATE["ended"]:
            return "The trial has already ended."
        if STATE["ep_calls"] > MAX_CALLS:
            cont = write_result("budget_exhausted")
            return cont[0] if cont else f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."
        h = STATE["priors"].get(prior_id)
        if h is None:
            return f"inspect_experience rejected: unknown id {prior_id!r}; call retrieve_hand_prior first."
        if what not in ("trajectory", "neighbors", "video", "hand_motion"):
            return "inspect_experience rejected: `what` must be 'trajectory', 'hand_motion', 'neighbors' or 'video'."
        client, fp = prior()
        side = SIDE if SIDE in A.SIDES else (h["hand"] if h["hand"] in A.SIDES else "right")
        if what == "video":
            try:
                r = client.sheet(h["row"], n=6)
            except Exception as ex:
                return f"inspect_experience failed: {type(ex).__name__}: {ex}"
            if "error" in r:
                return f"inspect_experience: {r['error']}"
            (TRIAL_DIR / f"clip_{prior_id}_{h['episode']}.jpg").write_bytes(r["jpeg"])
            log_step({"call": STATE["calls"], "step": env().step_count, "inspect": prior_id, "what": what, "frames": r["frames"]})
            return [f"{prior_id} \"{h['text']}\" ({h['hand']} hand, {h['duration_s']} s): six frames of the human's egocentric video, left to right, "
                    f"top row then bottom row, from the start to the end of the clip" + (" (reconstructed hand drawn on top)" if r.get("overlay") else "") + ":",
                    Image(data=r["jpeg"], format="jpeg")]
        if what == "hand_motion":
            f = client.get(h["episode"], h["hand"])
            dR, dt = fp.hand_motion(side, f["wrist_R"], f["wrist_t"], f["kept"], f["fps"], human_hand=h["hand"], joints=f["joints"])
            summary, lines = PR.describe_motion(dR, dt, fp.control_dt)
            log_step({"call": STATE["calls"], "step": env().step_count, "inspect": prior_id, "what": what})
            return (f"{prior_id} \"{h['text']}\" ({h['hand']} hand, {h['duration_s']} s): how the human's wrist moved during the clip, relative to "
                    f"where it was at the start, expressed in the robot hand's own frame (one line per 0.1 s). {summary}\n" + "\n".join(lines)
                    + "\nreplay_hand(prior_id, note, hand, speed, segment, translation_scale) makes the robot hand follow this wrist motion together with the clip's finger motion, starting from where the hand is now.")
        if what == "trajectory":
            f = client.get(h["episode"], h["hand"])
            tips, gap = fp.tips_trajectory(side, f["joints"], f["kept"], f["fps"], human_hand=h["hand"])
            lines = [f"{prior_id} \"{h['text']}\" ({h['hand']} hand, {h['duration_s']} s): fingertip trajectory mapped to this robot hand, "
                     f"one line per 0.1 s control step (same frame and units as state[<side>_fingertips_m]):"]
            for i, (tp, g) in enumerate(zip(tips, gap)):
                lines.append(f"  t={i * fp.control_dt:.1f}s gap={g:.1f}cm " + PR.fmt_tips(tp))
            log_step({"call": STATE["calls"], "step": env().step_count, "inspect": prior_id, "what": what})
            return "\n".join(lines)
        hits = client.neighbors(h["row"], h["hand"], n=2)
        lines, ids = [], []
        for nb in hits:
            pid = f"P{len(STATE['priors']) + 1}"
            STATE["priors"][pid] = nb
            kf = None
            if TIPS:
                f = client.get(nb["episode"], nb["hand"])
                kf = fp.tips_keyframes(side, f["joints"], f["kept"], f["fps"], human_hand=nb["hand"], segment="all")
                nb["tips_keyframes"] = np.round(kf, 4).tolist()
            ids.append({"id": pid, "episode": nb["episode"], "hand": nb["hand"], "score": 0.0, "text": nb["text"], "offset": nb.get("offset"),
                        "duration_s": nb.get("duration_s"), "n_frames": nb.get("n_frames"), "tip_aperture_cm": nb.get("tip_aperture_cm"),
                        **({"tips_keyframes": nb["tips_keyframes"]} if kf is not None else {})})
            tag = f"{abs(nb['offset'])} clip{'s' if abs(nb['offset']) > 1 else ''} {'before' if nb['offset'] < 0 else 'after'} {prior_id}"
            lines.append(f"[{tag}] " + PR.describe_hit(pid, nb, kf))
        log_step({"call": STATE["calls"], "step": env().step_count, "inspect": prior_id, "what": what, "hits": ids})
        if not lines:
            return f"No other clips of the same video around {prior_id}."
        return f"Clips of the same video around {prior_id} (in time order; the ids are usable with inspect_experience / replay_fingers):\n" + "\n".join(lines)

    @legacy_tool(description=P.REPLAY_HAND_DESCRIPTION)
    def replay_hand(prior_id: str, note: str, hand: str = "", speed: float = 1.0, segment: str = "all", translation_scale: float = 1.0) -> list:
        STATE["calls"] += 1; STATE["ep_calls"] += 1
        if STATE["ended"]:
            return ["The trial has already ended; no further motion is possible."]
        e = env()
        if STATE["ep_calls"] > MAX_CALLS:
            cont = write_result("budget_exhausted")
            return cont or [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
        side = hand or SIDE
        h = STATE["priors"].get(prior_id)
        msg = None
        if h is None:
            msg = f"replay_hand rejected: unknown prior id {prior_id!r}; call retrieve_hand_prior first."
        elif side not in A.SIDES:
            msg = "replay_hand rejected: `hand` must be 'left' or 'right'."
        elif segment not in PR.SEGMENTS:
            msg = f"replay_hand rejected: segment must be one of {PR.SEGMENTS}."
        elif not (0.1 <= float(speed) <= 4.0) or not (0.0 <= float(translation_scale) <= 2.0):
            msg = "replay_hand rejected: speed must be in [0.1, 4] and translation_scale in [0, 2]."
        if msg:
            log_step({"call": STATE["calls"], "step": e.step_count, "rejected": msg, "prior_id": prior_id, "note": note})
            blocks, obs = obs_blocks(e, [msg])
            return blocks
        client, fp = prior()
        f = client.get(h["episode"], h["hand"])
        q = fp.sequence(side, f["joints"], f["kept"], f["fps"], human_hand=h["hand"], speed=float(speed), segment=segment)
        dR, dt = fp.hand_motion(side, f["wrist_R"], f["wrist_t"], f["kept"], f["fps"], human_hand=h["hand"], speed=float(speed), segment=segment, joints=f["joints"])
        T = min(len(q), len(dR)); q, dR, dt = q[:T], dR[:T], dt[:T]
        eef = PR.hand_pose_targets(e, side, dR, dt, float(translation_scale))
        n = PR.replay_dense(e, side, q, eef=eef)
        blocks, obs = obs_blocks(e, [])
        log_step({"call": STATE["calls"], "step": obs["step"],
                  "prior_replay": {"id": prior_id, "episode": h["episode"], "human_hand": h["hand"], "side": side, "speed": float(speed), "segment": segment,
                                   "kind": "hand", "translation_scale": float(translation_scale), "q": np.round(q, 4).tolist(), "eef": np.round(eef, 4).tolist()},
                  "targets": A.vec_to_dict(e.cmd), "note": note, "n_steps": n, "state": obs["state"], "object_pos": obs["object_pos"],
                  "success_now": e.success(), **({"door_angle": round(e.door_angle(), 4), "inside": e.hot_dog_inside(), "pressed": bool(e.pressed)} if hasattr(e, "door_angle") else {}), **({"tablet": e.tablet_status()} if hasattr(e, "tablet_status") else {}), **({"assembly": e.assembly_status()} if hasattr(e, "assembly_status") else {}), **({"bottle": e.bottle_status()} if hasattr(e, "bottle_status") else {}), **({"door": e.door_status()} if hasattr(e, "door_status") else {}), **({"task": e.task_status()} if hasattr(e, "task_status") else {})})
        moved = np.linalg.norm(dt[-1]) * float(translation_scale) * 100
        report = (f"replayed human hand prior {prior_id} (\"{h['text']}\", segment={segment}, speed={speed}): wrist AND fingers, {T} frames over {n} control steps "
                  f"({n * fp.control_dt:.1f}s); the wrist followed the human's relative motion ({moved:.1f} cm of travel) from where it was, the fingers now hold the final posture\n\n")
        blocks[0] = report + blocks[0]
        return blocks

    @legacy_tool(description=P.REPLAY_FINGERS_DESCRIPTION)
    def replay_fingers(prior_id: str, note: str, hand: str = "", speed: float = 1.0, segment: str = "all") -> list:
        STATE["calls"] += 1; STATE["ep_calls"] += 1
        if STATE["ended"]:
            return ["The trial has already ended; no further motion is possible."]
        e = env()
        if STATE["ep_calls"] > MAX_CALLS:
            cont = write_result("budget_exhausted")
            return cont or [f"LLM call budget of {MAX_CALLS} exhausted; the trial has ended and is being scored."]
        side = hand or SIDE
        h = STATE["priors"].get(prior_id)
        msg = None
        if h is None:
            msg = f"replay_fingers rejected: unknown prior id {prior_id!r}; call retrieve_hand_prior first."
        elif side not in A.SIDES:
            msg = "replay_fingers rejected: `hand` must be 'left' or 'right'."
        elif segment not in PR.SEGMENTS:
            msg = f"replay_fingers rejected: segment must be one of {PR.SEGMENTS}."
        elif not (0.1 <= float(speed) <= 4.0):
            msg = "replay_fingers rejected: speed must be in [0.1, 4]."
        if msg:
            log_step({"call": STATE["calls"], "step": e.step_count, "rejected": msg, "prior_id": prior_id, "note": note})
            blocks, obs = obs_blocks(e, [msg])
            return blocks
        client, fp = prior()
        f = client.get(h["episode"], h["hand"])
        q = fp.sequence(side, f["joints"], f["kept"], f["fps"], human_hand=h["hand"], speed=float(speed), segment=segment)
        n = PR.replay_dense(e, side, q)
        blocks, obs = obs_blocks(e, [])
        log_step({"call": STATE["calls"], "step": obs["step"],
                  "prior_replay": {"id": prior_id, "episode": h["episode"], "human_hand": h["hand"], "side": side, "speed": float(speed),
                                   "segment": segment, "q": np.round(q, 4).tolist()},
                  "targets": A.vec_to_dict(e.cmd), "note": note, "n_steps": n, "state": obs["state"], "object_pos": obs["object_pos"],
                  "success_now": e.success(), **({"door_angle": round(e.door_angle(), 4), "inside": e.hot_dog_inside(), "pressed": bool(e.pressed)} if hasattr(e, "door_angle") else {}), **({"tablet": e.tablet_status()} if hasattr(e, "tablet_status") else {}), **({"assembly": e.assembly_status()} if hasattr(e, "assembly_status") else {}), **({"bottle": e.bottle_status()} if hasattr(e, "bottle_status") else {}), **({"door": e.door_status()} if hasattr(e, "door_status") else {}), **({"task": e.task_status()} if hasattr(e, "task_status") else {})})
        report = (f"replayed human hand prior {prior_id} (\"{h['text']}\", segment={segment}, speed={speed}) on the {side} hand: "
                  f"{len(q)} finger frames over {n} control steps ({n * fp.control_dt:.1f}s); the fingers now hold the final posture, "
                  "the wrist did not move\n\n")
        blocks[0] = report + blocks[0]
        return blocks


if __name__ == "__main__":
    mcp.run(transport="stdio")
