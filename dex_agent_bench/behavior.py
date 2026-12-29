"""What an agent did in a run, computed from its logs alone (no model involved): dex_agent_bench.dashboard attaches this to every
run as `behavior`, next to the optional written `analysis` (analysis.json in the run folder).

    behavior(turns, steps, trial) -> dict

turns: the transcript of dex_agent_bench.dashboard.transcript (commands carry t0/t1 wall-clock stamps and, when they moved the robot,
`robot`). steps: the lines of the run's steps.jsonl (one per robot command: simulated time, the joint targets sent, whether
it came from a Cartesian call, fingertip forces, the task score after it). Works for grippers and hands; anything a log
does not carry is simply left out.
"""
import re

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Client calls looked for in the code the agent ran: label -> pattern.
API = {
    "observe": r"\.observe\(", "move_cartesian": r"\.move_cartesian\(", "command (joint targets)": r"\.command\(",
    "ik": r"\.ik\(", "fk": r"\.fk\(", "tips_to_joints": r"\.tips_to_joints\(", "joints_to_tips": r"\.joints_to_tips\(",
    "unproject (pixel + depth to 3-D)": r"\bunproject\(", "project": r"\bproject\(", "pixel_ray": r"\bpixel_ray\(",
    "set fingertip force": r"\.(?:set_)?(?:fingertip_)?force\w*\(|force_targets?\s*=", "budget": r"\.budget\b",
    "done / give_up": r"\.(?:done|give_up)\(",
}
# What of the observation the code reads: label -> pattern.
OBS = {
    "camera image pixels": r"\.images\[|images\[['\"]", "depth image": r"depth\s*=\s*True|\.depth\[",
    "saved camera images": r"\.save\(", "requested images with a motion": r"images\s*=\s*True",
    "enlarged or cropped an image": r"\.(?:resize|crop)\(", "colour mask on pixels": r"im\[:,\s*:,\s*\d\]\s*[<>]",
    "tool point pose": r"_tcp['\"]", "fingertip positions": r"_fingertips['\"]",
    "fingertip force": r"fingertip_force", "joint angles": r"_(?:arm|hand)(?:_target)?['\"]\]",
    "printed the whole observation": r"print\(o\)|print\(r\.observe\(\)\)", "camera poses": r"camera_poses",
}


def _parts(cmd, prev, layout):
    """Which parts a joint-target command moved, against the previous command (tolerance 2 mrad)."""
    if isinstance(cmd, dict):          # MuJoCo runs log the targets per part: {"left_arm": [...], "left_hand": [...]}
        prev = prev if isinstance(prev, dict) else {}
        return [k.replace("_", " ") for k, v in cmd.items() if isinstance(v, list) and k in prev and len(prev[k]) == len(v)
                and any(abs(x - y) > 2e-3 for x, y in zip(v, prev[k]))]
    if prev is None or isinstance(prev, dict) or len(prev) != len(cmd):
        return []
    return [name for name, (a, b) in layout.items() if any(abs(x - y) > 2e-3 for x, y in zip(cmd[a:b], prev[a:b]))]


def _layout(n):
    if n == 56:      # two arms with five-fingered hands: 6 + 22 per side
        return {"left arm": (0, 6), "left hand": (6, 28), "right arm": (28, 34), "right hand": (34, 56)}
    if n == 14:      # two arms with grippers: 6 + 1 per side
        return {"left arm": (0, 6), "left gripper": (6, 7), "right arm": (7, 13), "right gripper": (13, 14)}
    return {}


def behavior(turns, steps):
    moves_log = [s for s in steps if "cmd" in s]
    out: dict = {"version": 1}
    # --- the robot commands, one per logged motion ---
    moves, prev, layout = [], None, _layout(len(moves_log[0]["cmd"])) if moves_log and isinstance(moves_log[0]["cmd"], list) else {}
    turn_of = {}
    for i, t in enumerate(turns):
        r = t.get("robot") if t.get("kind") == "command" else None
        if r and t.get("t0") and t.get("t1"):
            for s in moves_log:
                if t["t0"] - 0.5 <= s.get("ts", -1) <= t["t1"] + 0.5:
                    turn_of[id(s)] = i
    for s in moves_log:
        cart = s.get("cartesian")
        if cart is not None and not isinstance(cart, dict):     # MuJoCo runs log [waypoint, of n] for a Cartesian move
            cart = {} if cart else None
        parts = _parts(s["cmd"], prev, layout)
        prev = s["cmd"]
        peak = (s.get("touch") or {}).get("peak_N") or {}
        m = {"sim0": round(s["t"] - s.get("duration", 0), 2), "sim1": round(s["t"], 2), "episode": s.get("episode", 1),
             "mode": "cartesian" if cart is not None else "joint", "side": (cart or {}).get("side"), "target": (cart or {}).get("pos"),
             "parts": parts, "score": s.get("score"), "turn": turn_of.get(id(s)),
             "force_control": bool(s.get("force_targets")), "stopped": s.get("stopped") or None, "note": s.get("note") or None,
             "peak_N": {sd: [round(x, 2) for x in v] for sd, v in peak.items()} if peak else None}
        if "v0" in s:
            m["v0"], m["v1"] = s["v0"], s["v1"]
        moves.append(m)
    out["moves"] = moves
    # --- fingertip force over simulated time (peak over the five tips, per side, at up to ~400 points) ---
    ticks = []
    for s in moves_log:
        per = (s.get("touch") or {}).get("per_tick_N") or []
        t0, n = s["t"] - s.get("duration", 0), len(per)
        for k, row in enumerate(per):
            ticks.append((t0 + (k + 1) * s.get("duration", 0) / n, row))
    if ticks:
        stride = max(1, len(ticks) // 400)
        half = len(ticks[0][1]) // 2
        tr = []
        for k in range(0, len(ticks), stride):
            chunk = ticks[k:k + stride]
            tr.append([round(chunk[-1][0], 2), round(max(max(r[:half]) for _, r in chunk), 2), round(max(max(r[half:]) for _, r in chunk), 2)])
        out["force_trace"] = {"columns": ["sim_s", "left_max_N", "right_max_N"], "rows": tr}
    # --- when the task score changed ---
    sc, last = [], None
    for m in moves:
        if m["score"] is not None and m["score"] != last:
            sc.append({"sim": m["sim1"], "score": m["score"], "turn": m["turn"], "v": m.get("v1")}); last = m["score"]
    out["score_steps"] = sc
    # --- totals ---
    n = len(moves)
    cart = [m for m in moves if m["mode"] == "cartesian"]
    joint = [m for m in moves if m["mode"] == "joint"]
    sim = sum(m["sim1"] - m["sim0"] for m in moves)
    by_side = {}
    for m in moves:
        sides = {m["side"]} if m["side"] else {p.split()[0] for p in m["parts"]}
        for sd in sides:
            by_side[sd] = round(by_side.get(sd, 0) + m["sim1"] - m["sim0"], 2)
    joint_parts = {}
    for m in joint:
        key = " + ".join(sorted({p.split()[1] for p in m["parts"]})) or "no change"
        joint_parts[key] = joint_parts.get(key, 0) + 1
    hand_with_cart = sum(1 for m in cart if any(p.endswith(("hand", "gripper")) for p in m["parts"]))
    durs = sorted(m["sim1"] - m["sim0"] for m in moves)
    peaks = [x for m in moves for v in (m["peak_N"] or {}).values() for x in v]
    out["control"] = {"motions": n, "cartesian": len(cart), "joint": len(joint), "joint_parts": joint_parts,
                      "cartesian_with_hand_change": hand_with_cart, "force_control_motions": sum(m["force_control"] for m in moves),
                      "sim_s": round(sim, 2), "sim_s_by_side": by_side, "median_motion_s": round(durs[len(durs) // 2], 2) if durs else None,
                      "longest_motion_s": round(durs[-1], 2) if durs else None, "stopped_early": sum(1 for m in moves if m["stopped"]),
                      "peak_force_N": round(max(peaks), 1) if peaks else None,
                      "motions_with_contact": sum(1 for m in moves if any(x > 0.2 for v in (m["peak_N"] or {}).values() for x in v))}
    # --- what the code called and read ---
    cmds = [t for t in turns if t.get("kind") == "command"]
    api, obs = {}, {}
    for t in cmds:
        code = t.get("command") or ""
        for k, pat in API.items():
            c = len(re.findall(pat, code))
            if c:
                api[k] = api.get(k, 0) + c
        for k, pat in OBS.items():
            if re.search(pat, code):
                obs[k] = obs.get(k, 0) + 1
    out["api_calls"] = dict(sorted(api.items(), key=lambda kv: -kv[1]))
    out["observation_use"] = dict(sorted(obs.items(), key=lambda kv: -kv[1]))
    # --- how the commands split, and where the wall-clock time went ---
    kinds = {"moved the robot": 0, "looked or computed only": 0, "failed (non-zero exit)": 0}
    for t in cmds:
        if t.get("exit") not in (0, None):
            kinds["failed (non-zero exit)"] += 1
        elif (t.get("robot") or {}).get("n"):
            kinds["moved the robot"] += 1
        else:
            kinds["looked or computed only"] += 1
    out["commands"] = {"total": len(cmds), **kinds, "messages": sum(1 for t in turns if t.get("kind") == "message")}
    stamped = [t for t in cmds if t.get("t0") and t.get("t1")]
    if len(stamped) > 1:
        running = sum(t["t1"] - t["t0"] for t in stamped)
        span = stamped[-1]["t1"] - stamped[0]["t0"]
        out["wall"] = {"session_s": round(span, 1), "commands_running_s": round(running, 1), "between_commands_s": round(span - running, 1)}
    return out
