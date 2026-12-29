"""One self-contained 16:9 MP4 (3840x2160, laid out on a 1920x1080 grid) of a run, for discussion: the rollout video, the transcript in step with it, and the
run's numbers (score, outcome, simulated time, wall time, commands, tokens) with a score timeline and a playhead.

    python3 scripts/dashboard/export_run_video.py <run id> [--dash runs/dashboard] [--out runs/exports/<run id>.mp4]

Reads only the dashboard's files (run/<id>.json and the run's video). The simulator is paused while the agent thinks, so
the video is robot motion only: the transcript panel shows, for the motion on screen, the command that caused it and
everything the agent said and ran since the previous motion. The last frame is held with the agent's final answer.
Needs ffmpeg and Pillow. Also used by scripts/dashboard/dashboard_serve.py for the page's "Export video" button."""
import argparse, json, shutil, subprocess, tempfile, textwrap
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 20
S = 2            # everything is laid out on the 1920x1080 grid and drawn S times larger, so type stays sharp on dense screens
# A black ground, one type family (San Francisco, two weights) and the system's dark-mode colours.
BG, LINE = (0, 0, 0), (56, 56, 58)
INK, MUTED, FAINT = (245, 245, 247), (161, 161, 166), (110, 110, 115)
ACCENT, GREEN, RED, AMBER = (41, 151, 255), (48, 209, 88), (255, 69, 58), (255, 159, 10)
CODE_BG = (28, 28, 30)
RADIUS = 10
PAD, FOOT_H = 40, 158
VID_BOX = (PAD, 310, 680, 584)
TX = (776, 310, 1104, 584)
END_HOLD_S = 6.0


@lru_cache(maxsize=128)
def font(size, mono=False, bold=False):
    """San Francisco at regular or semibold, at S times the layout size; other faces only where it is not installed."""
    weight = 600 if bold else 400
    try:
        if mono:
            f = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", size * S)
            f.set_variation_by_axes([weight, weight])
        else:
            f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size * S)
            f.set_variation_by_axes([100, min(max(size, 17), 96), 400, weight])      # width, optical size, grade, weight
        return f
    except OSError:
        pass
    face = "Bold" if bold else "Regular"
    paths = ([(f"/usr/share/fonts/truetype/dejavu/DejaVuSansMono{'-Bold' if bold else ''}.ttf", 0)] if mono else
             [("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0),
              (f"/usr/share/fonts/truetype/liberation2/LiberationSans-{face}.ttf", 0),
              (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", 0)])
    for path, index in paths:
        try:
            return ImageFont.truetype(path, size * S, index=index)
        except OSError:
            continue
    return ImageFont.load_default()


class Canvas:
    """ImageDraw on the layout grid: coordinates, widths and measured text lengths are in 1920x1080 units."""
    def __init__(self, im):
        self.d = ImageDraw.Draw(im)

    @staticmethod
    def _xy(v):
        v = list(v)
        return [(p[0] * S, p[1] * S) for p in v] if v and isinstance(v[0], (tuple, list)) else [c * S for c in v]

    def text(self, xy, text, font, fill):
        self.d.text((xy[0] * S, xy[1] * S), text, font=font, fill=fill)

    def textlength(self, text, font):
        return self.d.textlength(text, font=font) / S

    def line(self, xy, fill, width=1):
        self.d.line(self._xy(xy), fill=fill, width=int(width * S), joint="curve")

    def rectangle(self, xy, fill, radius=0):
        xy = self._xy(xy)
        if xy[2] < xy[0] or xy[3] < xy[1]:
            return
        self.d.rounded_rectangle(xy, radius=min(radius * S, (xy[2] - xy[0]) / 2, (xy[3] - xy[1]) / 2), fill=fill)

    def ellipse(self, xy, fill):
        self.d.ellipse(self._xy(xy), fill=fill)


F = {"small": font(17), "tiny": font(17)}


def wrap(draw, text, fnt, width, max_lines=None):
    lines = []
    for para in str(text).replace("\t", "    ").split("\n"):
        cur = ""
        for word in para.split(" "):
            candidate = cur + " " + word if cur else word
            if draw.textlength(candidate, font=fnt) <= width:
                cur = candidate
                continue
            if cur:
                lines.append(cur)
            while draw.textlength(word, font=fnt) > width:
                k = max(1, int(len(word) * width / draw.textlength(word, font=fnt)))
                while k > 1 and draw.textlength(word[:k], font=fnt) > width:
                    k -= 1
                lines.append(word[:k]); word = word[k:]
            cur = word
        lines.append(cur)
    return trim_lines(lines, max_lines) if max_lines else lines


def trim_lines(lines, count):
    count = max(1, count)
    if len(lines) <= count:
        return lines
    return lines[:count - 1] + [f"… {len(lines) - count + 1} more lines"]


def text_box(draw, text, box, size=22, minimum=16, bold=False, fill=INK):
    """Fit text by measured width AND height; truncation always has a visible note."""
    x, y, w, h = box
    for sz in range(size, minimum - 1, -1):
        ft, lh = font(sz, bold=bold), sz + 6
        lines = wrap(draw, text, ft, w)
        if len(lines) * lh <= h:
            break
    lines = trim_lines(lines, max(1, int(h // lh)))
    for i, ln in enumerate(lines):
        draw.text((x, y + i * lh), ln, font=ft, fill=fill)
    return len(lines) * lh


def fmt_s(s):
    if s is None:
        return "n/a"
    s = float(s)
    return f"{s:.1f} s" if s < 90 else f"{s / 60:.1f} min"


def fmt_n(n):
    n = float(n or 0)
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}K" if n >= 1e3 else str(int(n))


def result(d):
    score = d.get("score")
    if d.get("success"):
        return "Success", GREEN
    if score is None:
        return ("Unsuccessful", RED) if d.get("success") is False else ("Unrecorded", MUTED)
    return ("Partial", AMBER) if score > 0 else ("Unsuccessful", RED)


def ep_label(d, turns, i):
    """"Episode 3 / 10 · " for a run with several episodes in one session (from the turn's own robot motion), else ""."""
    n = len(d.get("sim_time") or [])
    ep = ((turns[i].get("robot") or {}).get("episode") if 0 <= i < len(turns) else None)
    return f"Episode {ep} / {max(n, int((d.get('config') or {}).get('episodes') or 0))} · " if ep and n > 1 else ""


def condition_fields(d):
    """The run's condition as (label, value) pairs for the header."""
    parts = [p.strip() for p in (d.get("cond_name") or "").split("·")]
    out = []
    base = next((p for p in parts if p.startswith("Base v")), None)
    if base:                              # a named configuration, spelled out
        out.append(("Config", base))
        parts += ["Hands", "set-back in-hand cameras", "touch", "force control"]
    if d.get("suite") == "robocurve":
        hands = d.get("embodiment") == "yam+sharpa" or "Hands" in parts
        out.append(("End effector", "Sharpa Wave hands" if hands else "Parallel grippers"))
        cam = next((p for p in parts if "cameras" in p), None)
        if cam:
            out.append(("Wrist cameras", {"set-back in-hand cameras": "In-hand, set back", "close in-hand cameras": "In-hand, close",
                                          "wrist cameras": "On the wrist"}.get(cam, cam)))
        if hands:
            out += [("Touch sensing", "On" if "touch" in parts else "Off"), ("Force control", "On" if "force control" in parts else "Off")]
    else:
        out.append(("Force control", "On" if "force control" in parts else "Off"))
    n_ep = max(len(d.get("sim_time") or []), int((d.get("config") or {}).get("episodes") or 0))
    if n_ep > 1:
        out.append(("Episodes", str(n_ep)))
    out += [("Model", str(d.get("model") or "n/a")), ("Seed", str(d.get("seed"))), ("Protocol", str(d.get("mode") or "n/a"))]
    return out


def header(draw, d):
    text_box(draw, d.get("task_title") or d["task"], (PAD, 22, W - 2 * PAD, 54), 40, 20, True)
    x, fl, fv = PAD, font(17), font(17, bold=True)          # the condition as labelled fields, not a run-on line
    for label, value in condition_fields(d):
        wl, wv = draw.textlength(label + "  ", font=fl), draw.textlength(value, font=fv)
        if x + wl + wv > W - PAD:
            break
        draw.text((x, 86), label, font=fl, fill=MUTED); draw.text((x + wl, 86), value, font=fv, fill=INK)
        x += wl + wv + 34
    draw.text((PAD, 112), "Run", font=F["tiny"], fill=MUTED)
    text_box(draw, d["id"], (PAD + 124, 111, W - 2 * PAD - 124, 24), 17, 16, fill=FAINT)
    draw.text((PAD, 141), "Instruction", font=F["small"], fill=MUTED)
    text_box(draw, d.get("instruction") or "(none recorded)", (164, 138, W - PAD - 164, 69), 22, 16)
    draw.line((PAD, 210, W - PAD, 210), fill=LINE)
    sim = d.get("sim_time") or []
    sim_used, budget = (sum(x for x in sim if x) if sim else None), d.get("sim_budget")
    outcome, col = result(d)
    score = d.get("score")
    n_ep = len(sim)
    tok = f"{fmt_n(d.get('tokens_in'))} / {fmt_n(d.get('tokens_out'))}" if (d.get("tokens_in") or d.get("tokens_out")) else "not recorded"
    stats = [(180, "Score", "n/a" if score is None else f"{score:.2f}", MUTED if score is None else col),
             (380, "Outcome / end reason", outcome + " / " + (d.get("reason") or "n/a"), INK),
             (360, "Simulated time, all episodes · budget each" if n_ep > 1 else "Simulated time / budget",
              ("n/a" if sim_used is None else f"{sim_used:.1f} s") + (" · " if n_ep > 1 else " / ") + ("n/a" if budget is None else f"{budget:.0f} s"), INK),
             (250, "Wall time", fmt_s(d.get("wall_s")), INK),
             (340, "Commands / robot motions", f"{d.get('n_commands', 0)} / {d.get('n_robot_motions', 0)}", INK),
             (330, "Tokens in / out", tok, INK)]
    x = PAD
    for i, (w, label, value, color) in enumerate(stats):
        if i:
            draw.line((x - 20, 224, x - 20, 269), fill=LINE)
        draw.text((x, 221), label, font=F["tiny"], fill=MUTED)
        text_box(draw, value, (x, 242, w - 36, 34), 26, 16, True, color)
        x += w


def footer(draw, d, total):
    """Independent labelled lanes also distinguish Cartesian and joint in greyscale."""
    y0 = H - FOOT_H
    draw.line((PAD, y0, W - PAD, y0), fill=LINE)
    x0, x1 = 200, W - PAD - 28
    px = lambda t: x0 + (x1 - x0) * min(max(float(t), 0), total) / total
    # each lane's name sits right against its lane, in the lane's colour
    for yy, label, color in ((y0 + 32, "Task score", GREEN), (y0 + 78, "Cartesian move", ACCENT), (y0 + 98, "Joint move", AMBER),
                             (y0 + 128, "Video time", MUTED)):
        draw.text((x0 - 16 - draw.textlength(label, font=F["small"]), yy), label, font=F["small"], fill=color)
    top, base = y0 + 20, y0 + 65
    for yy in (top, base, y0 + 89, y0 + 109):
        draw.line((x0, yy, x1, yy), fill=LINE)
    steps = [(s.get("v") or 0, float(s["score"])) for s in
             ((d.get("behavior") or {}).get("score_steps") or []) if s.get("score") is not None]
    if steps:
        pts, last = [(x0, base)], 0.0
        labels = []
        for v, sc in steps:
            xx, yy = px(v), base - min(1, max(0, sc)) * (base - top)
            pts.extend([(xx, base - min(1, max(0, last)) * (base - top)), (xx, yy)])
            last = sc
            labels.append((xx, yy, f"{sc:.2f}"))
        pts.append((x1, base - min(1, max(0, last)) * (base - top)))
        draw.line(pts, fill=GREEN, width=3)
        # Pack labels horizontally. Dense steps share a measured group label.
        groups = []
        for xx, yy, label in labels:
            if groups and xx < groups[-1][0] + draw.textlength(groups[-1][2], font=F["tiny"]) + 14:
                gx, gy, gl = groups[-1]; groups[-1] = (gx, min(gy, yy), gl + " → " + label)
            else:
                groups.append((xx, yy, label))
            draw.ellipse((xx - 3, yy - 3, xx + 3, yy + 3), fill=GREEN)
        widths = [draw.textlength(label, font=F["tiny"]) for _, _, label in groups]
        if sum(widths) + 12 * (len(groups) - 1) > x1 - x0:
            text_box(draw, " → ".join(label for _, _, label in groups),
                     (x0, y0 + 1, x1 - x0, 20), 14, 12, fill=GREEN)
        else:
            positions, cursor = [], x0
            for (xx, _, _), tw in zip(groups, widths):
                positions.append(max(xx + 6, cursor))
                cursor = positions[-1] + tw + 12
            right = x1
            for j in reversed(range(len(groups))):
                lx = min(positions[j], right - widths[j])
                draw.rectangle((lx - 3, y0 + 1, lx + widths[j] + 3, y0 + 20), fill=BG)
                draw.text((lx, y0 + 1), groups[j][2], font=F["tiny"], fill=GREEN)
                right = lx - 12
    else:
        draw.text((x0 + 10, y0 + 1), "No score timeline recorded", font=F["tiny"], fill=MUTED)
    for m in ((d.get("behavior") or {}).get("moves") or []):
        if "v0" in m and "v1" in m:
            yy = y0 + (85 if m.get("mode") == "cartesian" else 105)
            a, b = px(m["v0"]), px(m["v1"])
            draw.rectangle((a, yy, min(x1, max(a + 1, b - 1)), yy + 8),
                           fill=ACCENT if m.get("mode") == "cartesian" else AMBER, radius=4)
    step = 5 if total <= 60 else 10 if total <= 150 else 30
    ticks = list(range(0, int(total) + 1, step))
    if ticks and px(total) - px(ticks[-1]) < 70:
        ticks.pop()
    for t in ticks + [total]:
        xx = px(t)
        label = f"{t:g} s" if t in ticks else f"{t:.1f} s"
        tw = draw.textlength(label, font=F["tiny"])
        draw.line((xx, y0 + 118, xx, y0 + 123), fill=FAINT)
        draw.text((max(x0, min(xx - tw / 2, x1 - tw)), y0 + 128), label, font=F["tiny"], fill=MUTED)
    return x0, x1


def code_lines(draw, text, ft, width, limit):
    # Preserve Python indentation and literal spacing, including wrapped output.
    cols = max(1, int(width / draw.textlength("M", font=ft)))
    lines = []
    for line in str(text).expandtabs(4).rstrip("\n").split("\n"):
        lines.extend(textwrap.wrap(line, cols, drop_whitespace=False, replace_whitespace=False, break_on_hyphens=False) or [""])
    # Non-ASCII glyphs in the fallback font may be wider than a mono cell.
    fitted = []
    for line in lines:
        if not line.isascii() and draw.textlength(line, font=ft) > width:
            fitted.extend(wrap(draw, line, ft, width))
        else:
            fitted.append(line)
    return trim_lines(fitted, limit)


def transcript_block(draw, t, idx, width, current, limits, size, aligned=True):
    """Prepare a measured block once, then use those same metrics to paint it."""
    is_message = t.get("kind") in ("message", "thinking")
    ft, lh = font(size, mono=not is_message), size + 6
    body = t.get("text") if is_message else t.get("command")
    code = (trim_lines(wrap(draw, body or "", ft, width - 32), limits[0]) if is_message else
            code_lines(draw, body or "", ft, width - 32, limits[0]))
    output = code_lines(draw, t["output"], font(size, mono=True), width - 32, limits[1]) if t.get("output", "").strip() and limits[1] else []
    r = t.get("robot") or {}
    label = f"{idx + 1:02d}   " + ("Agent" if is_message else "Motion command" if current else "Command")
    if not is_message:
        label += f" · sim {r.get('sim0', 0):.1f}–{r.get('sim1', 0):.1f} s" if r.get("n") else " · observation / compute" if aligned else " · timing unavailable"
        if t.get("exit") not in (0, None):
            label += f" · exit {t['exit']}"
    height = 30 + len(code) * lh + (27 + len(output) * lh if output else 0) + 18
    return dict(code=code, output=output, ft=ft, lh=lh, label=label, height=height, message=is_message, size=size)


def paint_block(draw, block, x, y, w, current):
    b = block
    draw.text((x, y), b["label"], font=font(17, bold=True), fill=ACCENT if current else MUTED)
    cy = y + 28
    if not b["message"]:
        draw.rectangle((x, cy - 8, x + w, cy + len(b["code"]) * b["lh"] + 6), fill=CODE_BG, radius=RADIUS)
    for line in b["code"]:
        draw.text((x + 16, cy), line, font=b["ft"], fill=INK); cy += b["lh"]
    if b["output"]:
        cy += 9
        draw.text((x + 16, cy), "Output", font=F["tiny"], fill=MUTED); cy += 18
        for line in b["output"]:
            draw.text((x + 16, cy), line, font=font(b["size"], mono=True), fill=MUTED); cy += b["lh"]


def transcript_panel(draw, d, turns, lo, hi, cur, caption):
    x, y, w, h = TX
    draw.text((x, y - 28), "Agent transcript", font=font(20, bold=True), fill=INK)
    text_box(draw, caption, (x + 210, y - 26, w - 210, 25), 18, 16, fill=MUTED)
    draw.line((x - 28, y - 28, x - 28, y + h), fill=LINE)
    idxs = list(range(lo, hi + 1))
    # The most recent command is retained even when the data has no alignment.
    focus = cur if cur is not None else hi
    size, code_limit, out_limit = 20, 16, 6
    top, bottom = y + 8, y + h
    @lru_cache(maxsize=None)
    def prepared(i, code, output, sz):
        return transcript_block(draw, turns[i], i, w, i == cur, (code, output), sz, bool(d.get("synced")))

    while True:
        blocks = [prepared(i, code_limit, out_limit, size) if i == focus else prepared(i, 3, 2, 17) for i in idxs]
        needed = sum(b["height"] for b in blocks) + (30 if len(idxs) < hi - lo + 1 else 0)
        if needed <= bottom - top:
            break
        if len(idxs) == 2 and code_limit + out_limit > 13:
            if code_limit > 2 * out_limit:
                code_limit -= 1
            else:
                out_limit -= 1
        elif len(idxs) > 1:
            idxs.pop(0)
            if len(idxs) == 1:
                code_limit, out_limit = 16, 6
        elif code_limit + out_limit > 4:
            if code_limit > 2 * out_limit:
                code_limit -= 1
            else:
                out_limit = max(1, out_limit - 1)
        elif size > 16:
            size -= 1
        else:
            break
    # Short turns get larger type, rather than a small block stranded in a box.
    if len(idxs) == 1:
        for candidate in range(size + 1, 24):
            b = transcript_block(draw, turns[focus], focus, w, focus == cur, (code_limit, out_limit), candidate, bool(d.get("synced")))
            if b["height"] + (30 if idxs[0] > lo else 0) <= bottom - top:
                blocks = [b]
            else:
                break
    cy = top
    if idxs and idxs[0] > lo:
        draw.text((x, cy), f"{idxs[0] - lo} earlier turns not shown in this interval", font=F["tiny"], fill=MUTED)
        cy += 30
    for i, b in zip(idxs, blocks):
        paint_block(draw, b, x, cy, w, i == cur)
        cy += b["height"]


def final_panel(draw, d):
    x, y, w, h = TX
    draw.line((x - 28, y - 28, x - 28, y + h), fill=LINE)
    draw.text((x, y - 28), "End of run", font=font(20, bold=True), fill=MUTED)
    outcome, color = result(d)
    score = d.get("score")
    text_box(draw, outcome + (f" · {score:.2f}" if score is not None else " · score n/a"),
             (x, y + 6, w, 55), 40, 24, True, color)
    text_box(draw, "Ended by: " + (d.get("reason") or "n/a"), (x, y + 62, w, 30), 20, 16, fill=MUTED)
    eps = d.get("episodes") or [{}]
    last = eps[-1] if isinstance(eps, list) else {}
    rows = [("Agent’s final answer", d.get("final_text") or "Not recorded."),
            ("Summary", last.get("summary") or last.get("give_up_reason") or "Not recorded."),
            ("Hindsight", last.get("hindsight") or "Not recorded.")]
    # Share the remaining space by content, reserving a heading for every field.
    sizes = [len(wrap(draw, text, font(24), w - 4)) for _, text in rows]
    available = h - 118 - len(rows) * 58
    allocations = [min(n, 2) for n in sizes]
    capacity = int(available // 30)
    while sum(allocations) < capacity and any(a < n for a, n in zip(allocations, sizes)):
        j = max(range(len(rows)), key=lambda i: sizes[i] - allocations[i])
        allocations[j] += 1
    cy = y + 110
    for (label, text), n in zip(rows, allocations):
        draw.line((x, cy, x + w, cy), fill=LINE)
        draw.text((x, cy + 10), label, font=font(18, bold=True), fill=INK)
        cy += 38
        used = text_box(draw, text, (x, cy, w, n * 30), 24, 16)
        cy += used + 20


def export(dash, rid, out):
    dash, out = Path(dash), Path(out)
    d = json.loads((dash / "run" / f"{rid}.json").read_text())
    if not d.get("video") or not (dash / d["video"]).exists():
        raise SystemExit(f"{rid}: this run has no video")
    src = dash / d["video"]
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", str(src)],
                                   capture_output=True, text=True, check=True).stdout)
    vw, vh, dur = pr["streams"][0]["width"], pr["streams"][0]["height"], float(pr["format"]["duration"])
    bx, by, bw, bh = VID_BOX
    s = min(bw / vw, bh / vh); sw, sh = int(vw * s) // 2 * 2, int(vh * s) // 2 * 2
    ox, oy = bx + (bw - sw) // 2, by + (bh - sh) // 2
    turns = d.get("transcript") or []
    # segments: one per turn that moved the robot, from the end of the previous one to the end of its own video span
    segs, prev_i, prev_t = [], -1, 0.0
    for i, t in enumerate(turns):
        mv = (t.get("robot") or {}).get("moves") or []
        if t.get("kind") == "command" and mv and d.get("synced"):
            v1 = min(max(float(mv[-1][1]), prev_t), dur)
            if v1 - prev_t >= 1.0 / FPS:
                segs.append((prev_t, v1, prev_i + 1, i)); prev_i, prev_t = i, v1
    if dur - prev_t >= 1.0 / FPS:
        segs.append((prev_t, dur, min(prev_i + 1, max(len(turns) - 1, 0)), len(turns) - 1) if turns else (prev_t, dur, 0, -1))
    tmp = Path(tempfile.mkdtemp(prefix="export_"))
    try:
        lines, x0x1 = [], None
        frames = segs + [("end",)]
        base = Image.new("RGB", (W * S, H * S), BG); dr = Canvas(base)
        header(dr, d); x0x1 = footer(dr, d, dur)
        dr.text((bx, by - 28), "Robot rollout", font=font(20, bold=True), fill=INK)
        for k, sg in enumerate(frames):
            im = base.copy(); dr = Canvas(im)
            if sg[0] == "end":
                final_panel(dr, d); length = END_HOLD_S
            else:
                a, b, lo, hi = sg
                if hi >= 0:
                    cur = hi if (turns[hi].get("robot") or {}).get("n") else None
                    transcript_panel(dr, d, turns, lo, hi, cur, (ep_label(d, turns, hi) + f"Turn {hi + 1} / {len(turns)} · video {a:.1f}–{b:.1f} s" if d.get("synced") else
                        f"Unaligned transcript · turn {hi + 1} / {len(turns)} · video {a:.1f}–{b:.1f} s"))
                length = b - a
            p = tmp / f"p{k:04d}.png"; im.save(p, compress_level=1)
            lines += [f"file '{p}'", f"duration {length:.3f}"]
        lines.append(f"file '{tmp / f'p{len(frames) - 1:04d}.png'}'")
        (tmp / "list.txt").write_text("\n".join(lines) + "\n")
        total = dur + END_HOLD_S
        x0, x1 = x0x1
        # Convert each static PNG before duplicating it to the output frame rate.
        # the rollout gets rounded corners from a mask in the ground colour laid over it
        hole = Image.new("L", (sw * S * 2, sh * S * 2), 255)
        ImageDraw.Draw(hole).rounded_rectangle((0, 0, sw * S * 2 - 1, sh * S * 2 - 1), radius=RADIUS * S * 2, fill=0)
        mask = Image.new("RGB", (sw * S, sh * S), BG); mask.putalpha(hole.resize((sw * S, sh * S), Image.LANCZOS)); mask.save(tmp / "mask.png")
        flt = (f"[0:v]format=yuv420p,fps={FPS}[bg];[1:v]fps={FPS},scale={sw * S}:{sh * S}:flags=lanczos,tpad=stop_mode=clone:stop_duration={END_HOLD_S}[v];"
               f"[bg][v]overlay={ox * S}:{oy * S}:shortest=0[a0];[a0][2:v]overlay={ox * S}:{oy * S}:shortest=0[a];color=c=0xf5f5f7:s={2 * S}x{102 * S}:r={FPS}[ph];"
               f"[a][ph]overlay=x='{x0 * S}+({(x1 - x0) * S})*min(t\\,{dur:.3f})/{dur:.3f}-{S}':y={(H - FOOT_H + 22) * S}:shortest=0,trim=duration={total:.3f}[o]")
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part.mp4")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-i", str(src), "-loop", "1", "-framerate", str(FPS), "-i", str(tmp / "mask.png"), "-filter_complex", flt,
                            "-map", "[o]", "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-t", f"{total:.3f}", str(part)],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("ffmpeg failed: " + r.stderr[-800:])
        part.replace(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--dash", default=str(here / "runs" / "dashboard")); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    print(export(a.dash, a.run, a.out or here / "runs" / "exports" / f"{a.run}.mp4"))
