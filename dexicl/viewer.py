"""Render a per-trial HTML transcript (notes, actions, observations) and an experiment index.
Usage: python -m dexicl.viewer runs/<exp>
"""
import base64, html, json, sys
from pathlib import Path


def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


def trial_html(tdir):
    tdir = Path(tdir)
    t = json.loads((tdir / "trial.json").read_text())
    steps = [json.loads(l) for l in open(tdir / "steps.jsonl")] if (tdir / "steps.jsonl").exists() else []
    sim = t.get("sim") or {}
    parts = [f"<html><head><meta charset='utf-8'><title>{tdir.name}</title><style>body{{font-family:sans-serif;max-width:1100px;margin:auto}}"
             ".note{{background:#eef;padding:6px;border-radius:6px}} .rej{{background:#fdd}} details{{margin:4px 0}} img{{border:1px solid #888}}"
             "pre{{white-space:pre-wrap;font-size:11px}}</style></head><body>",
             f"<h2>{tdir.parent.name}/{tdir.name} — {'SUCCESS' if t['success'] else 'FAIL'}</h2>",
             f"<p><b>Goal:</b> {html.escape(t['instruction'])}<br><b>k</b>={t['k']} demos {t.get('demo_seeds')} | calls={t['n_tool_calls']} | "
             f"reason={sim.get('reason')} | dist={sim.get('dist_to_target', float('nan')):.3f} m | upright={sim.get('upright')} released={sim.get('released')} | "
             f"tokens out={t['usage']['output_tokens']} cache_read={t['usage']['cache_read_input_tokens']} | wall={t['wall_s']}s</p>"]
    if (tdir / "obs_0000.png").exists():
        parts.append(f"<h3>step 0</h3><img src='data:image/png;base64,{b64(tdir / 'obs_0000.png')}'><pre>{html.escape((tdir / 'obs_0000.txt').read_text())}</pre>")
    for s in steps:
        parts.append(f"<h3>call {s['call']}</h3>")
        if "rejected" in s:
            parts.append(f"<div class='note rej'>{html.escape(s['rejected'])}<br><i>{html.escape(s.get('note', ''))}</i></div>")
        else:
            parts.append(f"<div class='note'><b>note:</b> {html.escape(s.get('note', ''))}<br><small>executed over {s['n_steps']} steps; approver: {s['approver']}; object at {s['object_pos']}</small></div>")
            parts.append(f"<details><summary>targets (56)</summary><pre>{html.escape(json.dumps(s['targets']))}</pre></details>")
            img = tdir / f"obs_{s['step']:04d}.png"
            if img.exists():
                parts.append(f"<img src='data:image/png;base64,{b64(img)}'>")
    if sim.get("summary") or sim.get("give_up_reason"):
        parts.append(f"<h3>end</h3><pre>{html.escape(json.dumps({k: sim.get(k) for k in ('reason', 'summary', 'give_up_reason', 'hindsight')}, indent=1))}</pre>")
    parts.append("</body></html>")
    (tdir / "transcript.html").write_text("\n".join(parts))


def index_html(exp):
    exp = Path(exp)
    rows = []
    for tj in sorted(exp.glob("k*/s*/trial.json")):
        t = json.loads(tj.read_text()); sim = t.get("sim") or {}
        rel = tj.parent.relative_to(exp) / "transcript.html"
        rows.append(f"<tr><td>{t['k']}</td><td>{t['seed']}</td><td>{t['side']}</td><td>{'✅' if t['success'] else '❌'}</td><td>{sim.get('reason')}</td>"
                    f"<td>{t['n_tool_calls']}</td><td>{sim.get('dist_to_target', float('nan')):.3f}</td><td>{t['usage']['output_tokens']}</td><td><a href='{rel}'>transcript</a></td></tr>")
    md = (exp / "results.md").read_text() if (exp / "results.md").exists() else ""
    (exp / "index.html").write_text("<html><head><meta charset='utf-8'><style>table{border-collapse:collapse}td,th{border:1px solid #999;padding:3px 8px}</style></head><body>"
                                    f"<h2>{exp.name}</h2><pre>{html.escape(md)}</pre><table><tr><th>k</th><th>seed</th><th>side</th><th>ok</th><th>reason</th><th>calls</th><th>dist</th><th>out tok</th><th></th></tr>"
                                    + "\n".join(rows) + "</table></body></html>")


if __name__ == "__main__":
    exp = Path(sys.argv[1])
    for tj in exp.glob("k*/s*/trial.json"):
        trial_html(tj.parent)
    index_html(exp)
    print("wrote", exp / "index.html")
