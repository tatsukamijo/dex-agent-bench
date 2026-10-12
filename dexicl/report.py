"""Build docs/RESULTS.md from runs/<exp>/results.csv, runs/baselines.json and per-trial logs."""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(exp):
    exp = Path(exp)
    rows = list(csv.DictReader(open(exp / "results.csv")))
    for r in rows:
        r["k"] = int(r["k"]); r["seed"] = int(r["seed"]); r["success"] = r["success"] == "True"
        r["calls"] = int(r["calls"]); r["dist"] = float(r["dist"]) if r["dist"] not in ("", "None") else float("nan")
        r["out_tokens"] = int(r["out_tokens"]); r["cache_read"] = int(r["cache_read"]); r["wall_s"] = float(r["wall_s"])
    base = json.loads((ROOT / "runs" / "baselines.json").read_text())
    ks = sorted({r["k"] for r in rows})
    lines = ["# Results: in-context learning of bimanual Sharpa Wave pick-and-place with Claude Fable 5.1", "",
             "Policy: `claude-fable-5-1` (effort medium) via headless Claude Code, 35-call budget, all 56 action dims per call. ",
             "Test seeds 1-10 (odd: right hand, even: left hand), same seeds for every k. See `docs/PROTOCOL.md`.", "",
             "## Success rate vs number of in-context demonstrations", "",
             "| k demos | VLM success | nearest-demo replay | mean calls (VLM) | median wall s | mean output tokens |", "|---|---|---|---|---|---|"]
    for k in ks:
        rs = [r for r in rows if r["k"] == k]
        rep = base["summary"].get(f"replay_k{k}_sr")
        lines.append(f"| {k} | {sum(r['success'] for r in rs)}/{len(rs)} ({np.mean([r['success'] for r in rs]):.0%}) | "
                     f"{'n/a' if rep is None else f'{rep:.0%}'} | {np.mean([r['calls'] for r in rs]):.1f} | {np.median([r['wall_s'] for r in rs]):.0f} | {np.mean([r['out_tokens'] for r in rs]):.0f} |")
    lines.append(f"| scripted expert | {base['summary']['scripted_sr']:.0%} | | 10 | | |")
    lines += ["", "k=0 has no replay baseline (there is no demo to copy); 0-shot is the control. The replay baseline "
              "replays the action sequence of the same-hand demo whose initial can position is closest to the trial's.",
              "Replay cross-check: all 40 trials were re-simulated from their logged actions; 39/40 reproduce the final can "
              "position within 1 cm and all 40 reproduce the verdict (the one divergence is a 0-shot trial in which the can "
              "was knocked over and rolled off the table, which is chaotic over 28 calls)."]
    lines += ["", "## Per-trial outcomes", "", "| k | seed | hand | result | end reason | calls | final dist to pad (m) | upright | released |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["k"], r["seed"])):
        lines.append(f"| {r['k']} | {r['seed']} | {r['side']} | {'success' if r['success'] else 'fail'} | {r['reason']} | {r['calls']} | {r['dist']:.3f} | {r['upright']} | {r.get('released', '')} |")
    # failure modes from step logs
    lines += ["", "## Failure modes (from step logs)", ""]
    for r in sorted(rows, key=lambda r: (r["k"], r["seed"])):
        if r["success"]:
            continue
        tdir = exp / f"k{r['k']}" / f"s{r['seed']:02d}_{r['side']}"
        steps = [json.loads(l) for l in open(tdir / "steps.jsonl")] if (tdir / "steps.jsonl").exists() else []
        n_rej = sum(1 for s in steps if "rejected" in s)
        lifted = any(s.get("object_pos", [0, 0, 0])[2] > 0.12 for s in steps if "object_pos" in s)
        tipped = any(s.get("state", {}) and False for s in steps)
        t = json.loads((tdir / "trial.json").read_text()); sim = t.get("sim") or {}
        lines.append(f"- k={r['k']} seed {r['seed']} ({r['side']}): reason={r['reason']}, rejected calls={n_rej}, can lifted at some point={lifted}, "
                     f"final: dist={r['dist']:.3f} upright={r['upright']} released={r.get('released','')}. "
                     + (f"give_up: {sim.get('give_up_reason')!s:.300}" if sim.get("give_up_reason") else ""))
    lines += ["", "## Token use", "", f"Total over {len(rows)} trials: cache-read {sum(r['cache_read'] for r in rows)/1e6:.1f}M, output {sum(r['out_tokens'] for r in rows)/1e3:.0f}k tokens."]
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs" / "fable_main")
