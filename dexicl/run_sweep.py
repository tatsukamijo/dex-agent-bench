"""Run the evaluation sweep: for each k in --ks, trials over --seeds (side alternates right/left), with a worker pool.
Skips trials whose trial.json already exists. Pauses when the subscription's five-hour window is nearly used up.

Usage: python -m dexicl.run_sweep --exp runs/fable_main --ks 3 0 5 1 --seeds 1 2 3 4 5 6 7 8 9 10 --workers 3
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
from dexicl.run_trial import run_trial  # noqa: E402
from dexicl import prompts as P
from dexicl.tasks import TASK, DEMO_DIR, MAX_LLM_CALLS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def side_for(seed):
    if TASK == "microwave":
        return "bimanual"
    return "right" if seed % 2 == 1 else "left"


def trial_dir(exp, k, seed):
    return Path(exp) / f"k{k}" / f"s{seed:02d}_{side_for(seed)}"


def utilization(exp):
    """(five_hour utilization, mtime, five_hour reset, seven_day utilization) from the most recent trial."""
    best = (0.0, 0, 0, 0.0)
    for p in Path(exp).glob("k*/s*/trial.json"):
        try:
            t = json.loads(p.read_text())
            rl = (t.get("rate_limit") or {}).get("unifiedWindows", {})
            u = rl.get("five_hour", {}).get("utilization", 0.0)
            reset = rl.get("five_hour", {}).get("resetsAt", 0)
            u7 = rl.get("seven_day", {}).get("utilization", 0.0)
            ts = p.stat().st_mtime
            if ts > best[1]:
                best = (u, ts, reset, u7)
        except Exception:
            pass
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 0, 5, 1])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--model", default="claude-fable-5-1")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-calls", type=int, default=MAX_LLM_CALLS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--demo-dir", default=str(DEMO_DIR))
    ap.add_argument("--pause-above", type=float, default=0.85, help="pause when five-hour utilization exceeds this")
    ap.add_argument("--stop-seven-day-above", type=float, default=0.85, help="hard stop when seven-day utilization exceeds this")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    jobs = [(k, s) for k in a.ks for s in a.seeds if not (trial_dir(a.exp, k, s) / "trial.json").exists()]
    print(f"{len(jobs)} trials to run ({len(a.ks)} k-values x {len(a.seeds)} seeds, minus completed)", flush=True)

    def run(k, seed):
        out = trial_dir(a.exp, k, seed)
        t0 = time.time()
        s = run_trial(out, seed, side_for(seed), k, a.model, a.demo_dir, a.max_calls, a.effort, not a.partial)
        return k, seed, s

    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        pending = list(jobs)
        futs = {}
        while pending or futs:
            # throttle on rate limit
            u = utilization(a.exp)
            if u[3] >= a.stop_seven_day_above and pending:
                print(f"seven-day utilization {u[3]:.2f} >= {a.stop_seven_day_above}; stopping the sweep (minimal-experiment policy)", flush=True)
                pending = []
            if u[0] >= a.pause_above and pending:
                wait = max(60, int(u[2] - time.time()) + 30)
                print(f"five-hour utilization {u[0]:.2f} >= {a.pause_above}; pausing {wait}s", flush=True)
                time.sleep(min(wait, 1800))
                continue
            while pending and len(futs) < a.workers:
                k, s_ = pending.pop(0)
                futs[ex.submit(run, k, s_)] = (k, s_)
            for f in as_completed(list(futs), timeout=None):
                k, s_ = futs.pop(f)
                try:
                    k, s_, summ = f.result()
                    done += 1
                    u5 = ((summ.get("rate_limit") or {}).get("unifiedWindows", {}).get("five_hour", {}).get("utilization"))
                    print(f"[{done}/{len(jobs)}] k={k} seed={s_} {side_for(s_)}: success={summ['success']} calls={summ['n_tool_calls']} "
                          f"reason={(summ.get('sim') or {}).get('reason')} out={summ['usage']['output_tokens']} wall={summ['wall_s']}s five_hour={u5}", flush=True)
                except Exception as e:
                    print(f"trial k={k} seed={s_} failed: {e!r}", flush=True)
                break
    aggregate(a.exp)


def aggregate(exp):
    rows = []
    for p in sorted(Path(exp).glob("k*/s*/trial.json")):
        t = json.loads(p.read_text())
        sim = t.get("sim") or {}
        rows.append({"k": t["k"], "seed": t["seed"], "side": t["side"], "success": t["success"], "reason": sim.get("reason"),
                     "calls": t["n_tool_calls"], "dist": sim.get("dist_to_target"), "height": sim.get("object_height"),
                     "upright": sim.get("upright"), "door_angle": sim.get("door_angle"), "inside": sim.get("hot_dog_inside"),
                     "pressed": sim.get("start_pressed"), "out_tokens": t["usage"]["output_tokens"], "cache_read": t["usage"]["cache_read_input_tokens"],
                     "cache_write": t["usage"]["cache_creation_input_tokens"], "wall_s": t["wall_s"]})
    import csv
    with open(Path(exp) / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["k"])
        w.writeheader(); w.writerows(rows)
    lines = ["| k | trials | success rate | mean calls | reasons |", "|---|---|---|---|---|"]
    for k in sorted({r["k"] for r in rows}):
        rs = [r for r in rows if r["k"] == k]
        sr = sum(r["success"] for r in rs) / len(rs)
        reasons = {}
        for r in rs:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        lines.append(f"| {k} | {len(rs)} | {sr:.0%} ({sum(r['success'] for r in rs)}/{len(rs)}) | {sum(r['calls'] for r in rs)/len(rs):.1f} | {reasons} |")
    (Path(exp) / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
