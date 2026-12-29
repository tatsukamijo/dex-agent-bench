"""The benchmark's named configurations. A configuration is what the benchmark fixes (robot, sensors, protocol, limits,
what the agent is given); the model, its reasoning effort and the agent CLI are what is compared, and are not part of it.
A run is stamped with its configuration when it is launched (`trial.json` `config`, `config_variant`); runs from before
the stamp are matched by the same rule from their recorded settings."""

CURRENT = "base-v2"
HELD_OUT_LAYOUTS = [3, 7, 11, 15, 19]
DEXVERSE_TASKS = ["dv-stack-cube", "dv-insert-pen", "dv-open-faucet", "dv-hammer-strike", "dv-pour-can", "dv-push-t", "dv-grasp-bleach"]
ROBOCURVE_TASKS = ["analytical-balance", "bench-vise", "burette-titration", "carry-a-stack-of-three-boxes-as-one-with-both-arms", "child-resistant-cap",
                   "click-booster-tray", "din-rail-mount", "dual-latch-lid", "hang-stemware-rack", "hidden-ball-peg", "lamp-tube-replace",
                   "phone-screenshot-buttons", "push-fit-release", "rail-carriage", "spinning-centrifuge", "turn-off-burner-after-moving-pot",
                   "vacuum-desiccator"]
DEXVERSE_LIMIT_S = 60.0

_BASE = {
    "Robot": "two I2RT YAM arms, each with a 22-joint Sharpa Wave hand, in Isaac Lab",
    "Cameras": "one overhead and one in each hand, set back behind the palm; 640x360 RGB, depth and calibration",
    "Touch": "contact force on each fingertip, in every observation",
    "Force control": "a target force per fingertip, optional (set_fingertip_force)",
    "Protocol": "zero-shot: one scene, no reset, no practice, one episode; the agent has a shell and the robot client",
    "Given besides the instruction": "nothing: no demonstrations, no example code",
    "Time limit (simulated)": "60 s on DexVerse tasks; the task's own limit on Robocurve tasks",
    "Session limit (wall clock)": "90 minutes",
    "Layouts": "DexVerse tasks: held-out layouts 3, 7, 11, 15, 19 (5 runs per task); Robocurve tasks: their one start layout (1 run per task; 5 repeats per task under Base v2 since 2026-12-24)",
}
CONFIGS = {
    "base-v1": {"title": "Base v1", "since": "2026-12-06", "changed": "The first standard setup.",
                "settings": {**_BASE, "Internet": "web search off; package installs fail, so numpy and Pillow only; the prompt says nothing about it"}},
    "base-v2": {"title": "Base v2", "since": "2026-12-24", "changed": "Internet access: web search on, pip installs work, and the prompt forbids looking up the task's demonstrations or solutions.",
                "settings": {**_BASE, "Internet": "open: web search on and pip installs work; the prompt forbids looking up demonstrations, solutions or source code of the task or its benchmark"}},
}


def expected_runs():
    """[(task as on the dashboard, group, start layouts or [None])] of a full pass over a configuration."""
    return ([("rc-" + t, "DexVerse", HELD_OUT_LAYOUTS) for t in DEXVERSE_TASKS] + [("rc-" + t, "Robocurve", [None]) for t in ROBOCURVE_TASKS])


def match(t, wide_cameras):
    """(configuration id or None, [what differs from it]) for a run's settings `t` (a trial.json dict)."""
    base = (t.get("embodiment") == "yam+sharpa" and wide_cameras and t.get("tactile") == "force" and t.get("mode") == "coding-agent"
            and (t.get("mode_protocol") or "zero-shot") == "zero-shot" and int(t.get("episodes") or 1) == 1 and not t.get("harness")
            and t.get("backend") not in (None, "none"))
    if not base:
        return None, []
    variant = []
    if t.get("seeded_with"):
        variant.append("+ egocentric video retrieval")
    limit, own = t.get("sim_time_per_episode"), (t.get("step_limit") or 0) / 20.0
    want = DEXVERSE_LIMIT_S if t.get("dv_layout") is not None or str(t.get("benchmark_task", "")).startswith("dv-") else own
    if limit and want and abs(limit - want) > 1e-6:
        variant.append(f"{limit:g} s limit")
    return ("base-v2" if t.get("internet") else "base-v1"), variant
