"""Task catalog, layouts and budgets of the YAM + Sharpa backend (stdlib only).

The tasks are the dex-agent-bench DexVerse imports (tasks_dexverse/<task>): two I2RT YAM arms, each
with a 22-joint Sharpa Wave hand, in Isaac Lab-Arena, scored by the task file. Every task has 20
fixed start layouts (DEXBENCH_DV_LAYOUT). ``tasks.json`` names the task folders and the layouts held
out for formal evaluation (collection 1), the same ones the other dex-agent-bench conditions are
evaluated on; exploration (collection 0) cycles through the remaining layouts.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

EXPLORATION_COLLECTION, FORMAL_COLLECTION = 0, 1
CONTROL_HZ = 20
PHYSICS_SECONDS_PER_STEP = 0.05
N_HAND = 22
ARM_STATE, ARM_ACTION = 3 + 4 + N_HAND, 3 + 3 + N_HAND     # per arm: tool pose (quaternion / rotation vector) + hand joints
STATE_DIM, ACTION_DIM = 2 * ARM_STATE, 2 * ARM_ACTION      # left arm first, then right
SIDES = ("left", "right")
# Camera names as the harness shows them (it finds wrist cameras by name) -> dex-agent-bench's own names.
SIM_CAMERA = {"top": "top_cam", "wrist_left": "left_cam", "wrist_right": "right_cam"}
CAMERAS = tuple(SIM_CAMERA)
LAYOUTS = 20


@lru_cache(maxsize=None)
def catalog():
    path = Path(os.environ.get("YAM_TASKS_FILE") or Path(__file__).with_name("tasks.json"))
    return json.loads(path.read_text())


def repo_root() -> Path:
    return Path(os.environ.get("DEXBENCH_ROOT") or catalog()["repo_root"])


def task_names():
    return sorted(catalog()["tasks"])


@lru_cache(maxsize=None)
def task_info(task):
    try:
        entry = catalog()["tasks"][task]
    except KeyError:
        raise ValueError(f"Unknown YAM task: {task!r}; supported: {', '.join(task_names())}") from None
    task_dir = repo_root() / entry["task_dir"]
    meta = json.loads((task_dir / "task.json").read_text())
    steps = re.search(r"(\d+)\s*steps", str(meta.get("run_limit", "")))
    if not steps:
        raise ValueError(f"{task}: no step count in task.json run_limit ({meta.get('run_limit')!r})")
    formal = [int(v) for v in entry["formal_layouts"]]
    exploration = [int(v) for v in entry.get("exploration_layouts") or (i for i in range(LAYOUTS) if i not in formal)]
    if set(formal) & set(exploration):
        raise ValueError(f"{task}: a layout is in both the exploration and the formal set")
    return {"task": task, "task_dir": str(task_dir), "task_file": str(task_dir / "task.py"),
            "instruction": meta["instruction"], "step_limit": int(steps.group(1)),
            "formal_layouts": formal, "exploration_layouts": exploration}


def native_step_limit(task):
    return task_info(task)["step_limit"]


def formal_layouts(task):
    return len(task_info(task)["formal_layouts"])


def layout(task, collection, layout_id):
    """A harness layout id -> the task's start layout (DEXBENCH_DV_LAYOUT)."""
    info = task_info(task)
    if not isinstance(layout_id, int) or isinstance(layout_id, bool) or layout_id < 0:
        raise ValueError(f"layout ids are nonnegative integers, got {layout_id!r}")
    if collection == FORMAL_COLLECTION:
        held_out = info["formal_layouts"]
        if layout_id >= len(held_out):
            raise ValueError(f"formal layout {layout_id} is outside the {len(held_out)} held-out layouts of {task}")
        return {"dv_layout": held_out[layout_id]}
    if collection == EXPLORATION_COLLECTION:
        pool = info["exploration_layouts"]
        return {"dv_layout": pool[layout_id % len(pool)]}
    raise ValueError("YAM layout collections are 0 (exploration) and 1 (held-out evaluation)")


def validate_layouts(task, collection, layout_ids):
    for layout_id in layout_ids:
        layout(task, collection, layout_id)


# Wall-clock model: Isaac Sim starts in minutes; agents think between calls.
STARTUP_SECONDS = 900
EPISODE_BASE_SECONDS = 900
SECONDS_PER_STEP = 5


def task_timeouts(task):
    steps = native_step_limit(task)
    return {"native_step_limit": steps, "episode_seconds": EPISODE_BASE_SECONDS + steps * SECONDS_PER_STEP,
            "startup_seconds": STARTUP_SECONDS}
