"""Task files of the coding-agent mode: tasks/<task>/task.json (see tasks/README.md)."""
import json
from pathlib import Path

TASKS_DIR = Path(__file__).resolve().parents[1] / "tasks"


def load(task):
    path = TASKS_DIR / task / "task.json"
    assert path.exists(), f"no task file for {task!r}: {path}"
    spec = json.loads(path.read_text())
    assert isinstance(spec.get("instruction"), str) and spec["instruction"].strip(), f"{path}: 'instruction' is missing"
    return spec


def instruction(task, side):
    """The task's instruction sentence, with {side} filled in ('left' / 'right'; left out of the sentence for 'bimanual')."""
    text = load(task)["instruction"]
    assert "{side}" not in text or side in ("left", "right"), f"task {task!r} needs --side left or right"
    return text.replace("{side}", side)
