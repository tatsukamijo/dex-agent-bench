"""TASK.md text for the YAM + Sharpa tasks: the task's instruction, the episode limits and what
success means. ``public`` is the only setting: the agent gets what every dex-agent-bench agent gets,
the task file's instruction, and nothing from the scorer.
"""

from services.yam.tasks import CONTROL_HZ, formal_layouts, native_step_limit, task_info, task_timeouts

TASK_RULES = ("public",)


def task_context(task, *, task_rules="public", live_formal=False, evaluation=True):
    """live_formal: for an agent formal copy. evaluation: False in live-copy mode."""
    info = task_info(task)
    limit = native_step_limit(task)
    minutes = task_timeouts(task)["episode_seconds"] // 60
    lines = [f"# Task: {task}", "", f"**Instruction:** {info['instruction']}", "",
             "## Episode", "",
             "- Robot: two I2RT YAM 6-joint arms, each with a 22-joint five-fingered hand (Sharpa Wave), mounted on "
             "the near edge of a table.",
             "- Cameras: `top`, `wrist_left`, `wrist_right`.",
             f"- Step limit: {limit} steps of 50 ms of physics each ({limit / CONTROL_HZ:g} s of simulated time); the "
             "episode ends there, on success, or on a failure condition."]
    if not live_formal:
        lines.append(f"- Wall-clock limit per episode: about {minutes} minutes, including simulator startup.")
    lines.append("- Object placement changes between episodes.")
    if live_formal:
        lines.append("- This layout is new to you; there is no reset.")
    elif evaluation:
        lines.append(f"- Exploration episodes use their own layouts; formal episodes are {formal_layouts(task)} "
                     "held-out layouts, which exploration never uses.")
    lines += ["", "## Success", "",
              "- An episode succeeds or fails. There is no partial credit: an episode that ends without the success "
              "condition, hits the step limit, triggers a failure condition or errors does not succeed.", ""]
    return "\n".join(lines)
