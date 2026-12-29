"""YAM + Sharpa (two I2RT YAM arms with Sharpa Wave hands, dex-agent-bench tasks in Isaac Lab-Arena)
hooks for the shared harness; see services/benchmarks.py.

Import-light: the host never imports Isaac Sim, and task and rule modules load inside the hooks.
No demonstrations, expert episodes or ground-truth episode reviews are offered: a dex-agent-bench
agent gets the task's instruction and the robot, nothing else.
"""


def tool_definitions():
    from services.yam.tools import tool_definitions
    return tool_definitions()


def backend(config):
    from services.yam.backend import YamBackend
    return YamBackend(config)


def task_names():
    from services.yam.tasks import task_names
    return task_names()


def task_timeouts(task):
    from services.yam.tasks import task_timeouts
    return task_timeouts(task)


def validate_config(config):
    from services.yam.tasks import EXPLORATION_COLLECTION, FORMAL_COLLECTION, task_info
    from services.yam.task_rules import TASK_RULES
    task_info(config.task)
    if (config.eval_seed, config.formal_collection) != (EXPLORATION_COLLECTION, FORMAL_COLLECTION):
        raise ValueError('YAM explores the layouts not held out (collection 0) and evaluates the held-out '
                         'layouts (collection 1)')
    if config.task_rules not in TASK_RULES:
        raise ValueError(f"YAM task_rules must be one of {', '.join(TASK_RULES)}")
    if config.demonstration_context != 'none' or config.expert_demonstrations:
        raise ValueError('YAM sessions give the agent no demonstrations: prepare with --demonstration-context none '
                         'and --expert-demonstrations 0')
    if config.exploration_envs != 1 or config.formal_workers != 1:
        raise ValueError('YAM runs one Isaac simulator per GPU: prepare with --exploration-envs 1 and --formal-workers 1')


def validate_settings(values):
    """Dashboard setup values (fixed fields already applied)."""
    from services.yam.tasks import LAYOUTS
    if values['formal_seed'] + values['formal_episodes'] > LAYOUTS:
        raise ValueError(f'YAM tasks have at most {LAYOUTS} layouts')


def validate_layouts(config):
    from services.yam.tasks import validate_layouts as yam_layouts
    yam_layouts(config.task, config.formal_collection,
                range(config.formal_seed, config.formal_seed + config.formal_episodes))
    yam_layouts(config.task, config.eval_seed, config.exploration_seeds)


def exploration_seeds(task, collection, start, episodes, **_):
    """Exploration layout ids index the layouts not held out and cycle through them."""
    return tuple(range(start, start + episodes))


def task_context(config, demonstration, *, live_formal):
    from services.yam.task_rules import task_context
    return task_context(config.task, task_rules=config.task_rules, live_formal=live_formal,
                        evaluation=not config.agent_formal)


def refresh_workspace(config, workspace):
    """Nothing changes after deploy: there are no episode reviews."""


def reference_mounts(config):
    return []


def fetch_demonstration(demos_root, task, kind):
    if kind != 'none':
        raise ValueError('YAM sessions have no demonstrations (--demonstration-context none)')


def provision_demonstration(config, target, demos_root):
    """No demonstrations: an empty runtime/demonstrations, as the DexJoCo adapter leaves for 'none'."""
    from pathlib import Path
    target = Path(target).expanduser()
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    return {'kind': 'none', 'image_count': 0, 'root': 'runtime/demonstrations', 'manifest_path': None}


def episode_reviewer(root):
    return None


def review_analysis():
    return None


def unscoped_call(name, arguments):
    """yam_rotation_math: pure rotation and pose arithmetic for action rows, with or without an episode."""
    from services.yam.rotation_math import TOOL, rotation_math
    if name != TOOL:
        raise ValueError(f'{name!r} is not a YAM unscoped tool')
    return rotation_math(arguments)
