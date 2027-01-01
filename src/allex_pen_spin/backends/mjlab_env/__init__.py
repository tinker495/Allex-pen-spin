"""mjlab backend: many environments on one GPU with MuJoCo Warp.

``register`` is a JAXBL environment plugin hook, for example
``--env_module allex_pen_spin.backends.mjlab_env:register``.
"""

from __future__ import annotations

from ..gym_env import MULTI_AXIS_OPTIONS
from ..gym_env.reactive_tasks import play_options, reactive_tasks

TASKS: dict[str, dict] = {
    "AllexPenSpin-Mjlab-v0": {},
    # The only coupling that a URDF or USD hand can represent. Use it to compare with Isaac Lab.
    "AllexPenSpin-Mjlab-Linear-v0": {"coupling_mode": "linear"},
    # Plays the clips in order, each from its first frame.
    "AllexPenSpin-Mjlab-Play-v0": {"obs_noise": False, "fixed_start_frame": 0},
}
# Spins in both directions, tilted axes, and hold. Every episode tracks one clip and truncates at its last frame.
MULTI_AXIS_TASKS: dict[str, dict] = {
    "AllexPenSpin-MultiAxis-Mjlab-v0": {**MULTI_AXIS_OPTIONS},
    "AllexPenSpin-MultiAxis-Mjlab-Play-v0": {**MULTI_AXIS_OPTIONS, "obs_noise": False, "fixed_start_frame": 0},
}
REACTIVE_TASKS: dict[str, dict] = reactive_tasks("Mjlab")


def register(backend: str | None = None) -> None:
    """Register the tasks with mjlab. JAXBL passes the name of the selected backend."""
    if backend not in (None, "mjlab"):
        return
    from mjlab.rl import RslRlBaseRunnerCfg
    from mjlab.tasks.registry import list_tasks, register_mjlab_task

    from .env_cfg import make_env_cfg
    from .reactive_cfg import make_reactive_env_cfg

    known = set(list_tasks())
    for task_id, options in (TASKS | MULTI_AXIS_TASKS).items():
        if task_id not in known:
            play = make_env_cfg(**{**options, "obs_noise": False, "fixed_start_frame": 0})
            register_mjlab_task(task_id=task_id, env_cfg=make_env_cfg(**options), play_env_cfg=play, rl_cfg=RslRlBaseRunnerCfg())
    for task_id, options in REACTIVE_TASKS.items():
        if task_id not in known:
            play = REACTIVE_TASKS.get(f"{task_id.removesuffix('-v0')}-Play-v0", play_options(options))
            cfg, play = make_reactive_env_cfg(**options), make_reactive_env_cfg(**play)
            register_mjlab_task(task_id=task_id, env_cfg=cfg, play_env_cfg=play, rl_cfg=RslRlBaseRunnerCfg())
