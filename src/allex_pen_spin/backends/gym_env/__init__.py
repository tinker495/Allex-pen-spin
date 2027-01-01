"""Gymnasium backend: CPU MuJoCo, one environment per process.

``register`` is a JAXBL environment plugin hook, for example
``--env_module allex_pen_spin.backends.gym_env:register``.
"""

from __future__ import annotations

from ... import paths
from ...core.start_states import FILE_NAME
from .reactive_tasks import reactive_tasks

ENTRY_POINT = "allex_pen_spin.backends.gym_env.env:AllexPenSpinGymEnv"
TASKS: dict[str, dict] = {
    "AllexPenSpin-Gym-v0": {},
    # The only coupling that a URDF or USD hand can represent. Use it to compare with Isaac Lab.
    "AllexPenSpin-Gym-Linear-v0": {"coupling_mode": "linear"},
    # Plays the clips in order, each from its first frame.
    "AllexPenSpin-Gym-Play-v0": {"obs_noise": False, "fixed_start_frame": 0},
}
# Spins in both directions, tilted axes, and hold. Every episode tracks one clip and truncates at its last frame.
# Episodes that start inside a clip already hold the pen.
_MULTI_AXIS_DIR = paths.REPO_ROOT / "data" / "allex_pen_spin_augmented"
MULTI_AXIS_OPTIONS: dict = {"clip_names": "multi_axis", "clip_dir": _MULTI_AXIS_DIR, "start_states": _MULTI_AXIS_DIR / FILE_NAME}
MULTI_AXIS_TASKS: dict[str, dict] = {
    "AllexPenSpin-MultiAxis-Gym-v0": {**MULTI_AXIS_OPTIONS},
    "AllexPenSpin-MultiAxis-Gym-Play-v0": {**MULTI_AXIS_OPTIONS, "obs_noise": False, "fixed_start_frame": 0},
}
REACTIVE_ENTRY_POINT = "allex_pen_spin.backends.gym_env.reactive_env:AllexReactiveGymEnv"
REACTIVE_TASKS: dict[str, dict] = reactive_tasks("Gym")


def register(backend: str | None = None) -> None:
    """Register the tasks with Gymnasium. JAXBL passes the name of the selected backend."""
    if backend not in (None, "gymnasium"):
        return
    import gymnasium as gym

    tables = (
        (ENTRY_POINT, TASKS | MULTI_AXIS_TASKS),
        (REACTIVE_ENTRY_POINT, REACTIVE_TASKS),
    )
    for entry_point, tasks in tables:
        for task_id, kwargs in tasks.items():
            if task_id not in gym.registry:
                gym.register(id=task_id, entry_point=entry_point, kwargs=dict(kwargs))
