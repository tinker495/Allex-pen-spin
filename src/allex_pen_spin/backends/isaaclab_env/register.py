"""Lazy Gym registrations for Isaac Lab's parse_env_cfg."""

ENGINES = ("Newton", "PhysX")
MIMIC_VARIANTS = ("", "MultiAxis")


def _mimic_factory(engine, variant, play):
    # parse_env_cfg inspects the callable before invoking it. Keep Kit imports
    # inside this function's returned factory, even for registry enumeration.
    def make():
        from .env_cfg import registered_mimic_cfg

        return registered_mimic_cfg(engine, variant, play)

    return make


def _reactive_factory(engine, variant, play):
    # parse_env_cfg inspects the callable before invoking it. Keep Kit imports
    # inside this function's returned factory, even for registry enumeration.
    def make():
        from .spin_cfg import registered_cfg

        return registered_cfg(engine, variant, play)

    return make


def register(backend: str | None = None) -> None:
    if backend not in (None, "isaaclab"):
        return
    import gymnasium as gym

    from allex_pen_spin.backends.gym_env.reactive_tasks import VARIANTS

    for engine in ENGINES:
        for play in (False, True):
            for variant in MIMIC_VARIANTS:
                prefix = f"{variant}-" if variant else ""
                task = f"AllexPenSpin-{prefix}IsaacLab-{engine}{'-Play' if play else ''}-v0"
                if task in gym.registry:
                    continue
                if variant:
                    factory = _mimic_factory(engine, variant, play)
                else:
                    factory = f"{__package__}.env_cfg:{engine.lower()}{'_play' if play else ''}"
                gym.register(
                    id=task,
                    entry_point=f"{__package__}.env_cfg:PenSpinEnv",
                    disable_env_checker=True,
                    kwargs={"env_cfg_entry_point": factory},
                )
            for variant in VARIANTS:
                task = f"AllexPenSpin-{variant}-IsaacLab-{engine}{'-Play' if play else ''}-v0"
                if task in gym.registry:
                    continue
                gym.register(
                    id=task,
                    entry_point=f"{__package__}.env_cfg:PenSpinEnv",
                    disable_env_checker=True,
                    kwargs={"env_cfg_entry_point": _reactive_factory(engine, variant, play)},
                )
