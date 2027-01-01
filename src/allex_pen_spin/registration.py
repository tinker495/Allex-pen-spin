"""JAXBL plugin entry point. Import only the selected backend, after simulator startup."""


def register_all(backend: str) -> None:
    """Register tracking and reactive tasks once per registry, including both Isaac engines."""
    if backend in ("gym", "gymnasium"):
        from .backends.gym_env import register
    elif backend == "mjlab":
        from .backends.mjlab_env import register
    elif backend == "isaaclab":
        from .backends.isaaclab_env import register
    else:
        return
    register()
