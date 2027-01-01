"""Task IDs and serialized environment options shared by recipes and simulator adapters."""

import json
from collections.abc import Mapping
from typing import Any

# Only deterministic hardware conditions are exposed by release recipes and evaluation.
HARDWARE_PRESETS = ("nominal", "allex_low_grip", "geared_low_grip", "geared_nominal")

# Canonical mapping from backend-agnostic logical task names to backend-specific Gym registry IDs.
# Every simulator backend (mjlab, gymnasium, isaaclab/Newton) implements the exact same logical
# environment contract — only the physics backend changes.
TASK_BACKEND_ENV_IDS: dict[str, dict[str, str]] = {
    "mimic": {
        "mjlab": "AllexPenSpin-MultiAxis-Mjlab-v0",
        "gymnasium": "AllexPenSpin-MultiAxis-Gym-v0",
        "isaaclab": "AllexPenSpin-MultiAxis-IsaacLab-Newton-v0",
    },
    "mimic_base": {
        "mjlab": "AllexPenSpin-Mjlab-v0",
        "gymnasium": "AllexPenSpin-Gym-v0",
        "isaaclab": "AllexPenSpin-IsaacLab-Newton-v0",
    },
    "blind": {
        "mjlab": "AllexPenSpin-Blind-Mjlab-v0",
        "gymnasium": "AllexPenSpin-Blind-Gym-v0",
        "isaaclab": "AllexPenSpin-Blind-IsaacLab-Newton-v0",
    },
    "blind_cradle_hub": {
        "mjlab": "AllexPenSpin-BlindCradleHub-Mjlab-v0",
        "gymnasium": "AllexPenSpin-BlindCradleHub-Gym-v0",
        "isaaclab": "AllexPenSpin-BlindCradleHub-IsaacLab-Newton-v0",
    },
}


def resolve_task_env_id(task_or_env: str, backend: str = "mjlab") -> str:
    """Resolve a backend-agnostic task name (or explicit Gym ID) for ``backend``."""
    canonical_backend = "gymnasium" if backend == "gym" else backend
    if canonical_backend not in ("mjlab", "gymnasium", "isaaclab"):
        raise ValueError(f"Unsupported backend {backend!r}; expected mjlab, gymnasium, or isaaclab")
    key = task_or_env.strip().lower()
    if key in TASK_BACKEND_ENV_IDS:
        return TASK_BACKEND_ENV_IDS[key][canonical_backend]
    # Also accept any explicit Gym ID (e.g. custom test IDs or Play variants) unchanged.
    return task_or_env


# The motion data of a Mimic task, which every backend can exchange without registering another task.
MOTION_OPTION_KEYS: tuple[str, ...] = ("clip_names", "clip_dir", "start_states", "fixed_clip", "fixed_start_frame")
# Fields of ``ReactiveOptions`` that the blind reactive tasks of every backend take.
REACTIVE_OPTION_KEYS: tuple[str, ...] = ("dr_spec",)


def with_env_kwargs(env_id: str, env_kwargs: Mapping[str, Any]) -> str:
    """``env_id`` followed by ``?`` and the options as JSON, or unchanged without options.

    The options travel with the ID, so that ``run.json`` names the whole environment and whoever builds it from that
    ID gets the same one.
    """
    if not env_kwargs:
        return env_id
    base, own = split_env_id(env_id)
    return f"{base}?{json.dumps(own | dict(env_kwargs), sort_keys=True, separators=(',', ':'))}"


def split_env_id(env_id: str) -> tuple[str, dict[str, Any]]:
    """The registry ID and the options of an ID from :func:`with_env_kwargs`."""
    base, _, options = env_id.partition("?")
    return base, json.loads(options) if options else {}
