"""ALLEX training API. Load simulator and learner dependencies only when requested."""

from importlib import import_module

from .recipes import (
    PIPELINE_RECIPE_PATHS,
    DAggerRecipe,
    FlashSACRecipe,
    Recipe,
    apply_recipe_overrides,
    load_recipe,
    make_optimizer_factory,
)
from .tasks import TASK_BACKEND_ENV_IDS, resolve_task_env_id

_RUNTIME_MODULES = {
    "FileCheckpointStore": "checkpoint",
    "build_run_metadata": "checkpoint",
    "resolve_checkpoint_dir": "checkpoint",
    "write_run_metadata": "checkpoint",
    "AllexEnvAdapter": "env_adapter",
    "AllexGymSingleEnv": "env_adapter",
    "AllexGymVectorizedEnv": "env_adapter",
    "IsaacLabVectorizedEnv": "env_adapter",
    "MjlabSingleEnv": "env_adapter",
    "MjlabVectorizedEnv": "env_adapter",
    "normalize_observation": "env_adapter",
    "normalize_observation_space": "env_adapter",
    "Actor": "flashsac_model",
    "Critic": "flashsac_model",
    "Encoder": "flashsac_model",
    "FlashSACNetworkConfig": "flashsac_model",
    "UnitBatchNorm": "flashsac_model",
    "make_flashsac_model_builder": "flashsac_model",
    "TensorboardLogger": "logger",
    "TensorboardRun": "logger",
    "create_run_directory": "logger",
    "make_logger_factory": "logger",
    "make_progress_factory": "logger",
    "DeviceMixedReplayBuffer": "replay",
    "FlashbaxDeviceReplayBuffer": "replay",
    "NumpyMixedReplayBuffer": "replay",
    "NumpyReplayBuffer": "replay",
    "make_allex_replay_factory": "replay",
}


def __getattr__(name: str):
    if name not in _RUNTIME_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_RUNTIME_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "PIPELINE_RECIPE_PATHS",
    "TASK_BACKEND_ENV_IDS",
    "Actor",
    "AllexEnvAdapter",
    "AllexGymSingleEnv",
    "AllexGymVectorizedEnv",
    "Critic",
    "DAggerRecipe",
    "DeviceMixedReplayBuffer",
    "Encoder",
    "FileCheckpointStore",
    "FlashSACNetworkConfig",
    "FlashSACRecipe",
    "FlashbaxDeviceReplayBuffer",
    "IsaacLabVectorizedEnv",
    "MjlabSingleEnv",
    "MjlabVectorizedEnv",
    "NumpyMixedReplayBuffer",
    "NumpyReplayBuffer",
    "Recipe",
    "TensorboardLogger",
    "TensorboardRun",
    "UnitBatchNorm",
    "apply_recipe_overrides",
    "build_run_metadata",
    "create_run_directory",
    "load_recipe",
    "make_allex_replay_factory",
    "make_flashsac_model_builder",
    "make_logger_factory",
    "make_optimizer_factory",
    "make_progress_factory",
    "normalize_observation",
    "normalize_observation_space",
    "resolve_checkpoint_dir",
    "resolve_task_env_id",
    "write_run_metadata",
]
