"""Atomic FlashSAC checkpoint store and ``run.json`` metadata helpers.

Persists checkpoints in the exact ``arrays.npy`` + ``tree.pkl`` format expected by
``jaxbl.FlashSAC`` (``init_params`` / ``init_actor_params``), ``allex_pen_spin.viz.eval_policy``
(``load_flashsac_policy``), and ``scripts/train_blind_dagger.py``, without importing anything
from ``jax-baseline``'s ``experiments`` package.
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax
import numpy as np

from jaxbl.core.checkpoint_store import CheckpointStore


def resolve_checkpoint_dir(path: str | os.PathLike[str]) -> Path:
    """Resolve a checkpoint directory, accepting either ``<run_dir>`` or ``<run_dir>/params``."""
    raw = Path(path).expanduser()
    if (raw / "tree.pkl").is_file() and (raw / "arrays.npy").is_file():
        return raw
    if (raw / "params" / "tree.pkl").is_file() and (raw / "params" / "arrays.npy").is_file():
        return raw / "params"
    return raw


class FileCheckpointStore(CheckpointStore):
    """Atomic pytree checkpoint store writing ``arrays.npy`` + ``tree.pkl``."""

    def save(self, path: str | os.PathLike[str], state: Any) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        host_state = jax.device_get(state)
        structure = jax.tree_util.tree_map(lambda _leaf: 0, host_state)
        arrays_tmp: str | None = None
        tree_tmp: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target, prefix=".arrays.npy.", suffix=".tmp", delete=False
            ) as handle:
                arrays_tmp = handle.name
                for leaf in jax.tree_util.tree_leaves(host_state):
                    np.save(handle, np.asarray(leaf), allow_pickle=False)

            with tempfile.NamedTemporaryFile(
                dir=target, prefix=".tree.pkl.", suffix=".tmp", delete=False
            ) as handle:
                tree_tmp = handle.name
                pickle.dump(structure, handle)

            os.replace(arrays_tmp, target / "arrays.npy")
            arrays_tmp = None
            os.replace(tree_tmp, target / "tree.pkl")
            tree_tmp = None
        finally:
            for tmp in (arrays_tmp, tree_tmp):
                if tmp is not None:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass

    def restore(self, path: str | os.PathLike[str]) -> Any:
        target = resolve_checkpoint_dir(path)
        tree_path = target / "tree.pkl"
        arrays_path = target / "arrays.npy"
        with tree_path.open("rb") as handle:
            structure = pickle.load(handle)

        leaves, treedef = jax.tree.flatten(structure)
        with arrays_path.open("rb") as handle:
            values = [np.load(handle, allow_pickle=False) for _ in leaves]
        return jax.tree.unflatten(treedef, values)


def write_run_metadata(run_dir: str | os.PathLike[str], metadata: Mapping[str, Any]) -> Path:
    """Atomically write ``run.json`` inside ``run_dir``."""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "run.json"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_dir,
            prefix=".run.json.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            json.dump(dict(metadata), handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return path


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_run_metadata(
    *,
    command: Sequence[str],
    arguments: Mapping[str, Any],
    actor_model: Mapping[str, Any],
    critic_model: Mapping[str, Any],
    training_env_info: Mapping[str, Any],
    evaluation_env_info: Mapping[str, Any] | None = None,
    shared_evaluation_env: bool = False,
    algorithm_parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``run.json`` payload compatible with ``allex_pen_spin.viz.eval_policy``.

    Note that ``models.actor_model`` and ``models.critic_model`` intentionally hold only
    the canonical architecture keys (``type``, ``blocks``, ``activation``, ``embedding_mode``)
    so both the NumPy and Flax inference backends of ``load_flashsac_policy`` parse them cleanly.
    """
    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "command": list(command),
        "working_directory": str(Path.cwd()),
        "arguments": _json_safe(dict(arguments)),
        "algorithm_parameters": _json_safe(dict(algorithm_parameters or {})),
        "models": {
            "actor_model": _json_safe(dict(actor_model)),
            "critic_model": _json_safe(dict(critic_model)),
        },
        "environments": {
            "training": [_json_safe(dict(training_env_info))],
            "evaluation": (
                None if evaluation_env_info is None else _json_safe(dict(evaluation_env_info))
            ),
        },
        "evaluation": {
            "mode": "frozen_policy",
            "shared_training_environment": bool(shared_evaluation_env),
        },
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "devices": [
                {"platform": d.platform, "kind": d.device_kind, "id": d.id} for d in jax.devices()
            ],
            "environment_variables": {
                k: os.environ[k]
                for k in (
                    "JAX_PLATFORMS",
                    "CUDA_VISIBLE_DEVICES",
                    "XLA_PYTHON_CLIENT_PREALLOCATE",
                    "XLA_PYTHON_CLIENT_MEM_FRACTION",
                    "MUJOCO_GL",
                )
                if k in os.environ
            },
        },
    }


__all__ = [
    "FileCheckpointStore",
    "build_run_metadata",
    "resolve_checkpoint_dir",
    "write_run_metadata",
]
