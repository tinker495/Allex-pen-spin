"""TensorBoard logger and progress adapters implementing ``jaxbl`` runtime protocols."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from jaxbl.core.hparams import add_hparams
from jaxbl.core.runtime_adapters import LoggerRun, NoOpProgress

from .checkpoint import write_run_metadata


def create_run_directory(
    local_dir: str | os.PathLike[str],
    experiment_name: str,
    run_name: str,
    *,
    exact_dir: bool = False,
) -> Path:
    """Create either an exact run directory or a uniquely numbered ``<run_name>_NN`` directory."""
    base = Path(local_dir)
    if exact_dir:
        base.mkdir(parents=True, exist_ok=True)
        return base

    parent = base / experiment_name
    max_run_id = 0
    if parent.exists():
        for path in parent.glob(f"{run_name}_[0-9]*"):
            prefix, _, ext = path.name.rpartition("_")
            if prefix == run_name and ext.isdigit():
                max_run_id = max(max_run_id, int(ext))
    while True:
        max_run_id += 1
        candidate = parent / f"{run_name}_{max_run_id:02d}"
        try:
            candidate.mkdir(parents=True)
            return candidate
        except FileExistsError:
            continue


def _to_scalar(value: Any) -> float:
    arr = np.asarray(value)
    return float(arr.item()) if arr.ndim == 0 else float(arr.mean())


def _filter_hparams(hparam_dict: Mapping[str, Any]) -> dict[str, int | float | str | bool]:
    clean: dict[str, int | float | str | bool] = {}
    for key, value in hparam_dict.items():
        if isinstance(value, (bool, int, float, str)):
            clean[str(key)] = value
        elif isinstance(value, np.generic) and isinstance(value.item(), (bool, int, float, str)):
            clean[str(key)] = value.item()
    return clean


class TensorboardRun(LoggerRun):
    """Concrete ``jaxbl.core.runtime_adapters.LoggerRun`` backed by TensorBoard."""

    def __init__(self, run_dir: str | os.PathLike[str], extra_hparams: Mapping[str, Any] | None = None):
        self.dir = str(Path(run_dir))
        self._extra_hparams = {} if extra_hparams is None else dict(extra_hparams)
        self._writer: SummaryWriter | None = SummaryWriter(log_dir=self.dir)

    def _ensure_writer(self) -> SummaryWriter:
        if self._writer is None:
            self._writer = SummaryWriter(log_dir=self.dir)
        return self._writer

    def log_param(self, hparam_dict: dict[str, Any]) -> None:
        merged = _filter_hparams({**hparam_dict, **self._extra_hparams})
        if not merged:
            return
        writer = self._ensure_writer()
        writer.add_hparams(merged, {"hparam/_init": 0.0}, run_name=".")

    def log_metric(self, key: str, value: Any, step: int | None = None) -> None:
        writer = self._ensure_writer()
        writer.add_scalar(key, _to_scalar(value), global_step=step)

    def log_histogram(self, key: str, value: Any, step: int | None = None) -> None:
        writer = self._ensure_writer()
        writer.add_histogram(key, np.asarray(value), global_step=step)

    def declare_multiline_layout(self, eps: Iterable[float]) -> None:
        eps_list = list(eps)
        if not eps_list:
            return
        layout = {
            "rollout": {
                leaf: [
                    "Multiline",
                    [f"rollout/{leaf}/eps{e:.2f}" for e in eps_list] + [f"rollout/{leaf}"],
                ]
                for leaf in ("episode_reward", "original_reward", "episode_length", "timeout_rate")
            }
        }
        self._ensure_writer().add_custom_scalars(layout)

    def get_local_path(self, path: str) -> str:
        return os.path.join(self.dir, path)

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.flush()
            writer.close()


class TensorboardLogger:
    """Context-managed TensorBoard logger matching ``TrainingSession``'s ``logger_factory`` contract."""

    def __init__(
        self,
        run_name: str,
        experiment_name: str,
        local_dir: str | None,
        agent: Any | None,
        *,
        exact_dir: bool = False,
        extra_hparams: Mapping[str, Any] | None = None,
        run_metadata: Mapping[str, Any] | Callable[[Any], Mapping[str, Any]] | None = None,
    ):
        self.run_name = run_name
        self.experiment_name = experiment_name
        base_dir = local_dir or "."
        self.local_dir = str(
            create_run_directory(base_dir, experiment_name, run_name, exact_dir=exact_dir)
        )
        self.run = TensorboardRun(self.local_dir, extra_hparams=extra_hparams)

        metadata = run_metadata(agent) if callable(run_metadata) else run_metadata
        if metadata is not None:
            write_run_metadata(self.local_dir, metadata)
        if agent is not None:
            self.log_hparams(agent)

    def log_hparams(self, agent_or_hparams: Any) -> None:
        if agent_or_hparams is None:
            return
        if isinstance(agent_or_hparams, Mapping):
            self.run.log_param(dict(agent_or_hparams))
        else:
            add_hparams(agent_or_hparams, self.run)

    def __enter__(self) -> TensorboardRun:
        return self.run

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.run.flush()
        self.run.close()
        return False

    def close(self) -> None:
        self.run.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def make_logger_factory(
    *,
    exact_dir: bool = False,
    extra_hparams: Mapping[str, Any] | None = None,
    run_metadata: Mapping[str, Any] | Callable[[Any], Mapping[str, Any]] | None = None,
) -> Callable[[str, str, str | None, Any | None], TensorboardLogger]:
    """Build a ``logger_factory`` callable accepted by ``FlashSAC.learn(...)``."""

    def factory(
        run_name: str,
        experiment_name: str,
        local_dir: str | None,
        agent: Any | None,
    ) -> TensorboardLogger:
        return TensorboardLogger(
            run_name,
            experiment_name,
            local_dir,
            agent,
            exact_dir=exact_dir,
            extra_hparams=extra_hparams,
            run_metadata=run_metadata,
        )

    return factory


def make_progress_factory(*, enabled: bool = True) -> Callable[..., Any]:
    """Return a ``progress_factory`` using ``tqdm.auto.trange`` when enabled or ``NoOpProgress``."""
    if not enabled:
        return lambda *args, **_kwargs: NoOpProgress(*args)

    def progress(*args: Any, **kwargs: Any) -> Any:
        try:
            from tqdm.auto import trange
        except ImportError:
            return NoOpProgress(*args)
        return trange(*args, **kwargs)

    return progress


__all__ = [
    "TensorboardLogger",
    "TensorboardRun",
    "create_run_directory",
    "make_logger_factory",
    "make_progress_factory",
]
