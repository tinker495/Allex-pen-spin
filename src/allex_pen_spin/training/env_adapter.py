"""Self-contained ``jaxbl.core.env_protocols.EnvAdapter`` for Allex environments.

Supports:
- ``mjlab``: GPU zero-copy DLPack Torch<->JAX stepping, terminal observation capture across
  partial resets, native ``info["log"]`` metric aggregation, and full ``evaluation_context()``
  state preservation for ``reuse_for_eval=True``.
- ``gymnasium``: Single env and vectorized ``SyncVectorEnv`` with terminal observation capture
  and automatic Box action rescaling to ``[-1, 1]``.
- ``isaaclab``: Lazy import (never loads Isaac Sim / Kit unless requested), hooks ``_reset_idx``
  for terminal observation capture, and supports GPU DLPack ``jax_arrays=True``.

Automatically registers Allex tasks via ``allex_pen_spin.registration.register_all(...)`` and maps
``{"actor": ..., "critic": ...}`` / ``{"policy": ..., "critic": ...}`` observations cleanly to
``{"actor_obs": ..., "critic_obs": ...}`` (or ``{"unified_obs": ..., "critic_obs": ...}`` when
``share_actor_obs=True``).

Zero imports from ``jax-baseline``'s ``env_builder`` package.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import fields
from functools import lru_cache, partial
from typing import Any, Literal

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from jaxbl.core.env_protocols import (
    EnvAdapter,
    EnvInfo,
    EvaluationContextEnv,
    Observation,
    ObservationSpace,
    PreparedEnvSpec,
    SingleEnv,
    VectorizedEnv,
    VectorizedEvalEnv,
    make_env_info,
)
from jaxbl.core.runtime_adapters import MetricLogger, MetricTotalLogger

from ..registration import register_all
from .tasks import (
    MOTION_OPTION_KEYS,
    REACTIVE_OPTION_KEYS,
    TASK_BACKEND_ENV_IDS,
    resolve_task_env_id,
    split_env_id,
    with_env_kwargs,
)

BackendName = Literal["mjlab", "gymnasium", "isaaclab"]


def _set_motion_options(command: Any, env_kwargs: Mapping[str, Any], env_id: str) -> None:
    """Apply options to the motion command of a registered mjlab or Isaac Lab task, which takes no keyword arguments."""
    if not env_kwargs:
        return
    if command is None or (unknown := sorted(set(env_kwargs) - set(MOTION_OPTION_KEYS))):
        allowed = f"only Mimic tasks take {MOTION_OPTION_KEYS}"
        raise ValueError(f"{env_id} cannot apply {sorted(env_kwargs) if command is None else unknown}: {allowed}")
    for name, value in env_kwargs.items():
        setattr(command, name, value)


# ==================================================================================================
# Observation & Metric Normalization Helpers
# ==================================================================================================
def _check_reactive_options(env_kwargs: Mapping[str, Any], env_id: str) -> None:
    if unknown := sorted(set(env_kwargs) - set(REACTIVE_OPTION_KEYS)):
        allowed = f"blind reactive tasks take {REACTIVE_OPTION_KEYS}, only Mimic tasks take {MOTION_OPTION_KEYS}"
        raise ValueError(f"{env_id} cannot apply {unknown}: {allowed}")


def _with_mjlab_env_kwargs(cfg: Any, env_kwargs: Mapping[str, Any], env_id: str) -> Any:
    """``cfg`` of an mjlab task with the options of its ID applied."""
    spin = cfg.commands.get("spin")
    if not env_kwargs or spin is None:
        _set_motion_options(cfg.commands.get("motion"), env_kwargs, env_id)
        return cfg
    _check_reactive_options(env_kwargs, env_id)
    from ..backends.mjlab_env.reactive_cfg import make_reactive_env_cfg

    # Events and terms depend on the options, so the configuration is built again.
    options = {item.name: getattr(spin.options, item.name) for item in fields(spin.options)}
    return make_reactive_env_cfg(**(options | dict(env_kwargs)))


def _set_isaaclab_env_kwargs(cfg: Any, env_kwargs: Mapping[str, Any], env_id: str) -> None:
    spin = getattr(cfg.commands, "spin", None)
    if not env_kwargs or spin is None:
        _set_motion_options(getattr(cfg.commands, "motion", None), env_kwargs, env_id)
        return
    _check_reactive_options(env_kwargs, env_id)
    from ..core.dr_spec import resolve_dr_spec

    if "dr_spec" in env_kwargs:
        spec = resolve_dr_spec(env_kwargs["dr_spec"])
        spin.dr_spec, spin.enable_vanish_reappear = spec, spec.enable_vanish_reappear


def _to_numpy(value: Any) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        to_np = getattr(value, "numpy", None)
        if callable(to_np):
            value = to_np()
    arr = np.asarray(value)
    if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Observation leaf must be numeric, got dtype {arr.dtype}")
    return arr


def _children(value: Any) -> Mapping[str, Any] | None:
    children = getattr(value, "spaces", value)
    if isinstance(children, Mapping):
        return children
    if isinstance(children, tuple):
        return {str(i): child for i, child in enumerate(children)}
    return None


def _select_path(value: Any, path: str, kind: str) -> Any:
    cur = value
    for part in path.split("."):
        children = _children(cur)
        if children is None or part not in children:
            raise KeyError(f"{kind} path {path!r} not found at segment {part!r}")
        cur = children[part]
    return cur


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    children = _children(value)
    if children is None:
        return {prefix or "obs": value}
    out: dict[str, Any] = {}
    for k, child in children.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        out.update(_flatten(child, path))
    return out


def _role_leaves(
    value: Any,
    observation_key: str | None,
    share_actor_obs: bool,
    kind: str,
) -> dict[str, Any]:
    if observation_key:
        if share_actor_obs:
            raise ValueError("share_actor_obs cannot be combined with observation_key")
        value = _select_path(value, observation_key, kind)
        leaves = _flatten(value, observation_key)
        return {f"unified_{k}": v for k, v in sorted(leaves.items())}

    groups = _children(value)
    if groups is not None and groups and all(
        isinstance(k, str) and k.startswith(("unified_", "actor_", "critic_")) for k in groups
    ):
        return dict(sorted(groups.items()))

    actors = ({"actor", "policy"} & groups.keys()) if (groups is not None and "critic" in groups) else set()
    if not actors:
        if share_actor_obs:
            raise ValueError("share_actor_obs requires both actor/policy and critic observation groups")
        leaves = _flatten(value)
        return {f"unified_{k}": v for k, v in sorted(leaves.items())}

    if len(actors) != 1:
        raise ValueError("Ambiguous actor and policy groups; specify observation_key")
    actor_group = actors.pop()
    roles = {actor_group: "unified" if share_actor_obs else "actor", "critic": "critic"}
    selected: dict[str, Any] = {}
    assert groups is not None
    for group, child in groups.items():
        role = roles.get(group, "unified")
        leaves = _flatten(child, "" if group in roles else str(group))
        for k, leaf in leaves.items():
            name = f"{role}_{k}"
            if name in selected:
                raise ValueError(f"Duplicate normalized observation key {name!r}")
            selected[name] = leaf
    return dict(sorted(selected.items()))


def normalize_observation(
    obs: Any,
    *,
    observation_key: str | None = None,
    share_actor_obs: bool = False,
    array_converter: Callable[[Any], Any] | None = _to_numpy,
) -> Observation:
    """Map raw simulator observations to canonical ``actor_*`` / ``critic_*`` / ``unified_*`` dict."""
    leaves = _role_leaves(obs, observation_key, share_actor_obs, "Observation")
    if array_converter is None:
        return leaves
    return {k: array_converter(v) for k, v in leaves.items()}


def normalize_observation_space(
    space: Any,
    *,
    observation_key: str | None = None,
    share_actor_obs: bool = False,
) -> ObservationSpace:
    """Map a Gymnasium / Dict observation space to ``{role_key: [dim, ...]}``."""
    leaves = _role_leaves(space, observation_key, share_actor_obs, "ObservationSpace")
    return {k: [int(d) for d in getattr(v, "shape", v)] for k, v in leaves.items()}


def _flatten_metric_leaves(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name or name.startswith("_"):
            continue
        key = f"{prefix}/{name}" if prefix else name
        if isinstance(value, Mapping):
            out.update(_flatten_metric_leaves(value, key))
        else:
            out[key] = value
    return out


class _EnvMetricAccumulator:
    """Accumulates simulator scalar diagnostics on producing device and flushes at log intervals.

    For tasks that follow a clip, it also scores the finished episodes: which share reached the end without a failure,
    apart for those that began on the first frame, as a deployed hand does, and those that began inside the clip.
    """

    SCORES = ("Episode_Score/first_frame_completed", "Episode_Score/mid_clip_completed")

    def __init__(self) -> None:
        self._sums: dict[tuple[str, ...], Any] = {}
        self._weights: dict[tuple[str, ...], int] = {}
        self._finished: tuple[Any, ...] | None = None  # Per worker, of the latest step.
        self._episodes: list[Any] = [0, 0, 0, 0]  # Episodes and completed ones, for each of ``SCORES``.

    def finish_episodes(self, start_steps: Any, terminated: Any, truncated: Any) -> None:
        """Note which workers end an episode in this step. ``start_steps`` are the first clip frames, None without clips."""
        self.count_episodes()
        if start_steps is None:
            return
        first, inside, completed = start_steps <= 0, start_steps > 0, truncated & ~terminated
        done = terminated | truncated
        self._finished = done & first, completed & first, done & inside, completed & inside

    def count_episodes(self, active: Any = None) -> None:
        """Count the noted episodes of the ``active`` workers, by default of all."""
        if self._finished is None:
            return
        finished, self._finished = self._finished, None
        if active is not None:
            mask = np.asarray(active, dtype=bool)
            if not isinstance(finished[0], np.ndarray):
                mask = finished[0].new_tensor(mask)
            finished = tuple(row & mask for row in finished)
        self._episodes = [total + row.sum() for total, row in zip(self._episodes, finished, strict=True)]

    def add_batch(self, names: tuple[str, ...], values: Any, weight: int = 1) -> None:
        if not names or weight < 1:
            return
        scaled = values if weight == 1 else values * weight
        if names in self._sums:
            self._sums[names] = self._sums[names] + scaled
            self._weights[names] += weight
        else:
            self._sums[names] = scaled
            self._weights[names] = weight

    def add_scalars(self, scalars: Mapping[str, Any], weight: int = 1) -> None:
        leaves = _flatten_metric_leaves(scalars)
        if not leaves:
            return
        names: list[str] = []
        vals: list[float] = []
        for k, v in leaves.items():
            arr = _to_numpy(v)
            if arr.size == 0:
                continue
            val = float(arr.mean())
            if math.isfinite(val):
                names.append(k)
                vals.append(val)
        if names:
            self.add_batch(tuple(names), np.asarray(vals, dtype=np.float64), weight=weight)

    def log(self, logger: MetricLogger, steps: int | None, namespace: str) -> None:
        totals: dict[str, float] = {}
        weights: dict[str, int] = {}
        for names, packed in self._sums.items():
            values = _to_numpy(packed)
            if not np.isfinite(values).all():
                continue
            w = self._weights[names]
            for name, val in zip(names, values, strict=True):
                totals[name] = totals.get(name, 0.0) + float(val)
                weights[name] = weights.get(name, 0) + w
        episodes = [int(_to_numpy(count)) for count in self._episodes]
        for name, count, completed in zip(self.SCORES, episodes[::2], episodes[1::2], strict=True):
            if count:
                totals[name], weights[name] = float(completed), count
        for name, total in totals.items():
            if isinstance(logger, MetricTotalLogger):
                logger.log_metric_total(f"{namespace}/{name}", total, weights[name])
            else:
                logger.log_metric(f"{namespace}/{name}", total / weights[name], steps)
        self._sums.clear()
        self._weights.clear()
        self._episodes = [0, 0, 0, 0]


# ==================================================================================================
# Gymnasium Backend (SingleEnv & VectorizedEnv)
# ==================================================================================================
def _rescale_unit_action_space(env: gym.Env) -> gym.Env:
    act_space = env.action_space
    if not isinstance(act_space, spaces.Box):
        return env
    if not (np.isfinite(act_space.low).all() and np.isfinite(act_space.high).all()):
        return env
    if np.allclose(act_space.low, -1.0) and np.allclose(act_space.high, 1.0):
        return env
    unit = np.ones(act_space.shape, dtype=act_space.dtype)
    return gym.wrappers.RescaleAction(env, min_action=-unit, max_action=unit)


class AllexGymSingleEnv(SingleEnv):
    """Single Gymnasium environment adapter satisfying ``jaxbl`` ``SingleEnv`` + ``EvaluationContextEnv``."""

    def __init__(
        self,
        env: gym.Env,
        *,
        env_id: str,
        seed: int | None = None,
        observation_key: str | None = None,
        share_actor_obs: bool = False,
    ):
        self.env = _rescale_unit_action_space(env)
        self._env_id = env_id
        self._seed = seed
        self._observation_key = observation_key
        self._share_actor_obs = share_actor_obs
        self._metrics = _EnvMetricAccumulator()
        self.action_space = self.env.action_space
        self._obs_space_dict = normalize_observation_space(
            self.env.observation_space,
            observation_key=observation_key,
            share_actor_obs=share_actor_obs,
        )
        self.observation_space = spaces.Dict(
            {
                k: spaces.Box(-np.inf, np.inf, shape=tuple(shape), dtype=np.float32)
                for k, shape in self._obs_space_dict.items()
            }
        )
        if seed is not None:
            self.action_space.seed(seed)
            self.env.observation_space.seed(seed)
        self._first_reset = True

    @property
    def unwrapped(self) -> Any:
        return self.env.unwrapped

    @property
    def env_info(self) -> EnvInfo:
        action_shape = [int(self.action_space.shape[0])]
        return make_env_info(
            observation_space=self._obs_space_dict,
            action_size=action_shape,
            action_type="continuous",
            env_id=self._env_id,
            env_type="gymnasium",
            worker_num=1,
            core_env_type="SingleEnv",
            seed=self._seed,
            backend="gymnasium",
            seed_rule="reset seed on first reset",
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        use_seed = self._seed if (seed is None and self._first_reset) else seed
        self._first_reset = False
        obs, info = self.env.reset(seed=use_seed, options=options)
        norm = normalize_observation(
            obs,
            observation_key=self._observation_key,
            share_actor_obs=self._share_actor_obs,
        )
        return {k: v.astype(np.float32, copy=False) for k, v in norm.items()}, info

    def step(self, action: Any) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32).reshape(self.action_space.shape)
        start_steps = getattr(self.env.unwrapped, "start_steps", None)
        obs, reward, terminated, truncated, info = self.env.step(act)
        self._metrics.finish_episodes(start_steps, np.array([bool(terminated)]), np.array([bool(truncated)]))
        if isinstance(info, Mapping) and isinstance(info.get("log"), Mapping):
            self._metrics.add_scalars(info["log"])
        norm = normalize_observation(
            obs,
            observation_key=self._observation_key,
            share_actor_obs=self._share_actor_obs,
        )
        return (
            {k: v.astype(np.float32, copy=False) for k, v in norm.items()},
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        metrics = self._metrics
        inner = self.env.unwrapped
        ctx = inner.evaluation_context() if isinstance(inner, EvaluationContextEnv) else nullcontext()
        with ctx:
            if hasattr(inner, "start_evaluation"):
                inner.start_evaluation()
            self._metrics = _EnvMetricAccumulator()
            try:
                yield
            finally:
                self._metrics = metrics

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        self._metrics.count_episodes(active)
        if flush:
            self._metrics.log(logger, steps, namespace)

    def render(self) -> Any:
        return self.env.render()

    def close(self) -> None:
        self.env.close()


class AllexGymVectorizedEnv(VectorizedEvalEnv):
    """Vectorized Gymnasium adapter with exact same-step terminal observation capture."""

    def __init__(
        self,
        make_env_fn: Callable[[int | None], gym.Env],
        *,
        env_id: str,
        num_workers: int,
        seed: int | None = None,
        observation_key: str | None = None,
        share_actor_obs: bool = False,
    ):
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        self._env_id = env_id
        self.worker_num = int(num_workers)
        self._seed = seed
        self._observation_key = observation_key
        self._share_actor_obs = share_actor_obs
        self._closed = False
        self._pending: tuple[Observation, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
        self._metrics = _EnvMetricAccumulator()

        def _make_one(rank: int) -> Callable[[], gym.Env]:
            worker_seed = None if seed is None else seed + rank

            def _thunk() -> gym.Env:
                env = _rescale_unit_action_space(make_env_fn(worker_seed))
                if worker_seed is not None:
                    env.action_space.seed(worker_seed)
                    env.observation_space.seed(worker_seed)
                return env

            return _thunk

        self._vec = gym.vector.SyncVectorEnv(
            [_make_one(i) for i in range(self.worker_num)],
            autoreset_mode=gym.vector.AutoresetMode.DISABLED,
        )
        self.action_space = self._vec.single_action_space
        self.observation_space = normalize_observation_space(
            self._vec.single_observation_space,
            observation_key=observation_key,
            share_actor_obs=share_actor_obs,
        )
        self.env_info: EnvInfo = make_env_info(
            observation_space=self.observation_space,
            action_size=[int(self.action_space.shape[0])],
            action_type="continuous",
            env_id=env_id,
            env_type="gymnasium",
            worker_num=self.worker_num,
            core_env_type="VectorizedEnv",
            seed=seed,
            backend="gymnasium",
            seed_rule="seed + worker_index",
            autoreset_steps=False,
        )
        self._obs: Observation = {}
        self.reset(seed=seed)

    def _normalize_batch(self, raw_obs: Any) -> Observation:
        norm = normalize_observation(
            raw_obs,
            observation_key=self._observation_key,
            share_actor_obs=self._share_actor_obs,
        )
        return {k: v.astype(np.float32, copy=False) for k, v in norm.items()}

    def get_info(self) -> EnvInfo:
        return self.env_info

    def current_obs(self) -> Observation:
        return self._obs

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._pending is not None:
            raise RuntimeError("reset() called while a step result is pending")
        self._metrics = _EnvMetricAccumulator()
        seeds = None if seed is None else [seed + i for i in range(self.worker_num)]
        raw_obs, info = self._vec.reset(seed=seeds)
        self._obs = self._normalize_batch(raw_obs)
        return self._obs, info

    def step(self, action: Any) -> None:
        if self._pending is not None:
            raise RuntimeError("step() called before collecting previous result via get_result()")
        act = np.asarray(action, dtype=np.float32).reshape((self.worker_num, *self.action_space.shape))
        start_steps = [getattr(env.unwrapped, "start_steps", None) for env in self._vec.envs]
        raw_obs, rewards, terminateds, truncateds, info = self._vec.step(act)
        terminal_obs = self._normalize_batch(raw_obs)
        rewards_arr = np.asarray(rewards, dtype=np.float32).reshape((self.worker_num,))
        term_arr = np.asarray(terminateds, dtype=bool).reshape((self.worker_num,))
        trunc_arr = np.asarray(truncateds, dtype=bool).reshape((self.worker_num,))
        done = term_arr | trunc_arr
        self._metrics.finish_episodes(None if start_steps[0] is None else np.concatenate(start_steps), term_arr, trunc_arr)

        if isinstance(info, Mapping) and isinstance(info.get("log"), Mapping):
            self._metrics.add_scalars(info["log"])

        # Preserve exact terminal observations in pending; immediately reset finished sub-envs for next action.
        if done.any():
            reset_obs, _ = self._vec.reset(options={"reset_mask": done})
            next_current = self._normalize_batch(reset_obs)
        else:
            next_current = terminal_obs

        self._pending = (terminal_obs, rewards_arr, term_arr, trunc_arr, info)
        self._obs = next_current

    def get_result(self) -> tuple[Observation, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        if self._pending is None:
            raise RuntimeError("get_result() called without a preceding step()")
        result, self._pending = self._pending, None
        return result

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """Evaluate the same starts every time. This needs an environment of its own, as it does not restore the state."""
        for worker, env in enumerate(self._vec.envs):
            if hasattr(env.unwrapped, "start_evaluation"):
                env.unwrapped.start_evaluation(worker, self.worker_num)
        yield

    def autoreset_mask(self, terminateds: Any, truncateds: Any, infos: Any) -> np.ndarray:
        del truncateds, infos
        return np.zeros(np.asarray(terminateds).shape, dtype=bool)

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        self._metrics.count_episodes(active)
        if flush:
            self._metrics.log(logger, steps, namespace)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._vec.close()


# ==================================================================================================
# Shared Torch <-> JAX DLPack Transfer Base (mjlab & isaaclab)
# ==================================================================================================
def _merge_reset_rows(
    successor: Observation,
    current: Observation,
    terminated: Any,
    truncated: Any,
    xp: Any = jnp,
) -> Observation:
    done = terminated | truncated
    return {
        k: xp.where(done.reshape(done.shape + (1,) * (v.ndim - 1)), current[k], v)
        for k, v in successor.items()
    }


_merge_reset_rows_jit = jax.jit(_merge_reset_rows)


class _StepPacket:
    """Packs multiple Torch tensors into one contiguous D2H transfer for CPU replay."""

    def __init__(self, structure: Any, specs: tuple[tuple[tuple[int, ...], Any], ...]):
        self.structure = structure
        self.fields: list[tuple[slice, tuple[int, ...], np.dtype]] = []
        self.nbytes = 0
        for shape, torch_dtype in specs:
            dtype = np.dtype(str(torch_dtype).removeprefix("torch."))
            start = (self.nbytes + 63) // 64 * 64
            self.nbytes = start + math.prod(shape) * dtype.itemsize
            self.fields.append((slice(start, self.nbytes), shape, dtype))

    @staticmethod
    @lru_cache(maxsize=64)
    def for_specs(structure: Any, specs: tuple[tuple[tuple[int, ...], Any], ...]) -> _StepPacket:
        return _StepPacket(structure, specs)

    @classmethod
    def download(
        cls,
        torch: Any,
        transition: tuple[Any, ...],
        *,
        done_rows: Any = None,
        reset: Callable[[], dict[str, Any]] | None = None,
    ) -> tuple[Any, Any]:
        if reset is not None:
            done_rows = transition[0]
        tensors, structure = jax.tree.flatten((transition, done_rows))
        specs = tuple((t.shape, t.dtype) for t in tensors)
        layout = cls.for_specs(structure, specs)
        packet = tensors[0].new_empty(layout.nbytes, dtype=torch.uint8)

        def write(fields: Sequence[tuple[slice, tuple[int, ...], np.dtype]], vals: Sequence[Any]) -> None:
            for (region, shape, _), val in zip(fields, vals, strict=True):
                packet[region].view(val.dtype).view(shape).copy_(val.detach())

        if reset is None:
            write(layout.fields, tensors)
        else:
            split = len(tensors) - len(done_rows)
            write(layout.fields[:split], tensors[:split])
            rows = structure.children()[1].flatten_up_to(reset())
            write(layout.fields[split:], rows)

        data = packet.cpu().numpy()
        return layout.structure.unflatten(
            data[region].view(dtype).reshape(shape) for region, shape, dtype in layout.fields
        )


class _TorchVectorizedEnv(VectorizedEvalEnv):
    """Shared Torch<->JAX DLPack & host-download bridge for mjlab and Isaac Lab."""

    env_info: EnvInfo

    def __init__(
        self,
        env: Any,
        torch: Any,
        *,
        observation_key: str | None = None,
        jax_arrays: bool = False,
        share_actor_obs: bool = False,
        capture_terminal_obs: bool = True,
    ):
        self.env = env
        self._torch = torch
        self.jax_arrays = bool(jax_arrays)
        self.capture_terminal_obs = bool(capture_terminal_obs)
        self.worker_num = int(env.num_envs)
        self._no_autoreset = jnp.zeros(self.worker_num, dtype=bool) if jax_arrays else None
        self._observation_key = observation_key
        self._share_actor_obs = share_actor_obs
        self._obs: Observation = {}
        self._pending: tuple[Observation, Any, Any, Any, dict[str, Any]] | None = None
        self._metrics = _EnvMetricAccumulator()
        self._closed = False
        # The task term that knows the clip frame on which an episode began. Tasks without clips have none.
        manager = getattr(env, "command_manager", None)
        terms = [manager.get_term(name) for name in manager.active_terms] if manager is not None else []
        self._clip_term = next((term for term in terms if hasattr(term, "start_steps")), None)

    def _start_steps(self) -> Any:
        """Copy for ``finish_episodes``, because a step may reset environments at once."""
        return None if self._clip_term is None else self._clip_term.start_steps.clone()

    def _start_evaluation(self) -> None:
        if self._clip_term is not None:
            self._clip_term.start_evaluation()

    def _describe(self, env_id: str, backend: str, seed: int | None, seed_rule: str) -> None:
        shape = tuple(int(d) for d in self.env.single_action_space.shape)
        self.action_space = spaces.Box(-1.0, 1.0, shape=shape, dtype=np.float32)
        self.observation_space: ObservationSpace = {
            k: [int(d) for d in v.shape[1:]] for k, v in self._obs.items()
        }
        self.env_info = make_env_info(
            observation_space=self.observation_space,
            action_size=list(shape),
            action_type="continuous",
            env_id=env_id,
            env_type=backend,
            worker_num=self.worker_num,
            core_env_type="VectorizedEnv",
            seed=seed,
            backend=backend,
            seed_rule=seed_rule,
            autoreset_steps=False,
        )

    def _clone(self, value: Any) -> Any:
        return value.detach().clone(memory_format=self._torch.contiguous_format)

    def _from_dlpack(self, tensor: Any) -> jax.Array:
        if tensor.is_cuda:
            with self._torch.cuda.device_of(tensor):
                return jax.dlpack.from_dlpack(tensor)
        return jax.dlpack.from_dlpack(tensor)

    def _transfer(
        self,
        obs: Mapping[str, Any],
        reward: Any = None,
        terminated: Any = None,
        truncated: Any = None,
        *,
        info: dict[str, Any] | None = None,
        done_rows: Mapping[str, Any] | None = None,
        reset: Callable[[], dict[str, Any]] | None = None,
    ) -> tuple[tuple[Observation, Any, Any, Any, dict[str, Any]], Observation | None]:
        if reward is not None:
            terminated = terminated.bool()
            truncated = truncated.bool()
        transition = (dict(obs), reward, terminated, truncated)
        if self.jax_arrays:
            transition = jax.tree.map(self._clone, transition)
            if reset is not None:
                done_rows = jax.tree.map(self._clone, reset())
            with jax.enable_x64():
                transition, done_rows = jax.tree.map(self._from_dlpack, (transition, done_rows))
                obs_out, rew_out, term_out, trunc_out = transition
                if done_rows is not None:
                    done_rows = _merge_reset_rows_jit(obs_out, done_rows, term_out, trunc_out)
        else:
            transition, done_rows = _StepPacket.download(
                self._torch, transition, done_rows=done_rows, reset=reset
            )
            obs_out, rew_out, term_out, trunc_out = transition
            if done_rows is not None:
                done_rows = _merge_reset_rows(obs_out, done_rows, term_out, trunc_out, xp=np)
        return (obs_out, rew_out, term_out, trunc_out, info or {}), done_rows

    def _selected(self, raw_obs: Any) -> dict[str, Any]:
        return normalize_observation(
            raw_obs,
            observation_key=self._observation_key,
            share_actor_obs=self._share_actor_obs,
            array_converter=None,
        )

    def _native_actions(self, action: Any) -> Any:
        if self._pending is not None:
            raise RuntimeError("step() called before collecting previous result via get_result()")
        if isinstance(action, jax.Array):
            actions = self._torch.from_dlpack(action)
        else:
            actions = self._torch.as_tensor(action)
        expected = (self.worker_num, *self.action_space.shape)
        if tuple(actions.shape) != expected:
            raise ValueError(f"Expected actions of shape {expected}, got {tuple(actions.shape)}")
        return actions.to(dtype=self._torch.float32, device=self.env.device)

    def _record_metrics(self, values: Mapping[str, Any] | None) -> None:
        if not values:
            return
        native: dict[Any, dict[str, Any]] = {}
        scalars: dict[str, Any] = {}
        for name, value in _flatten_metric_leaves(values).items():
            if not isinstance(value, self._torch.Tensor):
                scalars[name] = value
                continue
            if not value.numel() or value.is_complex():
                continue
            dev_map = native.setdefault(value.device, {})
            dev_map[name] = value.detach() if value.ndim == 0 else value.detach().float().mean()
        for tensors in native.values():
            self._metrics.add_batch(tuple(tensors), self._torch.stack(tuple(tensors.values())))
        if scalars:
            self._metrics.add_scalars(scalars)

    def get_info(self) -> EnvInfo:
        return self.env_info

    def current_obs(self) -> Observation:
        return self._obs

    def get_result(self) -> tuple[Observation, Any, Any, Any, dict[str, Any]]:
        if self._pending is None:
            raise RuntimeError("get_result() called without a preceding step()")
        result, self._pending = self._pending, None
        return result

    def autoreset_mask(self, terminateds: Any, truncateds: Any, infos: Any) -> Any:
        del truncateds, infos
        if self.jax_arrays:
            return self._no_autoreset
        return np.zeros_like(terminateds, dtype=bool)

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        self._metrics.count_episodes(active)
        if flush:
            self._metrics.log(logger, steps, namespace)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.env.close()


# ==================================================================================================
# mjlab Backend (Zero-Copy GPU DLPack + State-Preserving evaluation_context)
# ==================================================================================================
_MJLAB_MODEL_FIELDS = (
    "actuator_acc0", "actuator_biasprm", "actuator_forcerange", "actuator_gainprm",
    "body_inertia", "body_invweight0", "body_ipos", "body_iquat", "body_mass",
    "body_pos", "body_quat", "body_subtreemass",
    "dof_armature", "dof_damping", "dof_frictionloss", "dof_invweight0",
    "eq_data", "geom_aabb", "geom_dataid", "geom_friction", "geom_matid",
    "geom_pos", "geom_quat", "geom_rbound", "geom_rgba", "geom_size",
    "jnt_actfrcrange", "jnt_range", "jnt_stiffness", "pair_friction",
    "qpos0", "qpos_spring", "site_pos", "site_quat",
    "tendon_actfrcrange", "tendon_armature", "tendon_damping",
    "tendon_frictionloss", "tendon_invweight0", "tendon_length0",
    "tendon_lengthspring", "tendon_stiffness",
)


@contextmanager
def _preserve_torch_tensors(tensors: Sequence[Any]) -> Iterator[None]:
    saved = [(t, t.detach().clone()) for t in tensors if t is not None]
    try:
        yield
    finally:
        for t, val in saved:
            t.copy_(val)


@contextmanager
def _preserve_circular_buffer(buf: Any) -> Iterator[None]:
    storage, pointer = buf._buffer, buf._pointer
    with _preserve_torch_tensors((storage, getattr(buf, "_num_pushes", None))):
        try:
            yield
        finally:
            buf._buffer, buf._pointer = storage, pointer


@contextmanager
def _preserve_delay_buffer(delay: Any) -> Iterator[None]:
    ring = delay._buffer
    buf, ptr, lags = ring._buffer, ring._pointer, delay._current_lags
    gen_state = None if delay.generator is None else delay.generator.get_state()
    with _preserve_torch_tensors(
        (buf, getattr(ring, "_num_pushes", None), lags, delay._step_count, delay._phase_offsets)
    ):
        try:
            yield
        finally:
            ring._buffer, ring._pointer, delay._current_lags = buf, ptr, lags
            if gen_state is not None and delay.generator is not None:
                delay.generator.set_state(gen_state)


@contextmanager
def _preserve_mjlab_state(env: Any, torch: Any) -> Iterator[None]:
    """Preserve mjlab simulator, scene, manager, custom-term, and RNG state around evaluation."""
    import mujoco_warp as mjwarp
    import warp as wp

    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cuda_rng = (
        torch.cuda.get_rng_state(env.device) if torch.device(env.device).type == "cuda" else None
    )
    sim = env.sim
    model, data = sim.wp_model, sim.wp_data

    # 1. Physics INTEGRATION state + randomized model buffers + caches.
    with wp.ScopedDevice(sim.wp_device):
        state_width = (
            1
            + model.nq
            + 3 * model.nv
            + model.na
            + model.nu
            + 6 * model.nbody
            + model.neq
            + 7 * model.nmocap
            + model.nuserdata
            + model.nhistory
        )
        wp_state = wp.array2d(shape=(env.num_envs, state_width), dtype=float)
        mjwarp.get_state(model, data, wp_state, int(mjwarp.State.INTEGRATION))
        model_clones = [
            (getattr(model, f), wp.clone(getattr(model, f)))
            for f in _MJLAB_MODEL_FIELDS
            if hasattr(model, f) and getattr(model, f) is not None
        ]
        if hasattr(model, "stat") and hasattr(model.stat, "meaninertia"):
            model_clones.append((model.stat.meaninertia, wp.clone(model.stat.meaninertia)))
        cache_clones = [
            (arr, wp.clone(arr))
            for arr in (
                data.qacc,
                data.actuator_force,
                data.qfrc_actuator,
                data.sensordata,
                getattr(sim, "_reset_mask_wp", None),
            )
            if arr is not None
        ]
        sleep_clones = [
            (getattr(data, f), wp.clone(getattr(data, f)))
            for f in (
                "tree_asleep", "tree_awake", "body_awake", "body_awake_ind",
                "dof_awake_ind", "ntree_awake", "nbody_awake", "nv_awake",
            )
            if hasattr(data, f) and getattr(data, f) is not None
        ]

    # 2. Managers, buffers, scene entities, and custom terms.
    obs_mgr = env.observation_manager
    rew_mgr = env.reward_manager
    term_mgr = env.termination_manager
    act_mgr = env.action_manager
    evt_mgr = env.event_manager
    cmd_mgr = env.command_manager
    cur_mgr = env.curriculum_manager
    met_mgr = env.metrics_manager

    tensors: list[Any] = [
        env.episode_length_buf,
        getattr(env, "_manual_reset_pending", None),
        getattr(env, "_command_dt", None),
        act_mgr.action,
        act_mgr.prev_action,
        act_mgr.prev_prev_action,
        rew_mgr._reward_buf,
        rew_mgr._step_reward,
        *rew_mgr._episode_sums.values(),
        term_mgr._terminated_buf,
        term_mgr._truncated_buf,
        *term_mgr._term_dones.values(),
        *evt_mgr._interval_term_time_left,
        *evt_mgr._reset_term_last_triggered_step_id,
        *evt_mgr._reset_term_last_triggered_once,
        *sim.default_model_fields.values(),
        env.scene.env_origins,
    ]
    if hasattr(met_mgr, "_step_count"):
        tensors.extend(
            (
                met_mgr._step_count,
                met_mgr._step_values,
                *met_mgr._episode_sums.values(),
                *met_mgr._episode_max.values(),
                *met_mgr._substep_accum,
            )
        )

    for entity in env.scene.entities.values():
        ed = entity.data
        for attr in (
            "default_root_state", "default_joint_pos", "default_joint_vel",
            "default_joint_pos_limits", "joint_pos_limits", "soft_joint_pos_limits",
            "gravity_vec_w", "forward_vec_b", "joint_pos_target", "joint_vel_target",
            "joint_effort_target", "tendon_len_target", "tendon_vel_target",
            "tendon_effort_target", "site_effort_target", "encoder_bias",
        ):
            val = getattr(ed, attr, None)
            if isinstance(val, torch.Tensor):
                tensors.append(val)
        for actuator in entity.actuators:
            for attr in (
                "stiffness", "damping", "force_limit",
                "default_stiffness", "default_damping", "default_force_limit",
                "saturation_effort", "velocity_limit_motor", "_joint_vel_clipped",
            ):
                val = getattr(actuator, attr, None)
                if isinstance(val, torch.Tensor):
                    tensors.append(val)

    sim_steps, common_steps = env._sim_step_counter, env.common_step_counter
    substep_count = getattr(met_mgr, "_substep_count", 0)
    obs_buf, obs_cache = env.obs_buf, obs_mgr._obs_buffer
    extras = env.extras.copy()
    default_fields = sim.default_model_fields.copy()
    curriculum_state = getattr(cur_mgr, "_curriculum_state", {}).copy()

    # Collect custom terms implementing EvaluationContextEnv as well as action/command buffers.
    term_objects: dict[int, Any] = {}
    for cfg in (
        *rew_mgr._term_cfgs,
        *term_mgr._term_cfgs,
        *(c for group in evt_mgr._mode_term_cfgs.values() for c in group),
        *getattr(cur_mgr, "_term_cfgs", ()),
        *getattr(met_mgr, "_term_cfgs", ()),
        *(c for group in obs_mgr._group_obs_term_cfgs.values() for c in group),
    ):
        term_objects[id(cfg.func)] = cfg.func
        if getattr(cfg, "noise", None) is not None:
            term_objects[id(cfg.noise)] = cfg.noise
    for name in act_mgr.active_terms:
        obj = act_mgr.get_term(name)
        term_objects[id(obj)] = obj
    for name in getattr(cmd_mgr, "active_terms", ()):
        obj = cmd_mgr.get_term(name)
        term_objects[id(obj)] = obj

    try:
        with ExitStack() as stack:
            stack.enter_context(_preserve_torch_tensors(tensors))
            for obj in term_objects.values():
                if isinstance(obj, EvaluationContextEnv):
                    stack.enter_context(obj.evaluation_context())
                else:
                    # Preserve standard BaseAction / CommandTerm tensors when no custom context exists.
                    raw_t = [
                        getattr(obj, a, None)
                        for a in ("_raw_actions", "_processed_actions", "time_left", "command_counter")
                        if isinstance(getattr(obj, a, None), torch.Tensor)
                    ]
                    if raw_t:
                        stack.enter_context(_preserve_torch_tensors(raw_t))
            for group in obs_mgr._group_obs_term_history_buffer.values():
                for buf in group.values():
                    stack.enter_context(_preserve_circular_buffer(buf))
            for group in obs_mgr._group_obs_term_delay_buffer.values():
                for buf in group.values():
                    stack.enter_context(_preserve_delay_buffer(buf))
            for entity in env.scene.entities.values():
                for actuator in entity.actuators:
                    if getattr(actuator, "_delay_buffer", None) is not None:
                        stack.enter_context(_preserve_delay_buffer(actuator._delay_buffer))
            yield
    finally:
        with wp.ScopedDevice(sim.wp_device):
            for dst, src in (*model_clones, *sleep_clones):
                wp.copy(dst, src)
            mjwarp.set_state(model, data, wp_state, int(mjwarp.State.INTEGRATION))
            sim.forward()
            mjwarp.set_state(model, data, wp_state, int(mjwarp.State.INTEGRATION))
            for dst, src in (*sleep_clones, *cache_clones):
                wp.copy(dst, src)
        sim.default_model_fields.clear()
        sim.default_model_fields.update(default_fields)
        env._sim_step_counter, env.common_step_counter = sim_steps, common_steps
        if hasattr(met_mgr, "_substep_count"):
            met_mgr._substep_count = substep_count
        env.obs_buf, obs_mgr._obs_buffer = obs_buf, obs_cache
        env.extras.clear()
        env.extras.update(extras)
        if hasattr(cur_mgr, "_curriculum_state"):
            cur_mgr._curriculum_state.clear()
            cur_mgr._curriculum_state.update(curriculum_state)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, env.device)


class MjlabVectorizedEnv(_TorchVectorizedEnv):
    """mjlab ``ManagerBasedRlEnv`` adapter with zero-copy GPU DLPack and ``evaluation_context()``."""

    def __init__(
        self,
        env_id: str,
        env: Any,
        torch: Any,
        *,
        seed: int | None = None,
        observation_key: str | None = None,
        jax_arrays: bool = True,
        reuse_for_eval: bool = False,
        share_actor_obs: bool = False,
        capture_terminal_obs: bool = True,
    ):
        super().__init__(
            env,
            torch,
            observation_key=observation_key,
            jax_arrays=jax_arrays,
            share_actor_obs=share_actor_obs,
            capture_terminal_obs=capture_terminal_obs,
        )
        self.env.cfg.auto_reset = not capture_terminal_obs
        self._reuse_for_eval = bool(reuse_for_eval)
        self.reset(seed=seed)
        self._describe(env_id, "mjlab", seed, "mjlab config and reset seed")

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._pending is not None:
            raise RuntimeError("reset() called while a step result is pending")
        self._metrics = _EnvMetricAccumulator()
        obs, _ = self.env.reset(seed=seed)
        (self._obs, _, _, _, info), _ = self._transfer(self._selected(obs))
        return self._obs, info

    def _reset_rows(self, env_ids: Any) -> dict[str, Any]:
        current, info = self.env.reset(env_ids=env_ids)
        self._record_metrics(info.get("log"))
        return self._selected(current)

    def step(self, action: Any) -> None:
        actions, start_steps = self._native_actions(action), self._start_steps()
        obs, reward, terminated, truncated, info = self.env.step(actions)
        self._metrics.finish_episodes(start_steps, terminated, truncated)
        self._record_metrics(info.get("log"))
        reset = None
        if not self.env.cfg.auto_reset:
            done_ids = self._torch.nonzero(terminated | truncated, as_tuple=False).flatten()
            if done_ids.numel():
                reset = partial(self._reset_rows, done_ids)
        self._pending, current = self._transfer(
            self._selected(obs), reward, terminated, truncated, reset=reset
        )
        self._obs = self._pending[0] if current is None else current

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        prev_auto_reset = self.env.cfg.auto_reset
        if not self._reuse_for_eval:
            self.env.cfg.auto_reset = True
            self._start_evaluation()
            try:
                yield
            finally:
                self.env.cfg.auto_reset = prev_auto_reset
            return
        if self._closed:
            raise RuntimeError("Cannot evaluate a closed mjlab environment")
        saved_obs, saved_pending, saved_metrics = self._obs, self._pending, self._metrics
        with _preserve_mjlab_state(self.env, self._torch):
            self._pending = None
            self._metrics = _EnvMetricAccumulator()
            self.env.cfg.auto_reset = True
            self._start_evaluation()
            try:
                yield
            finally:
                self.env.cfg.auto_reset = prev_auto_reset
                self._obs, self._pending, self._metrics = saved_obs, saved_pending, saved_metrics


class MjlabSingleEnv(SingleEnv):
    """Single-worker wrapper around :class:`MjlabVectorizedEnv`."""

    def __init__(self, vector: MjlabVectorizedEnv):
        self._vector = vector
        self.observation_space = vector.observation_space
        self.action_space = vector.action_space
        self.env_info = make_env_info(
            observation_space=vector.observation_space,
            action_size=list(vector.action_space.shape),
            action_type="continuous",
            env_id=vector.env_info["env_id"],
            env_type="mjlab",
            worker_num=1,
            core_env_type="SingleEnv",
            seed=vector.env_info["runtime"]["seed"],
            backend="mjlab",
            seed_rule="mjlab config and reset seed",
        )
        self._cached_reset: Observation | None = self._current()

    def _current(self) -> Observation:
        return {k: v[0] for k, v in self._vector.current_obs().items()}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        del options
        if seed is None and self._cached_reset is not None:
            obs, self._cached_reset = self._cached_reset, None
            return obs, {}
        self._cached_reset = None
        _, info = self._vector.reset(seed=seed)
        return self._current(), info

    def step(self, action: Any) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        act = action if isinstance(action, jax.Array) else np.asarray(action, dtype=np.float32)
        self._vector.step(act[None])
        obs, reward, terminated, truncated, info = self._vector.get_result()
        r, term, trunc = jax.device_get((reward[0], terminated[0], truncated[0]))
        term_b, trunc_b = bool(term), bool(trunc)
        if term_b or trunc_b:
            self._cached_reset = self._current()
        return {k: v[0] for k, v in obs.items()}, float(r), term_b, trunc_b, info

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        cached = self._cached_reset
        with self._vector.evaluation_context():
            self._cached_reset = None
            try:
                yield
            finally:
                self._cached_reset = cached

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        self._vector.log_metrics(logger, steps, namespace=namespace, active=active, flush=flush)

    def close(self) -> None:
        self._vector.close()


# ==================================================================================================
# Isaac Lab Backend (Strictly Lazy Import)
# ==================================================================================================
class IsaacLabVectorizedEnv(_TorchVectorizedEnv):
    """Lazy Isaac Lab ``ManagerBasedRLEnv`` adapter capturing terminal observations before reset."""

    _ROOT_STATE_CACHES = (
        "_projected_gravity_b", "_heading_w", "_root_link_vel_w", "_root_com_pose_w",
        "_root_link_lin_vel_b", "_root_link_ang_vel_b", "_root_com_lin_vel_b", "_root_com_ang_vel_b",
    )

    def __init__(
        self,
        env_id: str,
        env: Any,
        torch: Any,
        *,
        seed: int | None = None,
        observation_key: str | None = None,
        jax_arrays: bool = True,
        share_actor_obs: bool = False,
        capture_terminal_obs: bool = True,
    ):
        super().__init__(
            env,
            torch,
            observation_key=observation_key,
            jax_arrays=jax_arrays,
            share_actor_obs=share_actor_obs,
            capture_terminal_obs=capture_terminal_obs,
        )
        self._stepping = False
        self._terminal: dict[str, Any] | None = None
        self._orig_reset_idx = env._reset_idx
        env._reset_idx = self._hooked_reset_idx
        self.reset()
        self._describe(env_id, "isaaclab", seed, "isaaclab config seed")

    def _hooked_reset_idx(self, env_ids: Any) -> None:
        if self._stepping and self.capture_terminal_obs:
            terminal = self._selected(self.env.observation_manager.compute())
            self._terminal = {k: self._clone(v) for k, v in terminal.items()}
        self._orig_reset_idx(env_ids)
        scene = self.env.scene
        for asset in (*scene.articulations.values(), *scene.rigid_objects.values()):
            for name in self._ROOT_STATE_CACHES:
                cache = getattr(asset.data, name, None)
                if cache is not None:
                    cache.timestamp = -1.0
        if self._stepping:
            self._record_metrics(self.env.extras.get("log"))

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._pending is not None:
            raise RuntimeError("reset() called while a step result is pending")
        self._metrics = _EnvMetricAccumulator()
        obs, _ = self.env.reset(seed=seed)
        (self._obs, _, _, _, info), _ = self._transfer(self._selected(obs))
        return self._obs, info

    def step(self, action: Any) -> None:
        actions, start_steps = self._native_actions(action).clamp(-1.0, 1.0), self._start_steps()
        self._terminal = None
        self._stepping = True
        try:
            obs, reward, terminated, truncated, _ = self.env.step(actions)
        finally:
            self._stepping = False
        self._metrics.finish_episodes(start_steps, terminated, truncated)
        (self._obs, rew, term, trunc, _), terminal = self._transfer(
            self._selected(obs), reward, terminated, truncated, done_rows=self._terminal
        )
        self._terminal = None
        successor = self._obs if terminal is None else terminal
        self._pending = (successor, rew, term, trunc, {})

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """Evaluate the same starts every time, in the separate evaluation environment that this backend always has."""
        self._start_evaluation()
        yield

    def close(self) -> None:
        if not self._closed:
            self.env._reset_idx = self._orig_reset_idx
            self._terminal = None
            self._pending = None
        super().close()


# ==================================================================================================
# Public EnvAdapter Implementation
# ==================================================================================================
class AllexEnvAdapter(EnvAdapter):
    """Unified ``jaxbl.EnvAdapter`` for ``mjlab``, ``gymnasium``, ``isaaclab``, and custom factories."""

    def __init__(
        self,
        env_id: str,
        *,
        backend: str = "mjlab",
        device: str = "cuda:0",
        jax_arrays: bool | None = None,
        reuse_for_eval: bool = False,
        share_actor_obs: bool = False,
        observation_key: str | None = None,
        episode_length: int | None = None,
        auto_register: bool = True,
        env_factory: Callable[[int | None], gym.Env] | None = None,
        env_kwargs: Mapping[str, Any] | None = None,
    ):
        norm_backend = "gymnasium" if backend == "gym" else backend
        if norm_backend not in ("mjlab", "gymnasium", "isaaclab"):
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'mjlab', 'gymnasium', or 'isaaclab'"
            )
        if reuse_for_eval and norm_backend == "isaaclab":
            raise ValueError("Isaac Lab cannot reuse the training env for eval (PhysX state is opaque)")
        self.env_id = env_id
        self._registry_id, id_kwargs = split_env_id(env_id)
        self.backend: BackendName = norm_backend  # type: ignore[assignment]
        self.device = device
        self.jax_arrays = (
            (norm_backend in ("mjlab", "isaaclab") and str(device).startswith("cuda"))
            if jax_arrays is None
            else bool(jax_arrays)
        )
        if self.jax_arrays and self.backend == "gymnasium":
            raise ValueError("jax_arrays=True requires backend='mjlab' or 'isaaclab'")
        self.reuse_for_eval = bool(reuse_for_eval)
        self.share_actor_obs = bool(share_actor_obs)
        self.observation_key = observation_key
        self.episode_length = episode_length
        self.auto_register = bool(auto_register)
        self._env_factory = env_factory
        self._env_kwargs = id_kwargs | dict(env_kwargs or {})
        self.last_env_info: EnvInfo | None = None
        self.last_eval_env_info: EnvInfo | None = None

    def _make_mjlab(
        self, num_workers: int, seed: int | None, *, reuse_for_eval: bool, capture_terminal_obs: bool
    ) -> MjlabSingleEnv | MjlabVectorizedEnv:
        import mjlab.tasks  # noqa: F401
        import torch
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import load_env_cfg

        if self.auto_register:
            register_all("mjlab")
        cfg = deepcopy(load_env_cfg(self._registry_id))
        cfg = _with_mjlab_env_kwargs(cfg, self._env_kwargs, self.env_id)
        cfg.scene.num_envs = int(num_workers)
        cfg.seed = seed
        cfg.auto_reset = not capture_terminal_obs
        if self.episode_length is not None:
            cfg.episode_length_s = self.episode_length * (cfg.sim.mujoco.timestep * cfg.decimation)
        raw_env = ManagerBasedRlEnv(cfg, device=self.device)
        try:
            vec = MjlabVectorizedEnv(
                self.env_id,
                raw_env,
                torch,
                seed=seed,
                observation_key=self.observation_key,
                jax_arrays=self.jax_arrays,
                reuse_for_eval=reuse_for_eval,
                share_actor_obs=self.share_actor_obs,
                capture_terminal_obs=capture_terminal_obs,
            )
            return MjlabSingleEnv(vec) if num_workers == 1 else vec
        except Exception:
            raw_env.close()
            raise

    def _make_gym(
        self, num_workers: int, seed: int | None
    ) -> AllexGymSingleEnv | AllexGymVectorizedEnv:
        if self._env_factory is None and self.auto_register:
            register_all("gymnasium")

        def make_one(worker_seed: int | None) -> gym.Env:
            if self._env_factory is not None:
                return self._env_factory(worker_seed)
            return gym.make(self._registry_id, **self._env_kwargs)

        if num_workers == 1:
            return AllexGymSingleEnv(
                make_one(seed),
                env_id=self.env_id,
                seed=seed,
                observation_key=self.observation_key,
                share_actor_obs=self.share_actor_obs,
            )
        return AllexGymVectorizedEnv(
            make_one,
            env_id=self.env_id,
            num_workers=num_workers,
            seed=seed,
            observation_key=self.observation_key,
            share_actor_obs=self.share_actor_obs,
        )

    def _make_isaaclab(
        self, num_workers: int, seed: int | None, *, capture_terminal_obs: bool
    ) -> IsaacLabVectorizedEnv:
        # Lazy imports: Isaac Sim / Kit must never be imported unless isaaclab backend is selected.
        import torch
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        if self.auto_register:
            register_all("isaaclab")
        cfg = parse_env_cfg(self._registry_id, device=self.device, num_envs=int(num_workers))
        _set_isaaclab_env_kwargs(cfg, self._env_kwargs, self.env_id)
        cfg.seed = seed
        if self.episode_length is not None:
            cfg.episode_length_s = self.episode_length * (cfg.sim.dt * cfg.decimation)
        raw_env = gym.make(self._registry_id, cfg=cfg).unwrapped
        try:
            return IsaacLabVectorizedEnv(
                self.env_id,
                raw_env,
                torch,
                seed=seed,
                observation_key=self.observation_key,
                jax_arrays=self.jax_arrays,
                share_actor_obs=self.share_actor_obs,
                capture_terminal_obs=capture_terminal_obs,
            )
        except Exception:
            raw_env.close()
            raise

    def prepare_envs(
        self,
        *,
        num_workers: int = 1,
        seed: int | None = None,
        capture_terminal_obs: bool = True,
    ) -> PreparedEnvSpec:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        eval_seed = None if seed is None else seed + 1

        if self.backend == "mjlab":
            train_env = self._make_mjlab(
                num_workers,
                seed,
                reuse_for_eval=self.reuse_for_eval,
                capture_terminal_obs=capture_terminal_obs,
            )
            if self.reuse_for_eval:
                eval_env = train_env
            else:
                eval_env = self._make_mjlab(
                    num_workers, eval_seed, reuse_for_eval=False, capture_terminal_obs=False
                )
        elif self.backend == "gymnasium":
            train_env = self._make_gym(num_workers, seed)
            if self.reuse_for_eval and num_workers == 1:  # Only the single environment can restore its state.
                eval_env = train_env
            else:
                eval_env = self._make_gym(num_workers, eval_seed)
        else:
            if num_workers == 1:
                raise ValueError("Isaac Lab adapter expects num_workers >= 2 (vectorized)")
            train_env = self._make_isaaclab(
                num_workers, seed, capture_terminal_obs=capture_terminal_obs
            )
            eval_env = self._make_isaaclab(
                num_workers, eval_seed, capture_terminal_obs=False
            )

        env_info = train_env.get_info() if isinstance(train_env, VectorizedEnv) else train_env.env_info
        eval_info = eval_env.get_info() if isinstance(eval_env, VectorizedEnv) else eval_env.env_info
        self.last_env_info = env_info
        self.last_eval_env_info = eval_info
        return PreparedEnvSpec(env=train_env, eval_env=eval_env, env_info=env_info)


__all__ = [
    "TASK_BACKEND_ENV_IDS",
    "AllexEnvAdapter",
    "AllexGymSingleEnv",
    "AllexGymVectorizedEnv",
    "IsaacLabVectorizedEnv",
    "MjlabSingleEnv",
    "MjlabVectorizedEnv",
    "normalize_observation",
    "normalize_observation_space",
    "resolve_task_env_id",
    "with_env_kwargs",
]
