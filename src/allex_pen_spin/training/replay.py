"""Self-contained CPU NumPy and GPU Flashbax replay buffers with 50/50 RLPD mixing.

Implements ``jaxbl.core.replay_protocol.ReplayBuffer`` (CPU NumPy) and
``jaxbl.core.replay_protocol.DeviceSeriesReplay`` (GPU/device Flashbax) plus
online/offline RLPD mixed replay (Ball et al., 2023) loading ``.npz`` datasets via
``jaxbl.core.offline_data.load_offline_dataset`` with ``seed_normalizers``.

Zero imports from ``jax-baseline``'s ``replay_memory`` package.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from heapq import heappop, heappush
from math import prod
from typing import Any, NamedTuple

import flashbax
import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers import trajectory_buffer

from jaxbl.core.offline_data import OfflineDataset, load_offline_dataset
from jaxbl.core.replay_protocol import (
    DeviceSeriesReplay,
    LocalReplayNeed,
    ReplayBuffer,
    ReplayBufferFactory,
)

# Host transitions wait in host memory for one insertion, capped in steps and bytes.
MAX_STAGED_STEPS = 64
MAX_STAGED_BYTES = 64 * 2**20
# Rows per block for O(log(N / BLOCK)) branch-free GPU uniform sampling.
BLOCK = 256


def _split_batch(batch_size: int, offline_ratio: float) -> tuple[int, int]:
    if not 0.0 <= offline_ratio <= 1.0:
        raise ValueError(f"offline_ratio must be in [0, 1], got {offline_ratio}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if offline_ratio == 0.0:
        return batch_size, 0
    if offline_ratio == 1.0:
        return 0, batch_size
    if batch_size < 2:
        raise ValueError("Mixed RLPD replay requires batch_size >= 2")
    offline = max(1, min(batch_size - 1, round(batch_size * offline_ratio)))
    return batch_size - offline, offline


def _action_shape(action_shape_or_n: Any) -> tuple[int, ...]:
    if isinstance(action_shape_or_n, int):
        return (action_shape_or_n,)
    return tuple(int(d) for d in action_shape_or_n)


# ==================================================================================================
# CPU NumPy Replay Buffer (+ n-step returns)
# ==================================================================================================
class _PendingStep(NamedTuple):
    obs: dict[str, np.ndarray]
    action: np.ndarray
    reward: float
    nxtobs: dict[str, np.ndarray]
    terminated: bool


class NumpyReplayBuffer(ReplayBuffer):
    """Uniform ring-buffer replay on CPU NumPy with exact per-worker n-step returns."""

    def __init__(self, need: LocalReplayNeed):
        if need.buffer_size < 1 or need.worker_size < 1 or need.n_step < 1:
            raise ValueError("buffer_size, worker_size, and n_step must be positive")
        if not isinstance(need.observation_space, dict) or not need.observation_space:
            raise ValueError("observation_space must be a non-empty dict")
        if not 0.0 <= need.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if need.priority is not None:
            raise ValueError("Allex FlashSAC replay uses uniform sampling (prioritized replay unsupported)")

        self.max_size = int(need.buffer_size)
        self.worker_size = int(need.worker_size)
        self.observation_space = {k: tuple(int(d) for d in v) for k, v in need.observation_space.items()}
        self.action_shape = _action_shape(need.action_shape_or_n)
        self.n_step = int(need.n_step)
        self.gamma = float(need.gamma)
        self._gammas = np.power(self.gamma, np.arange(self.n_step, dtype=np.float64))
        self._rng = np.random.default_rng(int(need.seed))

        self._obses = {
            k: np.empty((self.max_size, *shape), dtype=np.float32)
            for k, shape in self.observation_space.items()
        }
        self._nxtobses = {
            k: np.empty((self.max_size, *shape), dtype=np.float32)
            for k, shape in self.observation_space.items()
        }
        self._actions = np.empty((self.max_size, *self.action_shape), dtype=np.float32)
        self._rewards = np.empty((self.max_size,), dtype=np.float32)
        self._terminateds = np.empty((self.max_size,), dtype=np.float32)
        self._pos = 0
        self._size = 0
        self._queues: list[deque[_PendingStep]] = [deque() for _ in range(self.worker_size)]

    def __len__(self) -> int:
        return self._size

    def series_spec(
        self, *, sequence_length: int | None = None
    ) -> dict[str, tuple[int, int | None]]:
        if sequence_length is not None:
            raise NotImplementedError("NumpyReplayBuffer supports transition sampling only")
        return {k: (1, 1) for k in self.observation_space}

    def _insert_one(
        self,
        obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: float,
        nxtobs: dict[str, np.ndarray],
        terminated: bool,
    ) -> None:
        idx = self._pos
        for k in self.observation_space:
            self._obses[k][idx] = obs[k]
            self._nxtobses[k][idx] = nxtobs[k]
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._terminateds[idx] = 1.0 if terminated else 0.0
        self._pos = (idx + 1) % self.max_size
        if self._size < self.max_size:
            self._size += 1

    def _insert_batch(
        self,
        obses: dict[str, np.ndarray],
        actions: np.ndarray,
        rewards: np.ndarray,
        nxtobses: dict[str, np.ndarray],
        terminateds: np.ndarray,
    ) -> None:
        n = len(rewards)
        if n == 0:
            return
        if n >= self.max_size:
            start = n - self.max_size
            for k in self.observation_space:
                self._obses[k][:] = obses[k][start:]
                self._nxtobses[k][:] = nxtobses[k][start:]
            self._actions[:] = actions[start:]
            self._rewards[:] = rewards[start:]
            self._terminateds[:] = terminateds[start:]
            self._pos = 0
            self._size = self.max_size
            return

        end = self._pos + n
        if end <= self.max_size:
            sl = slice(self._pos, end)
            for k in self.observation_space:
                self._obses[k][sl] = obses[k]
                self._nxtobses[k][sl] = nxtobses[k]
            self._actions[sl] = actions
            self._rewards[sl] = rewards
            self._terminateds[sl] = terminateds
            self._pos = end % self.max_size
        else:
            first = self.max_size - self._pos
            rest = n - first
            for k in self.observation_space:
                self._obses[k][self._pos :] = obses[k][:first]
                self._obses[k][:rest] = obses[k][first:]
                self._nxtobses[k][self._pos :] = nxtobses[k][:first]
                self._nxtobses[k][:rest] = nxtobses[k][first:]
            self._actions[self._pos :] = actions[:first]
            self._actions[:rest] = actions[first:]
            self._rewards[self._pos :] = rewards[:first]
            self._rewards[:rest] = rewards[first:]
            self._terminateds[self._pos :] = terminateds[:first]
            self._terminateds[:rest] = terminateds[first:]
            self._pos = rest
        self._size = min(self.max_size, self._size + n)

    def _emit_nstep(self, queue: deque[_PendingStep]) -> None:
        ret = 0.0
        for i, item in enumerate(queue):
            ret += float(self._gammas[i]) * item.reward
        first, last = queue[0], queue[-1]
        self._insert_one(first.obs, first.action, ret, last.nxtobs, last.terminated)

    def add(
        self,
        obs_t: dict[str, Any],
        action: Any,
        reward: Any,
        nxtobs_t: dict[str, Any],
        terminated: Any,
        truncated: Any = False,
        store_mask: Any = None,
    ) -> None:
        w = self.worker_size
        obses = {
            k: np.asarray(obs_t[k], dtype=np.float32).reshape((w, *shape))
            for k, shape in self.observation_space.items()
        }
        nxtobses = {
            k: np.asarray(nxtobs_t[k], dtype=np.float32).reshape((w, *shape))
            for k, shape in self.observation_space.items()
        }
        actions = np.asarray(action, dtype=np.float32).reshape((w, *self.action_shape))
        rewards = np.asarray(reward, dtype=np.float32).reshape((w,))
        terminateds = np.asarray(terminated, dtype=bool).reshape((w,))
        if truncated is False:
            truncateds = np.zeros(w, dtype=bool)
        else:
            truncateds = np.broadcast_to(np.asarray(truncated, dtype=bool), (w,))
        if store_mask is None:
            active = np.ones(w, dtype=bool)
        else:
            active = np.broadcast_to(np.asarray(store_mask, dtype=bool), (w,))

        if self.n_step == 1:
            if active.all():
                self._insert_batch(
                    obses, actions, rewards, nxtobses, terminateds.astype(np.float32)
                )
            elif active.any():
                self._insert_batch(
                    {k: v[active] for k, v in obses.items()},
                    actions[active],
                    rewards[active],
                    {k: v[active] for k, v in nxtobses.items()},
                    terminateds[active].astype(np.float32),
                )
            return

        for i in range(w):
            if not active[i]:
                continue
            q = self._queues[i]
            q.append(
                _PendingStep(
                    obs={k: obses[k][i].copy() for k in self.observation_space},
                    action=actions[i].copy(),
                    reward=float(rewards[i]),
                    nxtobs={k: nxtobses[k][i].copy() for k in self.observation_space},
                    terminated=bool(terminateds[i]),
                )
            )
            if len(q) == self.n_step:
                self._emit_nstep(q)
                q.popleft()
            if terminateds[i] or truncateds[i]:
                while q:
                    self._emit_nstep(q)
                    q.popleft()

    def sample_series(
        self,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> dict[str, Any]:
        del beta, uniform
        if sequence_length is not None:
            raise NotImplementedError("NumpyReplayBuffer supports transition sampling only")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self._size == 0:
            raise ValueError("Cannot sample from empty replay buffer")
        idx = self._rng.integers(0, self._size, size=batch_size)
        return {
            "obs_series": {
                k: np.stack((self._obses[k][idx], self._nxtobses[k][idx]), axis=1)
                for k in self.observation_space
            },
            "actions": self._actions[idx],
            "rewards": self._rewards[idx, None],
            "terminateds": self._terminateds[idx, None],
        }


# ==================================================================================================
# GPU / Device-Resident Flashbax Trajectory Replay Buffer
# ==================================================================================================
class _DeviceState(NamedTuple):
    buf: Any  # Flashbax TrajectoryBufferState
    live: jax.Array  # bool (blocks * BLOCK,)
    block_counts: jax.Array  # int32 (blocks,)
    terminal: Any  # dict: obses, row, step
    term_write: jax.Array  # int32 ()
    steps: jax.Array  # int32 ()
    last_nxtobs: Any  # dict of (worker_size, *obs_shape)
    last_open: jax.Array  # bool (worker_size,)


class FlashbaxDeviceReplayBuffer(DeviceSeriesReplay):
    """Device-resident trajectory replay on Flashbax with zero H2D copies on GPU rollouts.

    Stores each observation once in a Flashbax trajectory buffer plus a compact terminal ring,
    computes exact n-step returns respecting episode boundaries inside compiled sampling, and
    samples uniformly without host synchronization via block prefix-sums.
    """

    def __init__(self, need: LocalReplayNeed, *, min_terminal_slots: int = 0):
        if need.buffer_size < 1 or need.worker_size < 1 or need.n_step < 1:
            raise ValueError("buffer_size, worker_size, and n_step must be positive")
        if not isinstance(need.observation_space, dict) or not need.observation_space:
            raise ValueError("observation_space must be a non-empty dict")
        if not 0.0 <= need.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if need.priority is not None:
            raise ValueError("FlashbaxDeviceReplayBuffer supports uniform replay only")

        self.device = jax.devices("gpu")[0] if need.device is None else need.device
        self.max_size = int(need.buffer_size)
        self.worker_size = int(need.worker_size)
        self.observation_space = {k: tuple(int(d) for d in v) for k, v in need.observation_space.items()}
        self.action_shape = _action_shape(need.action_shape_or_n)
        self.gamma = float(need.gamma)
        self.n_step = int(need.n_step)
        self.depth = self.n_step
        self.window = self.depth + 1
        self.seed = int(need.seed)

        self._times = max(2, -(-self.max_size // self.worker_size)) + self.depth
        self._terminal_slots = max(
            int(min_terminal_slots),
            256,
            self.max_size // 64,
            (self.window + 2) * self.worker_size,
        )
        self.buffer = flashbax.make_trajectory_buffer(
            add_batch_size=self.worker_size,
            max_length_time_axis=self._times,
            min_length_time_axis=self.window,
            sample_batch_size=1,
            sample_sequence_length=self.window,
            period=1,
        )

        def spec(shape: tuple[int, ...], dtype: Any = jnp.float32) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct((self.worker_size, *shape), dtype)

        observations = {k: spec(shape, jnp.float32) for k, shape in self.observation_space.items()}
        batch = {
            "obses": observations,
            "actions": spec(self.action_shape, jnp.float32),
            "rewards": spec((), jnp.float32),
            "nxtobses": observations,
            "terminateds": spec((), bool),
        }
        self._input_specs = (batch, spec((), bool), spec((), bool))
        self._host_masks = (np.zeros(self.worker_size, bool), np.ones(self.worker_size, bool))
        self._device_masks = jax.device_put(self._host_masks, self.device)

        step_bytes = sum(
            prod(leaf.shape) * leaf.dtype.itemsize for leaf in jax.tree.leaves(self._input_specs)
        )
        max_steps = min(
            max(MAX_STAGED_BYTES // max(step_bytes, 1), 1),
            MAX_STAGED_STEPS,
            self._times - 1,
            max(1, self._terminal_slots // self.worker_size - 1),
        )
        self._insert_sizes = [2**power for power in reversed(range(max_steps.bit_length()))]
        self._staging_steps = self._insert_sizes[0]
        self._insert_ready = False
        self._add_compiled = jax.jit(self._add, donate_argnums=0)
        self._sample_series_compiled = jax.jit(
            self._sample_series,
            static_argnames=("batch_size", "beta", "sequence_length", "uniform"),
        )
        self.clear()

    @property
    def state(self) -> _DeviceState:
        self.flush()
        return self._state

    @state.setter
    def state(self, state: _DeviceState) -> None:
        self._state = state

    def _init(self) -> _DeviceState:
        step, flags, _ = jax.tree.map(
            lambda s: jnp.zeros(s.shape, s.dtype), self._input_specs
        )
        last_nxtobs = step.pop("nxtobses")
        row, flag = jax.tree.map(lambda v: v[0], (step, flags))
        index = jnp.zeros((), jnp.int32)
        blocks = -(-(self.worker_size * self._times) // BLOCK)
        return _DeviceState(
            buf=self.buffer.init({**row, "ends": flag, "term_slot": index, "valid": flag}),
            live=jnp.zeros(blocks * BLOCK, dtype=bool),
            block_counts=jnp.zeros(blocks, dtype=jnp.int32),
            terminal=jax.tree.map(
                lambda v: jnp.broadcast_to(v, (self._terminal_slots, *v.shape)),
                {"obses": row["obses"], "row": index, "step": index - 1},
            ),
            term_write=index,
            steps=index,
            last_nxtobs=last_nxtobs,
            last_open=flags,
        )

    def clear(self) -> None:
        self._staged_steps = 0
        self._staging = None
        self._pending: tuple[Any, ...] = ()
        with jax.default_device(self.device):
            state = jax.tree.map(lambda v: v.astype(v.dtype), jax.jit(self._init)())
            key = jax.random.PRNGKey(self.seed)
        self._state, self._key = jax.device_put((state, key), self.device)
        self._sample_ready = False

    def __len__(self) -> int:
        return int(jax.device_get(self.state.block_counts).sum())

    def series_spec(
        self, *, sequence_length: int | None = None
    ) -> dict[str, tuple[int, int | None]]:
        if sequence_length is not None:
            raise NotImplementedError("FlashbaxDeviceReplayBuffer supports transition sampling only")
        return {k: (1, 1) for k in self.observation_space}

    def _inputs(
        self,
        obs_t: dict[str, Any],
        action: Any,
        reward: Any,
        nxtobs_t: dict[str, Any],
        terminated: Any,
        truncated: Any,
        store_mask: Any,
    ) -> tuple[Any, Any, Any]:
        if not obs_t.keys() == nxtobs_t.keys() == self._input_specs[0]["obses"].keys():
            raise ValueError("Observation keys must match observation_space")
        batch = {
            "obses": dict(obs_t),
            "actions": action,
            "rewards": reward,
            "nxtobses": dict(nxtobs_t),
            "terminateds": terminated,
        }
        values = jax.tree.leaves((batch, truncated, store_mask))
        on_device = any(isinstance(v, jax.Array) for v in values)
        not_truncated, all_active = self._device_masks if on_device else self._host_masks
        inputs = (
            batch,
            not_truncated if truncated is False else truncated,
            all_active if store_mask is None else store_mask,
        )
        for value, spec in zip(jax.tree.leaves(inputs), jax.tree.leaves(self._input_specs)):
            if prod(np.shape(value)) != prod(spec.shape):
                raise ValueError(
                    f"Replay input shape {np.shape(value)} does not match expected {spec.shape}"
                )
        return inputs

    def prepare_add(
        self, obs: Any, action: Any, rewards: Any, next_obs: Any, terminated: Any, truncated: Any
    ) -> Any:
        inputs = self._inputs(obs, action, rewards, next_obs, terminated, truncated, None)
        return jax.device_put(inputs, self.device)

    def add(
        self,
        obs_t: dict[str, Any],
        action: Any,
        reward: Any,
        nxtobs_t: dict[str, Any],
        terminated: Any,
        truncated: Any = False,
        store_mask: Any = None,
    ) -> None:
        inputs = self._inputs(obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask)
        if any(isinstance(v, jax.Array) for v in jax.tree.leaves(inputs)):
            inputs = jax.device_put(inputs, self.device)
            self.state, self._pending = self._add_compiled(self.state, self._pending, *inputs)
            return
        if self._staging is None:
            self._staging = jax.tree.map(
                lambda s: np.zeros((self._staging_steps, *s.shape), s.dtype),
                self._input_specs,
            )
        for block, value in zip(jax.tree.leaves(self._staging), jax.tree.leaves(inputs)):
            block[self._staged_steps] = np.reshape(value, block.shape[1:])
        self._staged_steps += 1
        if self._staged_steps == self._staging_steps:
            self.flush()

    def flush(self) -> None:
        staged, block = self._staged_steps, self._staging
        if not staged:
            return
        self._staged_steps, self._staging = 0, None
        if not self._insert_ready:
            sharding = self._state.steps.sharding
            for size in self._insert_sizes:
                steps = jax.tree.map(
                    lambda s: jax.ShapeDtypeStruct((size, *s.shape), s.dtype, sharding=sharding),
                    self._input_specs,
                )
                self._add_compiled.lower(self._state, self._pending, *steps).compile()
            self._insert_ready = True
        start = 0
        for size in self._insert_sizes:
            if staged & size:
                steps = jax.tree.map(lambda v: v[start : start + size], block)
                self._state, self._pending = self._add_compiled(
                    self._state, self._pending, *jax.device_put(steps, self.device)
                )
                start += size

    def _add(
        self, state: _DeviceState, pending: Any, batch: Any, truncated: Any, active: Any
    ) -> tuple[_DeviceState, Any]:
        batch, truncated, active = jax.tree.map(
            lambda value, spec: jnp.asarray(value, spec.dtype).reshape((-1, *spec.shape)),
            (batch, truncated, active),
            self._input_specs,
        )
        count = active.shape[0]
        slots = self._terminal_slots
        reported = active & (batch["terminateds"] | truncated)

        nxtobs = jax.tree.map(
            lambda last, new: jnp.concatenate((last[None], new), axis=0),
            state.last_nxtobs,
            batch.pop("nxtobses"),
        )
        still_open = jnp.concatenate((state.last_open[None], active & ~reported), axis=0)
        same = jax.tree.map(
            lambda obs, last: jnp.all((obs == last[:-1]).reshape(*active.shape, -1), axis=-1),
            batch["obses"],
            nxtobs,
        )
        continued = jnp.all(jnp.stack([active, *jax.tree.leaves(same)], axis=0), axis=0)

        arrivals = jnp.stack((still_open[:-1] & ~continued, reported), axis=1)
        ranks = jnp.cumsum(arrivals, dtype=jnp.int32).reshape(arrivals.shape) - 1
        arrivals = jnp.where(arrivals, (state.term_write + ranks) % slots, slots)
        term_slot = jnp.minimum(
            jnp.pad(arrivals[:, 0], ((0, 1), (0, 0)), constant_values=slots),
            jnp.pad(arrivals[:, 1], ((1, 0), (0, 0)), constant_values=slots),
        )
        ends = term_slot < slots

        rows = {**batch, "ends": ends[1:], "term_slot": term_slot[1:], "valid": active}
        buf = trajectory_buffer.add(
            state.buf, jax.tree.map(lambda v: v.swapaxes(0, 1), rows)
        )
        experience = dict(buf.experience)
        last_col = (state.steps - 1) % self._times
        experience["ends"] = experience["ends"].at[:, last_col].max(ends[0])
        experience["term_slot"] = experience["term_slot"].at[:, last_col].min(term_slot[0])

        step = jnp.broadcast_to(state.steps - 1 + jnp.arange(count + 1)[:, None], ends.shape)
        row = jnp.arange(self.worker_size, dtype=jnp.int32) * self._times + step % self._times
        lost = {
            k: state.terminal[k].at[term_slot].get(mode="fill", fill_value=-1)
            for k in ("row", "step")
        }
        terminal = jax.tree.map(
            lambda ring, val: ring.at[term_slot].set(val, mode="drop"),
            state.terminal,
            {"obses": nxtobs, "row": row, "step": step},
        )
        state = state._replace(
            buf=buf.replace(experience=experience),
            terminal=terminal,
            term_write=(state.term_write + jnp.sum(ends, dtype=jnp.int32)) % slots,
            steps=state.steps + count,
            last_nxtobs={
                k: jnp.where(
                    jnp.expand_dims(still_open[-1], range(1, v.ndim - 1)),
                    v[-1],
                    0,
                )
                for k, v in nxtobs.items()
            },
            last_open=still_open[-1],
        )
        return self._update_live(state, count, lost), pending

    def _update_live(
        self, state: _DeviceState, count: int, lost: dict[str, jax.Array]
    ) -> _DeviceState:
        old_steps = state.steps - count
        workers = jnp.arange(self.worker_size, dtype=jnp.int32)[:, None]
        k = jnp.arange(count, dtype=jnp.int32)[None, :]

        # Overwritten columns in this write block.
        ow_steps = old_steps + k
        ow_cols = ow_steps % self._times
        overwritten = (workers * self._times + ow_cols).reshape(-1)

        # Starts whose lookahead window [s, s + depth] just completed.
        fresh_steps = old_steps - self.depth + k
        fresh_cols = fresh_steps % self._times
        fresh_raw = workers * self._times + fresh_cols
        fresh = jnp.where(fresh_steps >= 0, fresh_raw, state.live.size).reshape(-1)

        # Starts whose lookahead window depended on a terminal observation evicted from the ring.
        lost_step = lost["step"][..., None] - jnp.arange(self.depth, dtype=jnp.int32)
        lost_row = (lost["row"][..., None] // self._times) * self._times + lost_step % self._times
        still_stored = (lost["step"][..., None] >= 0) & (
            lost_step >= jnp.maximum(state.steps - self._times, 0)
        )
        orphaned = jnp.where(still_stored, lost_row, state.live.size).reshape(-1)

        valid = state.buf.experience["valid"].reshape(-1)
        live = state.live.at[overwritten].set(False, mode="drop")
        live = live.at[fresh].set(valid.at[fresh].get(mode="fill", fill_value=False), mode="drop")
        live = live.at[orphaned].set(False, mode="drop")

        blocks = live.reshape(-1, BLOCK)
        counts = state.block_counts
        touched_rows = jnp.concatenate((overwritten, fresh, orphaned))
        if touched_rows.size < len(blocks):
            touched = touched_rows // BLOCK
            sums = jnp.sum(blocks.at[touched].get(mode="fill", fill_value=False), axis=1)
            counts = counts.at[touched].set(sums, mode="drop")
        else:
            counts = jnp.sum(blocks, axis=1)
        return state._replace(live=live, block_counts=counts)

    def require_sampleable(self, beta: float = 0.4) -> None:
        del beta
        if not self._sample_ready and len(self) == 0:
            raise ValueError("Cannot sample from empty device replay buffer")
        self._sample_ready = True

    def _uniform_rows(self, state: _DeviceState, key: jax.Array, batch_size: int) -> jax.Array:
        ends = jnp.cumsum(state.block_counts)
        ranks = jax.random.randint(key, (batch_size,), 0, ends[-1])
        blocks = jnp.searchsorted(ends, ranks, side="right", method="scan_unrolled")
        ranks = ranks - (ends - state.block_counts)[blocks]
        live = jnp.cumsum(state.live.reshape(-1, BLOCK)[blocks], axis=1)
        return blocks * BLOCK + jnp.argmax(live > ranks[:, None], axis=1)

    def _sample_series(
        self,
        state: _DeviceState,
        key: jax.Array,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> tuple[jax.Array, dict[str, Any]]:
        del beta, uniform
        if sequence_length is not None:
            raise NotImplementedError("FlashbaxDeviceReplayBuffer supports transition sampling only")
        key, sample_key = jax.random.split(key)
        rows = self._uniform_rows(state, sample_key, batch_size)

        stored = state.buf.experience
        workers = rows // self._times
        starts = rows % self._times
        positions = jnp.arange(self.depth, dtype=jnp.int32)
        cols = (starts[:, None] + positions[None, :]) % self._times

        ends = stored["ends"][workers[:, None], cols]
        ended = jnp.any(ends, axis=1)
        steps = jnp.where(ended, jnp.argmax(ends, axis=1) + 1, self.depth)
        last = steps - 1
        filled = positions[None, :] < steps[:, None]

        samples = jnp.arange(batch_size, dtype=jnp.int32)
        win_rewards = stored["rewards"][workers[:, None], cols]
        win_terminateds = stored["terminateds"][workers[:, None], cols]
        win_term_slots = stored["term_slot"][workers[:, None], cols]

        discounts = jnp.power(jnp.asarray(self.gamma, jnp.float32), positions)
        returns = jnp.sum(jnp.where(filled, win_rewards * discounts[None, :], 0.0), axis=1)
        terminateds = win_terminateds[samples, last].astype(jnp.float32)
        slots = win_term_slots[samples, last]
        actions = stored["actions"][workers, starts]

        next_cols = (starts + steps) % self._times
        pair_cols = jnp.stack((starts, next_cols), axis=1)
        terminal_mask = jnp.stack((jnp.zeros_like(ended), ended), axis=1)

        def build_series(obs_ring: jax.Array, term_ring: jax.Array) -> jax.Array:
            pairs = obs_ring[workers[:, None], pair_cols]
            mask = jnp.expand_dims(terminal_mask, range(2, pairs.ndim))
            return jnp.where(mask, term_ring[slots, None], pairs)

        obs_series = jax.tree.map(build_series, stored["obses"], state.terminal["obses"])
        return key, {
            "obs_series": obs_series,
            "actions": actions,
            "rewards": returns[:, None],
            "terminateds": terminateds[:, None],
        }

    def sample_series(
        self,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> dict[str, Any]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.require_sampleable(beta)
        self._key, batch = self._sample_series_compiled(
            self.state,
            self._key,
            batch_size,
            beta,
            sequence_length=sequence_length,
            uniform=uniform,
        )
        return batch

    def _update_priorities(self, state: Any, indexes: Any, priorities: Any) -> Any:
        del state, indexes, priorities
        raise ValueError("Priority updates require prioritized replay")


# ==================================================================================================
# RLPD 50/50 Offline/Online Mixed Replay Buffers (Host NumPy & Device Flashbax)
# ==================================================================================================
class _MixedBase:
    def __init__(self, online: Any, offline: Any, dataset: OfflineDataset, need: LocalReplayNeed):
        self.online = online
        self.offline = offline
        self.offline_ratio = float(need.offline_ratio)
        self._unit_batch_size = need.batch_size
        self._dataset: OfflineDataset | None = dataset

    def seed_normalizers(self, reward_normalizer: Any, obs_rms: Any = None) -> None:
        """Seed reward/observation normalizers from the offline dataset once before rollout."""
        dataset, self._dataset = self._dataset, None
        if dataset is None:
            raise ValueError("Offline statistics have already been seeded")
        if reward_normalizer is not None:
            reward_normalizer.seed_returns(dataset.discounted_returns(reward_normalizer.gamma))
        if obs_rms is not None:
            obs_rms.update(dataset.obses)

    def __len__(self) -> int:
        return len(self.offline if self.offline_ratio == 1.0 else self.online)

    def add(
        self,
        obs_t: Any,
        action: Any,
        reward: Any,
        nxtobs_t: Any,
        terminated: Any,
        truncated: Any = False,
        store_mask: Any = None,
    ) -> None:
        self.online.add(obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask)

    def series_spec(
        self, *, sequence_length: int | None = None
    ) -> dict[str, tuple[int, int | None]]:
        spec = self.online.series_spec(sequence_length=sequence_length)
        if spec != self.offline.series_spec(sequence_length=sequence_length):
            raise ValueError("Online and offline replay series layouts differ")
        return spec


class NumpyMixedReplayBuffer(_MixedBase, ReplayBuffer):
    """Host RLPD replay mixing online and frozen offline NumPy buffers within every minibatch."""

    def __init__(self, online: NumpyReplayBuffer, dataset: OfflineDataset, need: LocalReplayNeed):
        offline = NumpyReplayBuffer(
            replace(
                need,
                buffer_size=len(dataset),
                worker_size=1,
                priority=None,
                memory_backend="cpu",
                device=None,
                offline_data=None,
                offline_ratio=0.0,
            )
        )
        for ep in dataset.split_episodes():
            for i in range(ep.start, ep.stop):
                row = slice(i, i + 1)
                offline.add(
                    {k: v[row] for k, v in dataset.obses.items()},
                    dataset.actions[row],
                    dataset.rewards[row],
                    {k: v[row] for k, v in dataset.nxtobses.items()},
                    dataset.terminateds[row],
                    dataset.truncateds[row],
                )
        if len(offline) != len(dataset):
            raise ValueError(
                f"Offline replay retained {len(offline)}/{len(dataset)} transitions"
            )
        super().__init__(online, offline, dataset, need)

    def sample_series(
        self,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> dict[str, Any]:
        unit = self._unit_batch_size
        if not batch_size or unit is None or batch_size % unit:
            unit = batch_size
        n_on, n_off = _split_batch(unit, self.offline_ratio)
        chunks = batch_size // unit
        if n_off == 0:
            return self.online.sample_series(
                batch_size, beta, sequence_length=sequence_length, uniform=uniform
            )
        off_batch = self.offline.sample_series(
            chunks * n_off, sequence_length=sequence_length, uniform=True
        )
        if n_on == 0:
            return off_batch
        on_batch = self.online.sample_series(
            chunks * n_on, beta, sequence_length=sequence_length, uniform=uniform
        )

        def mix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            tail = a.shape[1:]
            return np.concatenate(
                (a.reshape(chunks, n_on, *tail), b.reshape(chunks, n_off, *tail)), axis=1
            ).reshape(batch_size, *tail)

        return jax.tree.map(mix, on_batch, off_batch)


def _pack_episode_lanes(episodes: list[slice], num_lanes: int) -> np.ndarray:
    """Greedily pack whole episodes onto ``num_lanes`` lanes; -1 marks inactive tail steps."""
    lanes = [(0, i) for i in range(num_lanes)]
    placements: list[tuple[slice, int, slice]] = []
    for ep in sorted(episodes, key=lambda s: s.start - s.stop):
        start, lane = heappop(lanes)
        stop = start + (ep.stop - ep.start)
        placements.append((ep, lane, slice(start, stop)))
        heappush(lanes, (stop, lane))
    total_len = max(lanes)[0]
    rows = np.full((total_len, num_lanes), -1, dtype=np.int64)
    for ep, lane, times in placements:
        rows[times, lane] = np.arange(ep.start, ep.stop, dtype=np.int64)
    return rows


def _build_device_offline(
    online: FlashbaxDeviceReplayBuffer, dataset: OfflineDataset, need: LocalReplayNeed
) -> FlashbaxDeviceReplayBuffer:
    episodes = dataset.split_episodes()
    longest = max(ep.stop - ep.start for ep in episodes)
    num_lanes = max(1, min(64, len(dataset) // longest))
    rows = _pack_episode_lanes(episodes, num_lanes)

    offline = FlashbaxDeviceReplayBuffer(
        replace(
            need,
            buffer_size=int(rows.size),
            worker_size=int(rows.shape[1]),
            priority=None,
            device=online.device,
            offline_data=None,
            offline_ratio=0.0,
        ),
        min_terminal_slots=len(episodes),
    )
    # Pad trailing inactive steps so every real transition completes its n-step lookahead window.
    padded = np.pad(rows, ((0, online.depth), (0, 0)), constant_values=-1)
    safe_idx = np.maximum(padded, 0)
    batch = {
        "obses": dataset.obses,
        "nxtobses": dataset.nxtobses,
        "actions": dataset.actions,
        "rewards": dataset.rewards,
        "terminateds": dataset.terminateds,
    }
    state, pending = offline.state, offline._pending
    chunk = offline._staging_steps
    for start in range(0, len(padded), chunk):
        sl = slice(start, start + chunk)
        idx = safe_idx[sl]
        active = padded[sl] >= 0
        inputs = (
            jax.tree.map(lambda a: a[idx], batch),
            dataset.truncateds[idx] & active,
            active,
        )
        state, pending = offline._add_compiled(
            state, pending, *jax.device_put(inputs, online.device)
        )
    offline.state, offline._pending = state, pending
    if len(offline) != len(dataset):
        raise ValueError(
            f"Device offline replay retained {len(offline)}/{len(dataset)} transitions"
        )
    return offline


class _MixedDeviceState(NamedTuple):
    online: _DeviceState
    offline: _DeviceState


class DeviceMixedReplayBuffer(_MixedBase, DeviceSeriesReplay):
    """Zero-copy GPU/device RLPD mixed replay carrying both online and frozen offline states."""

    def __init__(
        self, online: FlashbaxDeviceReplayBuffer, dataset: OfflineDataset, need: LocalReplayNeed
    ):
        offline = _build_device_offline(online, dataset, need)
        super().__init__(online, offline, dataset, need)
        self.device = online.device
        self._sample_series_compiled = jax.jit(
            self._sample_series,
            static_argnames=("batch_size", "beta", "sequence_length", "uniform"),
        )

    @property
    def state(self) -> _MixedDeviceState:
        return _MixedDeviceState(self.online.state, self.offline.state)

    @state.setter
    def state(self, value: _MixedDeviceState) -> None:
        self.online.state, self.offline.state = value

    @property
    def _key(self) -> jax.Array:
        return self.online._key

    @_key.setter
    def _key(self, value: jax.Array) -> None:
        self.online._key = value

    @property
    def _pending(self) -> Any:
        return self.online._pending

    @_pending.setter
    def _pending(self, value: Any) -> None:
        self.online._pending = value

    def flush(self) -> None:
        self.online.flush()

    def prepare_add(
        self, obs: Any, action: Any, rewards: Any, next_obs: Any, terminated: Any, truncated: Any
    ) -> Any:
        return self.online.prepare_add(obs, action, rewards, next_obs, terminated, truncated)

    def _add(
        self, state: _MixedDeviceState, pending: Any, batch: Any, truncated: Any, active: Any
    ) -> tuple[_MixedDeviceState, Any]:
        online, pending = self.online._add(state.online, pending, batch, truncated, active)
        return _MixedDeviceState(online, state.offline), pending

    def require_sampleable(self, beta: float = 0.4) -> None:
        if self.offline_ratio < 1.0:
            self.online.require_sampleable(beta)
        if self.offline_ratio > 0.0:
            self.offline.require_sampleable(0.0)

    def _sample_series(
        self,
        state: _MixedDeviceState,
        key: jax.Array,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> tuple[jax.Array, dict[str, Any]]:
        n_on, n_off = _split_batch(batch_size, self.offline_ratio)
        key, key_on, key_off = jax.random.split(key, 3)
        if n_on:
            _, on_batch = self.online._sample_series(
                state.online, key_on, n_on, beta, sequence_length=sequence_length, uniform=uniform
            )
            if not n_off:
                return key, on_batch
        _, off_batch = self.offline._sample_series(
            state.offline, key_off, n_off, 0.0, sequence_length=sequence_length, uniform=True
        )
        if not n_on:
            return key, off_batch
        return key, jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=0), on_batch, off_batch)

    def sample_series(
        self,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> dict[str, Any]:
        self.require_sampleable(beta)
        self._key, batch = self._sample_series_compiled(
            self.state,
            self._key,
            batch_size,
            beta,
            sequence_length=sequence_length,
            uniform=uniform,
        )
        return batch

    def _update_priorities(self, state: Any, indexes: Any, priorities: Any) -> Any:
        del state, indexes, priorities
        raise ValueError("Priority updates require prioritized replay")


def make_allex_replay_factory() -> ReplayBufferFactory:
    """Create a ``jaxbl`` ``ReplayBufferFactory`` supporting CPU NumPy, GPU Flashbax, and RLPD mixing."""

    def factory(need: LocalReplayNeed) -> ReplayBuffer:
        dataset: OfflineDataset | None = None
        if need.offline_data is not None and need.offline_ratio > 0.0:
            dataset = load_offline_dataset(
                need.offline_data, need.observation_space, need.action_shape_or_n
            )

        if need.memory_backend == "gpu":
            online_dev = FlashbaxDeviceReplayBuffer(need)
            if dataset is not None:
                return DeviceMixedReplayBuffer(online_dev, dataset, need)
            return online_dev

        online_cpu = NumpyReplayBuffer(need)
        if dataset is not None:
            return NumpyMixedReplayBuffer(online_cpu, dataset, need)
        return online_cpu

    return factory


__all__ = [
    "DeviceMixedReplayBuffer",
    "FlashbaxDeviceReplayBuffer",
    "NumpyMixedReplayBuffer",
    "NumpyReplayBuffer",
    "make_allex_replay_factory",
]
