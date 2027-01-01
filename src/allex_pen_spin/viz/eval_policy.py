"""Pure-Python ``jaxbl`` FlashSAC checkpoint loader and rollout recorder.

Loads saved ``jaxbl`` FlashSAC actor checkpoints using ``allex_pen_spin.training`` (zero
dependency on ``jax-baseline``'s ``experiments`` or ``model_builder`` trees) and supports two
inference engines:
- ``backend="numpy"`` (default): exact CPU NumPy execution of FlashSAC's UnitBatchNorm +
  Residual Encoder + RMSNorm + tanh(mean) actor (< 1e-6 parity vs Flax, zero JIT warmup,
  and zero GPU VRAM contention).
- ``backend="flax"``: delegates directly to ``allex_pen_spin.training.flashsac_model``
  on the CPU JAX device.

``record_env_rollout`` works with any environment exposing ``reset()``, ``step(action)``,
and ``render()`` — including Gymnasium envs, JAXBL ``MjlabSingleEnv`` /
``MjlabVectorizedEnv`` (automatically entering ``rendering_context()``), raw mjlab
``ManagerBasedRlEnv``, and custom mock envs.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .. import paths
from ..core import allex_hand as hand
from ..core import task_spec as task
from ..core.blind_spec import compute_transverse_ang_vel
from .hud import draw_rollout_hud
from .video import save_mp4_and_gif

InferenceBackend = Literal["numpy", "flax"]


# --- jax-baseline discovery & checkpoint path resolution ------------------------------------------
def _ensure_jax_baseline_importable(jax_baseline_root: str | Path | None = None) -> Path | None:
    """Ensure ``jaxbl`` is importable (already satisfied via editable ``pip install -e``)."""
    try:
        import jaxbl.FlashSAC.flashsac  # noqa: F401

        return None
    except ImportError:
        pass

    candidates: list[Path] = []
    if jax_baseline_root is not None:
        candidates.append(Path(jax_baseline_root))
    env_root = os.environ.get("JAX_BASELINE_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(paths.REPO_ROOT.parent / "jax-baseline")  # Sibling checkout, as in the README.

    for root in candidates:
        if (root / "src" / "jaxbl").is_dir():
            sp = str((root / "src").resolve())
            if sp not in sys.path:
                sys.path.insert(0, sp)
            return root.resolve()
    return None


def resolve_checkpoint_paths(checkpoint_path: str | Path) -> tuple[Path, Path | None]:
    """Locate ``(params_dir, run_json_path_or_none)`` from a run dir or ``params`` dir."""
    root = Path(checkpoint_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {root}")

    if (root / "arrays.npy").is_file() and (root / "tree.pkl").is_file():
        params_dir = root
        run_json = root.parent / "run.json"
        return params_dir, run_json if run_json.is_file() else None

    if (root / "params" / "arrays.npy").is_file() and (root / "params" / "tree.pkl").is_file():
        params_dir = root / "params"
        run_json = root / "run.json"
        return params_dir, run_json if run_json.is_file() else None

    # Allow passing a parent log directory if it holds exactly one params/ checkpoint.
    matches = sorted(root.glob("**/params/arrays.npy"))
    if len(matches) == 1 and (matches[0].parent / "tree.pkl").is_file():
        params_dir = matches[0].parent
        run_json = params_dir.parent / "run.json"
        return params_dir, run_json if run_json.is_file() else None

    raise FileNotFoundError(
        f"Expected arrays.npy and tree.pkl under {root} or {root / 'params'} "
        f"(found {len(matches)} nested checkpoint(s))"
    )


# --- Observation helpers --------------------------------------------------------------------------
def _to_numpy(value: Any) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        numpy_fn = getattr(value, "numpy", None)
        if callable(numpy_fn):
            value = numpy_fn()
    return np.asarray(value)


def _flatten_mapping(value: Any, prefix: str = "") -> dict[str, np.ndarray]:
    if isinstance(value, Mapping):
        out: dict[str, np.ndarray] = {}
        for k, v in value.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_mapping(v, path))
        return out
    return {prefix or "obs": _to_numpy(value)}


def normalize_obs_for_jaxbl(
    obs: Any,
    *,
    observation_key: str | None = None,
    share_actor_obs: bool = False,
) -> dict[str, np.ndarray]:
    """Mirror ``jax-baseline`` ``env_builder.observations.normalize_observation`` cleanly."""
    if not isinstance(obs, Mapping):
        key = f"unified_{observation_key}" if observation_key else "unified_obs"
        return {key: _to_numpy(obs)}

    # Already role-prefixed (e.g., from JAXBL SingleEnv / VectorizedEnv).
    if obs and all(
        isinstance(k, str) and k.startswith(("unified_", "actor_", "critic_")) for k in obs
    ):
        return {k: _to_numpy(v) for k, v in sorted(obs.items())}

    if observation_key:
        cur: Any = obs
        for part in observation_key.split("."):
            cur = cur[part]
        leaves = _flatten_mapping(cur, observation_key)
        return {f"unified_{k}": v for k, v in sorted(leaves.items())}

    actors = {"actor", "policy"} & obs.keys() if "critic" in obs else set()
    if not actors:
        leaves = _flatten_mapping(obs)
        return {f"unified_{k}": v for k, v in sorted(leaves.items())}

    actor_group = min(actors)
    roles = {actor_group: "unified" if share_actor_obs else "actor", "critic": "critic"}
    selected: dict[str, np.ndarray] = {}
    for group, child in obs.items():
        role = roles.get(group, "unified")
        leaves = _flatten_mapping(child, "" if group in roles else str(group))
        for k, v in leaves.items():
            selected[f"{role}_{k}"] = v
    return dict(sorted(selected.items()))


def _apply_obs_rms(
    norm_obs: dict[str, np.ndarray],
    obs_rms_state: Mapping[str, Any] | None,
    clip: float = 10.0,
) -> dict[str, np.ndarray]:
    if not obs_rms_state:
        return norm_obs
    # FlashSAC RunningMeanStd uses plural keys. DAgger exports the singular layout too.
    mean_map = obs_rms_state.get("mean", obs_rms_state.get("means", {}))
    var_map = obs_rms_state.get("var", obs_rms_state.get("vars", {}))
    eps = float(obs_rms_state.get("epsilon", 1e-8))
    out: dict[str, np.ndarray] = {}
    for k, v in norm_obs.items():
        if k in mean_map and k in var_map:
            mean = np.asarray(mean_map[k], dtype=np.float32)
            var = np.asarray(var_map[k], dtype=np.float32)
            arr = (v.astype(np.float32) - mean) / np.sqrt(var + eps)
            out[k] = np.clip(arr, -clip, clip)
        else:
            out[k] = v.astype(np.float32)
    return out


# --- Pure-NumPy FlashSAC Actor --------------------------------------------------------------------
def _np_activation(name: str, x: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "silu":
        return x * (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))
    if name == "elu":
        return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))
    if name == "leaky_relu":
        return np.where(x >= 0.0, x, 0.01 * x)
    if name == "gelu":
        # Matches jax.nn.gelu(approximate=True) default in JAX.
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x**3))))
    if name == "identity":
        return x
    raise ValueError(f"Unsupported activation {name!r}")


def _unit_batch_norm_np(
    x: np.ndarray,
    params: Mapping[str, Any],
    batch_stats: Mapping[str, Any],
) -> np.ndarray:
    mean = np.asarray(batch_stats["mean"], dtype=np.float32)
    var = np.asarray(batch_stats["var"], dtype=np.float32)
    scale = np.asarray(params["scale"], dtype=np.float32)
    bias = np.asarray(params["bias"], dtype=np.float32)
    return (x - mean) * (1.0 / np.sqrt(var + np.float32(1e-5))) * scale + bias


def _flashsac_actor_forward_np(
    x: np.ndarray,
    policy_params: Mapping[str, Any],
    activation: str = "relu",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy forward pass of ``allex_pen_spin.training.flashsac_model.Actor``."""
    act_p = policy_params["params"]["act"]
    act_bs = policy_params["batch_stats"]["act"]
    enc_p = act_p["Encoder_0"]
    enc_bs = act_bs["Encoder_0"]

    h = np.asarray(x, dtype=np.float32)
    h = _unit_batch_norm_np(h, enc_p["input_norm"], enc_bs["input_norm"])
    h = h @ np.asarray(enc_p["embed"]["kernel"], dtype=np.float32)

    block = 0
    while f"block_{block}_expand" in enc_p:
        proj_key = f"block_{block}_project"
        if proj_key in enc_p:
            h = h @ np.asarray(enc_p[proj_key]["kernel"], dtype=np.float32)
        residual = h
        h = h @ np.asarray(enc_p[f"block_{block}_expand"]["kernel"], dtype=np.float32)
        h = _unit_batch_norm_np(h, enc_p[f"block_{block}_norm1"], enc_bs[f"block_{block}_norm1"])
        h = _np_activation(activation, h)
        h = h @ np.asarray(enc_p[f"block_{block}_contract"]["kernel"], dtype=np.float32)
        h = _unit_batch_norm_np(h, enc_p[f"block_{block}_norm2"], enc_bs[f"block_{block}_norm2"])
        h = _np_activation(activation, h) + residual
        block += 1

    # Flax nn.RMSNorm(epsilon=1e-6)
    rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + np.float32(1e-6))
    h = (h / rms) * np.asarray(enc_p["post_norm"]["scale"], dtype=np.float32)

    mean = h @ np.asarray(act_p["mean"]["kernel"], dtype=np.float32) + np.asarray(
        act_p["mean"]["bias"], dtype=np.float32
    )
    raw_log_std = h @ np.asarray(act_p["std"]["kernel"], dtype=np.float32) + np.asarray(
        act_p["std"]["bias"], dtype=np.float32
    )
    log_std = np.float32(-10.0) + np.float32(6.0) * (np.float32(1.0) + np.tanh(raw_log_std))
    return mean, log_std


def _infer_actor_spec_from_params(policy_params: Mapping[str, Any]) -> tuple[int, tuple[int, ...], int]:
    act_p = policy_params["params"]["act"]
    enc_p = act_p["Encoder_0"]
    actor_dim = int(np.asarray(enc_p["input_norm"]["scale"]).shape[0])
    blocks: list[int] = []
    block = 0
    while f"block_{block}_contract" in enc_p:
        blocks.append(int(np.asarray(enc_p[f"block_{block}_contract"]["kernel"]).shape[-1]))
        block += 1
    action_dim = int(np.asarray(act_p["mean"]["bias"]).shape[0])
    return actor_dim, tuple(blocks), action_dim


class LoadedFlashSACPolicy:
    """Callable deterministic evaluation policy backed by a ``jax-baseline`` FlashSAC checkpoint."""

    def __init__(
        self,
        policy_params: Mapping[str, Any],
        *,
        actor_dim: int,
        action_dim: int,
        blocks: tuple[int, ...],
        activation: str = "relu",
        observation_space: Mapping[str, Sequence[int]] | None = None,
        share_actor_obs: bool = False,
        observation_key: str | None = None,
        obs_rms_state: Mapping[str, Any] | None = None,
        backend: InferenceBackend = "numpy",
        flax_actor_fn: Callable[..., Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.policy_params = policy_params
        self.actor_dim = actor_dim
        self.action_dim = action_dim
        self.blocks = blocks
        self.activation = activation
        self.observation_space = dict(observation_space) if observation_space else None
        self.share_actor_obs = share_actor_obs
        self.observation_key = observation_key
        self.obs_rms_state = obs_rms_state
        self.backend = backend
        self._flax_actor_fn = flax_actor_fn
        self.metadata = metadata or {}

        if self.observation_space:
            self.actor_keys = tuple(
                k for k in self.observation_space if k.startswith(("unified_", "actor_"))
            )
        else:
            self.actor_keys = ("unified_obs",)

    def _prepare_dict_obs(self, obs: Any) -> tuple[dict[str, np.ndarray], bool]:
        """Return ``(batched_obs_dict, was_unbatched)`` matching actor role keys."""
        norm = normalize_obs_for_jaxbl(
            obs,
            observation_key=self.observation_key,
            share_actor_obs=self.share_actor_obs,
        )
        # If the checkpoint expects unified_* vs actor_* (e.g., trained with share_actor_obs
        # but evaluated on raw dict with different flag), bridge cleanly when unambiguous.
        if self.observation_space:
            expected_actor = [k for k in self.actor_keys]
            if not all(k in norm for k in expected_actor):
                remapped: dict[str, np.ndarray] = {}
                for exp_k in expected_actor:
                    suffix = exp_k.split("_", 1)[1]
                    if exp_k in norm:
                        remapped[exp_k] = norm[exp_k]
                    elif f"actor_{suffix}" in norm:
                        remapped[exp_k] = norm[f"actor_{suffix}"]
                    elif f"unified_{suffix}" in norm:
                        remapped[exp_k] = norm[f"unified_{suffix}"]
                    elif len(expected_actor) == 1 and len(norm) == 1:
                        remapped[exp_k] = next(iter(norm.values()))
                    elif len(expected_actor) == 1:
                        for cand in ("actor_obs", "unified_obs", "actor_policy", "unified_policy"):
                            if cand in norm:
                                remapped[exp_k] = norm[cand]
                                break
                if all(k in remapped for k in expected_actor):
                    norm = remapped

        actor_keys = [k for k in self.actor_keys if k in norm]
        if not actor_keys:
            actor_keys = [k for k in norm if k.startswith(("unified_", "actor_"))] or list(norm)

        # Detect batched vs single observation using expected leaf rank (1D vector -> unbatched).
        sample = norm[actor_keys[0]]
        unbatched = sample.ndim == 1
        batched: dict[str, np.ndarray] = {}
        for k in actor_keys:
            arr = norm[k].astype(np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            batched[k] = arr

        batched = _apply_obs_rms(batched, self.obs_rms_state)
        return batched, unbatched

    def __call__(self, obs: Any) -> np.ndarray:
        """Compute deterministic ``tanh(mean)`` action in ``[-1, 1]``."""
        batched, unbatched = self._prepare_dict_obs(obs)

        if self.backend == "flax" and self._flax_actor_fn is not None:
            import jax
            import jax.numpy as jnp

            cpu = jax.devices("cpu")[0]
            with jax.default_device(cpu):
                j_obs = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in batched.items()}
                (mean, _), _ = self._flax_actor_fn(self.policy_params, None, j_obs, False)
                action = np.asarray(jnp.tanh(mean), dtype=np.float32)
        else:
            keys = [k for k in self.actor_keys if k in batched] or list(batched)
            feat = np.concatenate([batched[k] for k in keys], axis=-1)
            if feat.shape[-1] != self.actor_dim:
                raise ValueError(
                    f"Actor observation dimension mismatch: got {feat.shape[-1]}, "
                    f"checkpoint expects {self.actor_dim} (keys={keys})"
                )
            mean, _ = _flashsac_actor_forward_np(feat, self.policy_params, activation=self.activation)
            action = np.tanh(mean).astype(np.float32)

        return action[0] if unbatched else action


def load_flashsac_policy(
    checkpoint_path: str | Path,
    *,
    use_eval_snapshot: bool = True,
    backend: InferenceBackend = "numpy",
    jax_baseline_root: str | Path | None = None,
) -> LoadedFlashSACPolicy:
    """Load a ``jax-baseline`` FlashSAC checkpoint into a deterministic callable policy."""
    if backend not in ("numpy", "flax"):
        raise ValueError(f"backend must be 'numpy' or 'flax', got {backend!r}")

    _ensure_jax_baseline_importable(jax_baseline_root)
    params_dir, run_json_path = resolve_checkpoint_paths(checkpoint_path)

    from ..training.checkpoint import FileCheckpointStore

    restored = FileCheckpointStore().restore(str(params_dir))

    # Extract policy variables + optional obs_rms_state from CheckpointState, FlashSACCheckpointParams, or raw dict.
    used_eval_snapshot = False
    obs_rms_state = None
    train_steps_count = None
    if hasattr(restored, "params") and hasattr(restored, "eval_snapshot"):
        train_steps_count = int(np.asarray(getattr(restored, "train_steps_count", 0)).item())
        if use_eval_snapshot and restored.eval_snapshot is not None and "policy" in restored.eval_snapshot:
            policy_params = restored.eval_snapshot["policy"]
            used_eval_snapshot = True
            obs_rms_state = getattr(restored, "checkpoint_obs_rms_state", None) or getattr(
                restored, "obs_rms_state", None
            )
        else:
            bundle = restored.params
            policy_params = bundle.policy_params if hasattr(bundle, "policy_params") else bundle
            obs_rms_state = getattr(restored, "obs_rms_state", None)
    elif hasattr(restored, "policy_params"):
        policy_params = restored.policy_params
    elif isinstance(restored, Mapping) and "params" in restored and "batch_stats" in restored:
        policy_params = restored
    else:
        raise TypeError(f"Unrecognized FlashSAC checkpoint object of type {type(restored).__name__}")

    actor_dim, blocks, action_dim = _infer_actor_spec_from_params(policy_params)
    activation = "relu"
    obs_space: dict[str, list[int]] | None = None
    share_actor_obs = False
    observation_key = None
    env_id = None
    actor_model_dict: dict[str, Any] | None = None
    critic_model_dict: dict[str, Any] | None = None

    if run_json_path is not None:
        run_meta = json.loads(run_json_path.read_text(encoding="utf-8"))
        models = run_meta.get("models", {})
        actor_model_dict = models.get("actor_model")
        critic_model_dict = models.get("critic_model")
        if isinstance(actor_model_dict, Mapping):
            activation = str(actor_model_dict.get("activation", activation))
        args_meta = run_meta.get("arguments", {})
        share_actor_obs = bool(args_meta.get("env_share_actor_obs", False))
        observation_key = args_meta.get("env_observation_key")
        train_envs = run_meta.get("environments", {}).get("training") or []
        if train_envs and isinstance(train_envs[0], Mapping):
            obs_space = train_envs[0].get("observation_space")
            env_id = train_envs[0].get("env_id")

    if obs_space is None:
        key = "unified_obs" if share_actor_obs else "actor_obs"
        obs_space = {key: [actor_dim]}

    flax_actor_fn = None
    if backend == "flax":
        import jax
        from ..training.flashsac_model import FlashSACNetworkConfig, make_flashsac_model_builder

        actor_blocks = (
            tuple(int(b) for b in actor_model_dict.get("blocks", blocks))
            if isinstance(actor_model_dict, Mapping)
            else blocks
        )
        critic_blocks = (
            tuple(int(b) for b in critic_model_dict.get("blocks", blocks))
            if isinstance(critic_model_dict, Mapping)
            else blocks
        )
        critic_act = (
            str(critic_model_dict.get("activation", activation))
            if isinstance(critic_model_dict, Mapping)
            else activation
        )
        actor_cfg = FlashSACNetworkConfig(blocks=actor_blocks, activation=activation, compute_dtype="float32")
        critic_cfg = FlashSACNetworkConfig(blocks=critic_blocks, activation=critic_act, compute_dtype="float32")
        policy_kwargs = {"actor_model": actor_cfg, "critic_model": critic_cfg, "compute_dtype": "float32"}
        flax_space = {
            k: list(v) for k, v in obs_space.items() if k.startswith(("unified_", "actor_"))
        }
        if not flax_space:
            flax_space = {"unified_obs": [actor_dim]}
        if not any(k.startswith(("unified_", "critic_")) for k in flax_space):
            flax_space["critic_dummy"] = [1]
        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu):
            builder = make_flashsac_model_builder(
                actor_blocks=actor_blocks,
                critic_blocks=critic_blocks,
                activation=activation,
                compute_dtype="float32",
            )
            flax_actor_fn, _ = builder(flax_space, [action_dim], policy_kwargs)()
            policy_params = jax.tree.map(lambda a: jax.device_put(np.asarray(a), cpu), policy_params)

    metadata = {
        "params_dir": str(params_dir),
        "run_json": str(run_json_path) if run_json_path else None,
        "train_steps_count": train_steps_count,
        "actor_dim": actor_dim,
        "action_dim": action_dim,
        "blocks": list(blocks),
        "activation": activation,
        "used_eval_snapshot": used_eval_snapshot,
        "env_id": env_id,
        "share_actor_obs": share_actor_obs,
        "observation_key": observation_key,
        "backend": backend,
    }
    return LoadedFlashSACPolicy(
        policy_params,
        actor_dim=actor_dim,
        action_dim=action_dim,
        blocks=blocks,
        activation=activation,
        observation_space=obs_space,
        share_actor_obs=share_actor_obs,
        observation_key=observation_key,
        obs_rms_state=obs_rms_state,
        backend=backend,
        flax_actor_fn=flax_actor_fn,
        metadata=metadata,
    )


# --- Rollout metrics & backend-agnostic recorder --------------------------------------------------
@dataclass
class RolloutMetrics:
    steps: int
    survival_s: float
    cum_reward: float
    mean_step_reward: float
    terminated: bool
    truncated: bool
    termination_reason: str
    mean_pen_pos_err_mm: float | None = None
    p95_pen_pos_err_mm: float | None = None
    mean_pen_axis_err_deg: float | None = None
    p95_pen_axis_err_deg: float | None = None
    total_spin_rev: float | None = None
    peak_vel_ratio: float | None = None
    mean_abs_torque_norm: float | None = None
    clip_name: str | None = None
    # Reward relative to its ceiling, see docs/REWARD_CEILINGS.md. None if the environment does not expose it.
    max_step_reward: float | None = None
    max_possible_return: float | None = None  # The whole clip, tracked perfectly and without penalties.
    reward_frac_of_max: float | None = None  # Quality of the steps taken, whatever their number.
    clip_return_frac_of_max: float | None = None  # Quality times the part of the clip that was reached.
    signed_spin_rev: float | None = None  # Integral of the signed transverse rate along the command.
    mean_spin_rate_rad_s: float | None = None
    omega_cmd_rad_s: list[float] | None = None  # Last scored command, in the palm frame.
    omega_err_rad_s: float | None = None  # Mean norm of the transverse velocity tracking error.

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RolloutResult:
    mp4_path: Path
    gif_path: Path
    metrics: RolloutMetrics
    num_frames: int
    metrics_json_path: Path | None = None


def _scalar(value: Any) -> float | None:
    if value is None:
        return None
    arr = _to_numpy(value).ravel()
    if arr.size == 0:
        return None
    val = float(arr[0])
    return val if math.isfinite(val) else None


def _infer_step_dt(env: Any, explicit_dt: float | None) -> float:
    if explicit_dt is not None:
        return float(explicit_dt)
    for obj in (env, getattr(env, "unwrapped", None), getattr(env, "_vector", None)):
        if obj is None:
            continue
        inner = getattr(obj, "env", obj)
        for cand in (obj, inner):
            spec = getattr(cand, "task_spec", None)
            if spec is not None and hasattr(spec, "timing"):
                return float(spec.timing.control_dt)
            dt = getattr(cand, "step_dt", None)
            if dt is not None:
                return float(dt)
    meta = getattr(env, "metadata", None) or {}
    if meta.get("render_fps"):
        return 1.0 / float(meta["render_fps"])
    return task.DEFAULT_TASK.timing.control_dt


def _command_term(env: Any, *names: str) -> Any | None:
    """Return the first matching command term behind Gymnasium or JAXBL adapters."""
    vector = getattr(env, "_vector", None)
    for candidate in (getattr(vector, "env", None), getattr(env, "env", None), env, getattr(env, "unwrapped", None)):
        manager = getattr(candidate, "command_manager", None)
        if manager is None:
            continue
        for name in names:
            try:
                term = manager.get_term(name)
                if term is not None:
                    return term
            except (KeyError, ValueError):
                continue
    return None


def _motion_command(env: Any) -> Any | None:
    """The ``motion`` command term of a manager-based environment, also behind the JAXBL adapters."""
    return _command_term(env, "motion")


def _reward_ceilings(env: Any) -> tuple[float | None, float | None]:
    """``(largest step reward, largest return of the current clip/episode)`` of the first environment."""
    inner = getattr(env, "unwrapped", env)
    episode = getattr(inner, "_episode", None)
    if episode is not None and hasattr(inner, "max_clip_returns"):
        return float(inner.max_step_reward), float(inner.max_clip_returns[episode.clip_id])
    if getattr(inner, "max_step_reward", None) is not None:
        maximum = getattr(inner, "max_possible_return", None)
        return float(inner.max_step_reward), float(maximum) if maximum is not None else None
    command = _motion_command(env)
    if command is not None:
        step = getattr(getattr(command, "task", None), "max_step_reward", None)
        if step is not None:
            clip = int(_to_numpy(command.clip_ids).ravel()[0])
            return float(step), float(step) * (int(_to_numpy(command.library.lengths)[clip]) - 1)
    spin_cmd = _command_term(env, "spin", "spin_command")
    if spin_cmd is not None:
        spec = getattr(getattr(spin_cmd, "cfg", None), "reward_spec", None)
        step = getattr(spin_cmd, "max_step_reward", None)
        if step is None:
            step = getattr(getattr(spin_cmd, "task", None), "max_step_reward", None)
        if step is None and spec is not None and hasattr(spec, "max_step_reward"):
            step = float(spec.max_step_reward(_infer_step_dt(env, None)))
        max_ret = getattr(spin_cmd, "max_possible_return", None)
        if max_ret is None and step is not None:
            inner_env = getattr(spin_cmd, "_env", None)
            max_len = getattr(inner_env, "max_episode_length", None)
            if max_len is not None:
                max_ret = float(step) * int(max_len)
        if step is not None:
            return float(step), (float(max_ret) if max_ret is not None else None)
    # Fallback for Blind reactive Gym env via reward_spec / task_spec.
    reward_spec = getattr(inner, "reward_spec", None) or getattr(getattr(inner, "task_spec", None), "reward", None)
    timing = getattr(inner, "timing", None) or getattr(getattr(inner, "task_spec", None), "timing", None)
    if reward_spec is not None and hasattr(reward_spec, "max_rate") and timing is not None:
        step = float(reward_spec.max_rate * timing.control_dt)
        return step, float(step * timing.max_episode_steps)
    return None, None


@contextmanager
def _scene_markers(env: Any, ghost: bool, spin_axis: bool | None) -> Iterator[None]:
    """Temporarily configure the native Gym or mjlab scene markers while recording."""
    saved = []
    try:
        for name, visible, term in (
            ("show_ghost_target", ghost, _motion_command(env)),
            ("show_spin_axis", spin_axis, _command_term(env, "spin", "spin_command")),
        ):
            if visible is not None:
                for owner in (getattr(env, "unwrapped", env), term):
                    if hasattr(owner, name):
                        saved.append((owner, name, getattr(owner, name)))
                        setattr(owner, name, visible)
        yield
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)


def _vec3(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    vec = _to_numpy(value).ravel()[:3]
    return vec.copy() if vec.size == 3 and np.isfinite(vec).all() else None


def _current_spin_command(env: Any) -> np.ndarray | None:
    """Snapshot before step(). Both Gym and mjlab may replace the command in place during step."""
    value = getattr(getattr(env, "unwrapped", env), "omega_cmd_palm", None)
    if value is None:
        value = getattr(_command_term(env, "spin", "spin_command"), "command", None)
    return _vec3(value)


def _extract_telemetry(
    env: Any, obs: Any, info: Mapping[str, Any] | None, *, reset: bool = False, command: np.ndarray | None = None
) -> dict[str, Any]:
    """Read a single scored transition, never the manager's running episode averages."""
    info = info or {}
    inner = getattr(env, "unwrapped", env)
    motion = _motion_command(env)
    spin = _command_term(env, "spin", "spin_command") if motion is None else None
    term = motion if motion is not None else spin
    # mjlab caches the pre-reset outcome. Isaac exposes it only in record_post_step.
    # Never call mjlab's outcome() here, which would evaluate the reset state.
    outcome = None if reset else getattr(term, "_outcome", None)
    if not reset and spin is not None and outcome is None:
        pending = getattr(spin, "outcome", None)
        if not callable(pending):
            outcome = pending
    state = getattr(outcome, "state", None)
    metrics = getattr(outcome, "metrics", {})
    if not reset and spin is not None and outcome is None and not hasattr(spin, "outcome"):
        # Some adapters expose only per-step metrics. Never use Isaac's episode means here.
        metrics = getattr(spin, "metrics", {})
    if spin is not None and state is not None and hasattr(outcome, "travel"):
        metrics = {
            **spin.task.spin_metrics(state),
            "pen_spin_rad": outcome.travel,
            "joint_vel_max_ratio": outcome.velocity_ratio,
        }
    if state is None and callable(getattr(inner, "get_state", None)):
        try:
            state = inner.get_state()
        except (AttributeError, NotImplementedError, TypeError):
            pass

    def metric(name: str) -> float | None:
        return _scalar(info.get(name, metrics.get(name)))

    omega = _vec3(info.get("omega_cmd_palm", metrics.get("omega_cmd_palm")))
    if omega is None:
        omega = command if command is not None else _vec3(getattr(state, "omega_cmd_palm", None))
    if omega is None and spin is not None:
        omega = _vec3(getattr(spin, "command", None))
    actual = _vec3(info.get("pen_omega_perp_palm", metrics.get("pen_omega_perp_palm")))
    if actual is None and omega is not None:
        actual = _vec3(getattr(state, "pen_omega_ema_palm", None))
    if actual is None and omega is not None:
        velocity = _vec3(getattr(state, "pen_ang_vel_palm", None))
        axis = _vec3(getattr(state, "pen_axis_palm", None))
        if velocity is not None and axis is not None:
            actual = compute_transverse_ang_vel(velocity, axis)
    torque = getattr(state, "actuator_torque", None)
    if torque is not None:
        torque = _to_numpy(torque).reshape(-1, hand.NUM_ACTIVE)[0] / hand.EFFORT_LIMIT
        if not np.isfinite(torque).all():
            torque = None  # An unstable terminal state must not poison the episode mean or JSON.
    conditions = getattr(outcome, "conditions", getattr(inner, "conditions", {}))
    reason = next((name for name, flag in conditions.items() if _scalar(flag)), None)
    clip = info.get("clip")
    if clip is None and motion is not None and hasattr(motion, "library") and hasattr(motion, "clip_ids"):
        names = getattr(motion.library, "names", ())
        cid = int(_to_numpy(motion.clip_ids).ravel()[0])
        if 0 <= cid < len(names):
            clip = names[cid]
    # Gym reports cumulative travel. Both manager-based backends report a delta.
    travel = _scalar(info.get("pen_spin_rad"))
    delta = _scalar(metrics.get("pen_spin_rad"))
    out: dict[str, Any] = {
        "pen_pos_err_mm": metric("pen_pos_err_mm"),
        "pen_axis_err_deg": metric("pen_axis_err_deg"),
        "spin_rev": travel / math.tau if travel is not None else None,
        "spin_delta_rev": delta / math.tau if delta is not None else None,
        "spin_rate_along_cmd": metric("spin_rate_along_cmd"),
        "omega_err_rad_s": metric("omega_err_rad_s"),
        "max_vel_ratio": metric("joint_vel_max_ratio"),
        "torque_norm": torque,
        "clip_name": str(clip) if clip is not None else None,
        "termination_reason": reason,
        "omega_cmd": omega,
        "omega_perp": actual,
    }

    # Fallback: read privileged critic observation slices defined by core.task_spec.
    if isinstance(obs, Mapping):
        critic = None
        for k in ("critic", "critic_obs"):
            if k in obs:
                critic = _to_numpy(obs[k]).ravel()
                break
        if critic is not None and critic.shape[0] in (task.CRITIC_OBS_DIM, sum(t.dim for t in task.PRIVILEGED_OBSERVATIONS)):
            # Last 15 dims: actuator_torque_norm; -20..-15: fingertip_pen_dist; -21: pen_axis_err (rad); -24..-21: pen_pos_err (m)
            if out["torque_norm"] is None:
                out["torque_norm"] = critic[-15:].astype(np.float64)
            if out["pen_axis_err_deg"] is None:
                out["pen_axis_err_deg"] = float(np.degrees(abs(critic[-21])))
            if out["pen_pos_err_mm"] is None:
                out["pen_pos_err_mm"] = float(1e3 * np.linalg.norm(critic[-24:-21]))
        # Velocity ratio fallback from actor joint_vel (dims 15..30, scaled by 0.25).
        if out["max_vel_ratio"] is None:
            for k in ("actor", "actor_obs", "unified_obs"):
                if k in obs:
                    a = _to_numpy(obs[k]).ravel()
                    if a.shape[0] == task.ACTOR_OBS_DIM:
                        qvel = a[15:30] / 0.25
                        out["max_vel_ratio"] = float(np.max(np.abs(qvel) / hand.VELOCITY_LIMIT))
                    break

    return out


def _is_jaxbl_vector_env(env: Any) -> bool:
    return (
        hasattr(env, "get_result")
        and callable(env.get_result)
        and hasattr(env, "current_obs")
        and callable(env.current_obs)
    )


def _step_any_env(
    env: Any,
    action: np.ndarray,
    *,
    is_vector: bool,
) -> tuple[Any, float, bool, bool, Mapping[str, Any]]:
    if is_vector:
        # JAXBL VectorizedEnv: step(batched_action) -> None, then get_result()
        batched = action[None, :] if action.ndim == 1 else action
        env.step(batched)
        obs, reward, terminated, truncated, info = env.get_result()
        obs0 = {k: _to_numpy(v)[0] for k, v in obs.items()} if isinstance(obs, Mapping) else _to_numpy(obs)[0]
        return (
            obs0,
            float(_to_numpy(reward).ravel()[0]),
            bool(_to_numpy(terminated).ravel()[0]),
            bool(_to_numpy(truncated).ravel()[0]),
            info if isinstance(info, Mapping) else {},
        )

    # Raw manager environments require a batched tensor on the simulator's device.
    # JAXBL adapters accept the NumPy action directly.
    action_buffer = getattr(getattr(env, "action_manager", None), "action", None)
    if hasattr(action_buffer, "new_tensor"):
        action = action_buffer.new_tensor(action[None, :] if action.ndim == 1 else action)
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
    else:
        obs, reward, done, info = result
        terminated, truncated = bool(done), False
    return (
        obs,
        float(_to_numpy(reward).ravel()[0]),
        bool(_to_numpy(terminated).ravel()[0]),
        bool(_to_numpy(truncated).ravel()[0]),
        info if isinstance(info, Mapping) else {},
    )


def _reset_any_env(
    env: Any,
    *,
    seed: int | None,
    options: Mapping[str, Any] | None,
    is_vector: bool,
) -> tuple[Any, Mapping[str, Any]]:
    kwargs: dict[str, Any] = {}
    if seed is not None:
        kwargs["seed"] = seed
    if options is not None and not is_vector:
        kwargs["options"] = dict(options)
    try:
        res = env.reset(**kwargs)
    except TypeError:
        kwargs.pop("options", None)
        try:
            res = env.reset(**kwargs)
        except TypeError:
            res = env.reset()

    if isinstance(res, tuple) and len(res) == 2:
        obs, info = res
    else:
        obs, info = res, {}
    if is_vector:
        obs = {k: _to_numpy(v)[0] for k, v in obs.items()} if isinstance(obs, Mapping) else _to_numpy(obs)[0]
    return obs, info if isinstance(info, Mapping) else {}


@dataclass
class _Rollout:
    """Everything accumulated over one episode."""

    dt: float
    steps: int = 0
    cum_reward: float = 0.0
    last_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    status: str = "start"
    clip_name: str | None = None
    max_step_reward: float | None = None
    max_possible_return: float | None = None
    spin_rev: float | None = None
    signed_spin_rev: float | None = None
    omega_cmd_rad_s: list[float] | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)
    series: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def reward_frac_of_max(self) -> float | None:
        return self.cum_reward / (max(1, self.steps) * self.max_step_reward) if self.max_step_reward else None

    @property
    def clip_return_frac_of_max(self) -> float | None:
        return self.cum_reward / self.max_possible_return if self.max_possible_return else None

    def record(self, telemetry: dict[str, Any], reward: float) -> None:
        self.telemetry, self.last_reward = telemetry, reward
        self.steps += 1
        self.cum_reward += reward
        self.clip_name = self.clip_name or telemetry["clip_name"]
        for name in ("pen_pos_err_mm", "pen_axis_err_deg", "max_vel_ratio", "spin_rate_along_cmd", "omega_err_rad_s"):
            if telemetry.get(name) is not None:
                self.series[name].append(float(telemetry[name]))
        rate = telemetry.get("spin_rate_along_cmd")
        if rate is not None:
            self.signed_spin_rev = (self.signed_spin_rev or 0.0) + self.dt * rate / math.tau
        if telemetry.get("omega_cmd") is not None:
            self.omega_cmd_rad_s = telemetry["omega_cmd"].tolist()
        if telemetry["torque_norm"] is not None:
            self.series["torque"].append(float(np.mean(np.abs(telemetry["torque_norm"]))))
        if telemetry["spin_rev"] is not None:  # Gymnasium reports cumulative pen_spin_rad directly.
            self.spin_rev = max(self.spin_rev or 0.0, float(telemetry["spin_rev"]))
        elif telemetry["spin_delta_rev"] is not None:  # mjlab reports per-step angular travel.
            self.spin_rev = (self.spin_rev or 0.0) + float(telemetry["spin_delta_rev"])

    def record_transition(
        self,
        env: Any,
        reward: float,
        terminated: bool,
        truncated: bool,
        *,
        obs: Any = None,
        info: Mapping[str, Any] | None = None,
        command: np.ndarray | None = None,
    ) -> None:
        self.terminated, self.truncated = terminated, truncated
        self.record(_extract_telemetry(env, obs, info, command=command), reward)
        self.status = "tracking"
        if self.done:
            self.status = self.telemetry["termination_reason"] or ("terminated" if terminated else "truncated")

    def draw_hud(self, frame: np.ndarray, title: str) -> np.ndarray:
        clip, now = self.clip_name, self.telemetry
        tags = {}
        if now["omega_cmd"] is None:
            fractions = {"RWD": self.reward_frac_of_max, "CLIP": self.clip_return_frac_of_max}
            tags = {name: f"{100 * value:.0f}%" for name, value in fractions.items() if value is not None}
        return draw_rollout_hud(
            frame,
            title=f"{title} ({clip})" if clip and clip not in title else title,
            step=self.steps,
            sim_time_s=self.steps * self.dt,
            reward=self.last_reward,
            cum_reward=self.cum_reward,
            pen_pos_err_mm=now["pen_pos_err_mm"],
            pen_axis_err_deg=now["pen_axis_err_deg"],
            spin_rev=self.spin_rev if self.spin_rev is not None else now["spin_rev"],
            signed_spin_rev=self.signed_spin_rev,
            max_vel_ratio=now["max_vel_ratio"],
            status=self.status.upper(),
            torque_norm=now["torque_norm"],
            reward_frac_of_max=self.reward_frac_of_max,
            omega_cmd=now["omega_cmd"],
            omega_perp=now["omega_perp"],
            extra_tags=tags,
        )

    def metrics(self) -> RolloutMetrics:
        def summarize(function: Callable[..., Any], name: str, *args: float) -> float | None:
            return float(function(self.series[name], *args)) if self.series[name] else None

        return RolloutMetrics(
            steps=self.steps,
            survival_s=self.steps * self.dt,
            cum_reward=float(self.cum_reward),
            mean_step_reward=float(self.cum_reward / max(1, self.steps)),
            terminated=self.terminated,
            truncated=self.truncated,
            termination_reason=self.status if self.done else "running",
            mean_pen_pos_err_mm=summarize(np.mean, "pen_pos_err_mm"),
            p95_pen_pos_err_mm=summarize(np.percentile, "pen_pos_err_mm", 95),
            mean_pen_axis_err_deg=summarize(np.mean, "pen_axis_err_deg"),
            p95_pen_axis_err_deg=summarize(np.percentile, "pen_axis_err_deg", 95),
            total_spin_rev=self.spin_rev,
            signed_spin_rev=self.signed_spin_rev,
            mean_spin_rate_rad_s=summarize(np.mean, "spin_rate_along_cmd"),
            omega_cmd_rad_s=self.omega_cmd_rad_s,
            omega_err_rad_s=summarize(np.mean, "omega_err_rad_s"),
            peak_vel_ratio=summarize(np.max, "max_vel_ratio"),
            mean_abs_torque_norm=summarize(np.mean, "torque"),
            clip_name=self.clip_name,
            max_step_reward=self.max_step_reward,
            max_possible_return=self.max_possible_return,
            reward_frac_of_max=self.reward_frac_of_max,
            clip_return_frac_of_max=self.clip_return_frac_of_max,
        )


def start_rollout(
    env: Any, obs: Any = None, info: Mapping[str, Any] | None = None, *, step_dt: float | None = None
) -> _Rollout:
    """Start telemetry after reset, including for simulators with a pre-reset recorder hook."""
    initial = _extract_telemetry(env, obs, info, reset=True)
    rollout = _Rollout(_infer_step_dt(env, step_dt), telemetry=initial, clip_name=initial["clip_name"])
    # Read ceilings now, before an automatic reset can switch clips.
    rollout.max_step_reward, rollout.max_possible_return = _reward_ceilings(env)
    return rollout


def run_env_rollout(
    env: Any,
    policy_fn: Callable[[Any], Any],
    *,
    max_steps: int = 400,
    seed: int | None = None,
    reset_options: Mapping[str, Any] | None = None,
    step_dt: float | None = None,
    on_step: Callable[[_Rollout], None] | None = None,
) -> RolloutMetrics:
    """Play one episode without rendering. ``on_step`` runs after the reset and after every step."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    is_vector = _is_jaxbl_vector_env(env)
    obs, info = _reset_any_env(env, seed=seed, options=reset_options, is_vector=is_vector)
    rollout = start_rollout(env, obs, info, step_dt=step_dt)
    if on_step is not None:
        on_step(rollout)
    while rollout.steps < max_steps and not rollout.done:
        action = np.asarray(policy_fn(obs), dtype=np.float32)
        command = _current_spin_command(env)
        obs, reward, terminated, truncated, info = _step_any_env(env, action, is_vector=is_vector)
        rollout.record_transition(env, reward, terminated, truncated, obs=obs, info=info, command=command)
        if on_step is not None:
            on_step(rollout)
    return rollout.metrics()


def record_env_rollout(
    env: Any,
    policy_fn: Callable[[Any], Any],
    out_stem: str | Path,
    *,
    max_steps: int = 400,
    fps: int = 25,
    render_stride: int | None = None,
    title: str = "ALLEX Pen Spin",
    seed: int | None = None,
    reset_options: Mapping[str, Any] | None = None,
    draw_hud: bool = True,
    gif_scale: float = 0.75,
    max_gif_frames: int | None = 250,
    step_dt: float | None = None,
    save_metrics_json: bool = True,
    show_ghost_target: bool = True,
    show_spin_axis: bool | None = None,
) -> RolloutResult:
    """Roll out ``policy_fn`` in ``env``, overlay telemetry HUD, and save MP4 + GIF.

    ``show_ghost_target`` draws the reference pen as a translucent ghost if the environment supports it.
    ``show_spin_axis`` overrides the reactive task's 3D command arrow for this recording only.
    """
    dt = _infer_step_dt(env, step_dt)
    stride = render_stride if render_stride is not None else max(1, round((1.0 / dt) / max(1, fps)))
    frames: list[np.ndarray] = []

    def capture(rollout: _Rollout) -> None:
        if rollout.steps % stride and not rollout.done and rollout.steps != max_steps:
            return
        raw = env.render()
        if raw is None:
            return
        frame = np.asarray(raw, dtype=np.uint8)
        frames.append(rollout.draw_hud(frame, title) if draw_hud else frame)

    with ExitStack() as stack:
        # Automatically enable offscreen rendering on mjlab / JAXBL adapters.
        if (
            hasattr(env, "rendering_context")
            and callable(env.rendering_context)
            and getattr(env, "render_mode", None) != "rgb_array"
        ):
            stack.enter_context(env.rendering_context())
        stack.enter_context(_scene_markers(env, show_ghost_target, show_spin_axis))
        metrics = run_env_rollout(
            env, policy_fn, max_steps=max_steps, seed=seed, reset_options=reset_options, step_dt=dt, on_step=capture
        )

    if not frames:
        raise RuntimeError(
            "Environment render() returned no frames. Ensure render_mode='rgb_array' or rendering_context() is available."
        )
    if metrics.terminated or metrics.truncated:
        # Hold final frame briefly (~0.5 s) so failure/completion state is readable.
        frames.extend([frames[-1]] * max(1, min(12, fps // 2)))

    effective_fps = max(1.0, (1.0 / dt) / stride) if render_stride is not None else float(fps)
    mp4_path, gif_path = save_mp4_and_gif(
        frames,
        out_stem,
        fps=effective_fps,
        gif_scale=gif_scale,
        max_gif_frames=max_gif_frames,
    )

    metrics_json_path: Path | None = None
    if save_metrics_json:
        metrics_json_path = mp4_path.with_name(mp4_path.stem + "_metrics.json")
        metrics_json_path.write_text(json.dumps(metrics.to_dict(), indent=2) + "\n", encoding="utf-8")

    return RolloutResult(
        mp4_path=mp4_path,
        gif_path=gif_path,
        metrics=metrics,
        num_frames=len(frames),
        metrics_json_path=metrics_json_path,
    )
