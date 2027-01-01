"""Typed YAML recipe dataclasses, loader, CLI override merger, and optimizer factory."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml

from .. import paths
from .tasks import (
    HARDWARE_PRESETS,
    MOTION_OPTION_KEYS,
    REACTIVE_OPTION_KEYS,
    resolve_task_env_id,
    with_env_kwargs,
)

if TYPE_CHECKING:
    from jaxbl.optim import OptimizerFactory

NOMINAL_PHASES = ("mimic", "synth_mimic", "blind_dagger", "blind_rlpd", "blind_rlpd_mastery")
COMPARISON_PHASES = ("blind_allex_low_grip", "blind_geared_low_grip", "blind_geared_nominal")
PIPELINE_RECIPE_PATHS = {
    name: paths.REPO_ROOT / "configs" / f"{name}.yaml" for name in (*NOMINAL_PHASES, *COMPARISON_PHASES)
}


def _int_tuple(value: Any, name: str) -> tuple[int, ...]:
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return tuple(int(p) for p in parts)
    if isinstance(value, Sequence):
        return tuple(int(v) for v in value)
    raise ValueError(f"{name} must be a sequence of positive integers, got {value!r}")


def _float_tuple(value: Any, name: str) -> tuple[float, ...]:
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return tuple(float(p) for p in parts)
    if isinstance(value, Sequence):
        return tuple(float(v) for v in value)
    raise ValueError(f"{name} must be a sequence of floats, got {value!r}")


def _str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return tuple(parts)
    if isinstance(value, Sequence):
        return tuple(str(v) for v in value)
    raise ValueError(f"{name} must be a sequence of strings, got {value!r}")


@dataclass(frozen=True)
class FlashSACRecipe:
    """Declarative recipe for pure-Python ``jaxbl.FlashSAC`` training."""

    kind: Literal["flashsac"] = "flashsac"
    name: str = "mimic"
    description: str = ""
    task: str = "mimic"
    env: str | None = None
    env_kwargs: dict[str, Any] = field(default_factory=dict)  # Motion data of a Mimic task, or options of a blind task.
    backend: Literal["mjlab", "gymnasium", "isaaclab"] = "mjlab"
    device: str = "cuda:0"
    jax_arrays: bool = True
    reuse_for_eval: bool = True
    share_actor_obs: bool = False
    observation_key: str | None = None
    episode_length: int | None = None

    # Network
    actor_blocks: tuple[int, ...] = (256, 256)
    critic_blocks: tuple[int, ...] = (512, 512)
    activation: str = "relu"
    compute_dtype: Literal["float32", "bfloat16"] = "bfloat16"
    n_atoms: int = 101

    # Training loop & replay
    steps: int = 15_000_000
    workers: int = 2048
    batch_size: int = 4096
    train_freq: int = 2048
    gradient_steps: int = 16
    max_updates_per_chunk: int = 32
    buffer_size: int = 1_500_000
    memory_backend: Literal["auto", "cpu", "gpu"] = "gpu"
    learning_starts: int = 51_200

    # Optimization & FlashSAC hyperparameters
    optimizer: str = "adam"
    optimizer_eps: float = 1e-8
    learning_rate: float = 3e-4
    learning_rate_end: float = 1.5e-4
    lr_transition_steps: int | None = None
    gamma: float = 0.99
    n_step: int = 3
    target_network_update_tau: float = 0.01
    reward_normalization: bool = True
    normalized_G_max: float = 5.0
    ent_coef: str | float = "auto_0.01"
    sigma_target: float = 0.15
    actor_update_period: int = 2
    actor_cvar_alpha: float = 0.5
    actor_cvar_weight: float = 0.25
    actor_noise_zeta_mu: float = 1.0
    actor_noise_zeta_max: int = 50
    use_checkpointing: bool = False

    # Warm-start & RLPD offline/online mixing
    init_params: str | None = None
    init_actor_params: str | None = None
    actor_warmup_updates: int = 0
    offline_data: str | None = None
    offline_ratio: float = 0.5

    # Evaluation, logging, output
    eval_num: int = 15
    eval_eps: int | None = None  # None plays one episode in every worker. Fewer leave most workers unused.
    save_eval_checkpoint: bool = True
    log_interval: int = 102_400
    experiment_name: str = "allex_flashsac"
    run_name: str | None = None
    out: str = "runs/mimic"
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "actor_blocks", _int_tuple(self.actor_blocks, "actor_blocks"))
        object.__setattr__(self, "critic_blocks", _int_tuple(self.critic_blocks, "critic_blocks"))
        backend = "gymnasium" if self.backend == "gym" else self.backend
        if backend not in ("mjlab", "gymnasium", "isaaclab"):
            raise ValueError(f"Unsupported backend {self.backend!r}")
        object.__setattr__(self, "backend", backend)
        allowed = MOTION_OPTION_KEYS + REACTIVE_OPTION_KEYS
        if not isinstance(self.env_kwargs, Mapping) or not set(self.env_kwargs) <= set(allowed):
            raise ValueError(f"env_kwargs must be a mapping with keys of {allowed}, got {self.env_kwargs!r}")
        if "dr_spec" in self.env_kwargs and self.env_kwargs["dr_spec"] not in HARDWARE_PRESETS:
            raise ValueError(f"env_kwargs dr_spec must be one of {sorted(HARDWARE_PRESETS)}, got {self.env_kwargs['dr_spec']!r}")
        object.__setattr__(self, "env_kwargs", dict(self.env_kwargs))
        if self.steps < 1 or self.workers < 1 or self.batch_size < 2:
            raise ValueError("steps, workers must be >= 1 and batch_size >= 2")
        if self.train_freq < 1 or self.gradient_steps < 1 or self.buffer_size < 1:
            raise ValueError("train_freq, gradient_steps, and buffer_size must be positive")
        if self.init_params is not None and self.init_actor_params is not None:
            raise ValueError("init_params and init_actor_params are mutually exclusive")
        if self.actor_warmup_updates < 0:
            raise ValueError("actor_warmup_updates must be >= 0")
        if not 0.0 <= self.offline_ratio <= 1.0:
            raise ValueError("offline_ratio must be in [0, 1]")
        if not 0.0 < self.actor_cvar_alpha <= 1.0 or not 0.0 <= self.actor_cvar_weight <= 1.0:
            raise ValueError("actor_cvar_alpha must be in (0, 1] and actor_cvar_weight in [0, 1]")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.learning_rate_end <= self.learning_rate:
            raise ValueError("learning_rate_end must be in [0, learning_rate]")
        if self.compute_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"compute_dtype must be 'float32' or 'bfloat16', got {self.compute_dtype!r}")

    @property
    def resolved_env_id(self) -> str:
        """Gym registry ID for the selected simulator backend, with ``env_kwargs`` if there are any."""
        env_id = resolve_task_env_id(self.task if self.env is None else self.env, self.backend)
        return with_env_kwargs(env_id, self.env_kwargs)

    @property
    def resolved_lr_transition_steps(self) -> int:
        if self.lr_transition_steps is not None:
            return int(self.lr_transition_steps)
        return max(1, (int(self.steps) // int(self.train_freq)) * int(self.gradient_steps))

    @property
    def resolved_run_name(self) -> str:
        return self.run_name or self.name

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["resolved_env_id"] = self.resolved_env_id
        data["actor_blocks"] = list(self.actor_blocks)
        data["critic_blocks"] = list(self.critic_blocks)
        data["resolved_lr_transition_steps"] = self.resolved_lr_transition_steps
        return data


@dataclass(frozen=True)
class DAggerRecipe:
    """Declarative recipe for online Blind DAgger distillation via ``scripts/train_blind_dagger.py``."""

    kind: Literal["dagger"] = "dagger"
    name: str = "blind_dagger"
    description: str = ""
    teacher: str = "runs/synth_mimic"
    out: str = "runs/blind_dagger"
    overwrite: bool = False

    affine_label: Literal["exact", "direct"] = "exact"
    obs_rms_norm: bool = False

    backend: Literal["mjlab", "gym"] = "mjlab"
    device: str = "cuda:0"
    num_envs: int = 512
    dagger_iters: int = 40
    rollout_steps: int = 400
    betas: tuple[float, ...] = (1.0, 0.7, 0.4, 0.2, 0.1, 0.0)
    train_epochs: int = 4
    batch_size: int = 4096
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    loss: Literal["mse", "huber"] = "mse"
    hidden: tuple[int, ...] = (512, 512)
    history: int = 32

    clips: str | None = "multi_axis"
    clip_dir: str | None = None
    hub_chains_dir: str | None = None
    start_states: str | None = None  # None takes the recording that goes with the curated ``clips``.
    omega_cmd: str = "clip"
    omega_jitter: float = 0.5
    cmd_axis_jitter_deg: float = 8.0
    hold_fraction: float = 0.10

    aux_loss_weight: float = 0.2
    save_rlpd_dataset: str | None = None

    eval_standalone: bool = True
    eval_every: int = 5
    eval_steps: int = 500
    eval_clips: tuple[str, ...] = ("all",)
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "hidden", _int_tuple(self.hidden, "hidden"))
        object.__setattr__(self, "betas", _float_tuple(self.betas, "betas"))
        object.__setattr__(self, "eval_clips", _str_tuple(self.eval_clips, "eval_clips"))
        backend = "gym" if self.backend == "gymnasium" else self.backend
        if backend not in ("mjlab", "gym"):
            raise ValueError(f"DAgger backend must be 'mjlab' or 'gym', got {self.backend!r}")
        object.__setattr__(self, "backend", backend)
        if not self.betas or self.betas[0] != 1.0 or not all(0.0 <= b <= 1.0 for b in self.betas):
            raise ValueError(f"betas must start with 1.0 and lie in [0, 1], got {self.betas}")
        if min(self.num_envs, self.dagger_iters, self.rollout_steps, self.train_epochs, self.batch_size) < 1:
            raise ValueError("DAgger counts and batch_size must be positive")
        if self.aux_loss_weight < 0.0:
            raise ValueError("aux_loss_weight must be >= 0")

    @property
    def total_labels(self) -> int:
        return int(self.dagger_iters) * int(self.num_envs) * int(self.rollout_steps)

    def to_cli_args(self) -> list[str]:
        """Convert this recipe into CLI arguments for ``scripts/train_blind_dagger.py``."""
        args: list[str] = [
            "--teacher", str(self.teacher),
            "--out", str(self.out),
            "--affine-label", str(self.affine_label),
            "--obs-rms-norm" if self.obs_rms_norm else "--no-obs-rms-norm",
            "--backend", str(self.backend),
            "--device", str(self.device),
            "--num-envs", str(self.num_envs),
            "--dagger-iters", str(self.dagger_iters),
            "--rollout-steps", str(self.rollout_steps),
            "--betas", ",".join(str(b) for b in self.betas),
            "--train-epochs", str(self.train_epochs),
            "--batch-size", str(self.batch_size),
            "--learning-rate", str(self.learning_rate),
            "--weight-decay", str(self.weight_decay),
            "--loss", str(self.loss),
            "--hidden", ",".join(str(h) for h in self.hidden),
            "--history", str(self.history),
            "--omega-cmd", str(self.omega_cmd),
            "--omega-jitter", str(self.omega_jitter),
            "--cmd-axis-jitter-deg", str(self.cmd_axis_jitter_deg),
            "--hold-fraction", str(self.hold_fraction),
            "--eval-standalone" if self.eval_standalone else "--no-eval-standalone",
            "--eval-every", str(self.eval_every),
            "--eval-steps", str(self.eval_steps),
            "--eval-clips", ",".join(self.eval_clips),
            "--seed", str(self.seed),
        ]
        if self.overwrite:
            args.append("--overwrite")
        if self.clips is not None:
            args.extend(["--clips", str(self.clips)])
        if self.clip_dir is not None:
            args.extend(["--clip-dir", str(self.clip_dir)])
        if self.hub_chains_dir is not None:
            args.extend(["--hub-chains-dir", str(self.hub_chains_dir)])
        if self.start_states is not None:
            args.extend(["--start-states", str(self.start_states)])
        args.extend(["--aux-loss-weight", str(self.aux_loss_weight)])
        if self.save_rlpd_dataset is not None:
            args.extend(["--save-rlpd-dataset", str(self.save_rlpd_dataset)])
        return args

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hidden"] = list(self.hidden)
        data["betas"] = list(self.betas)
        data["eval_clips"] = list(self.eval_clips)
        data["total_labels"] = self.total_labels
        return data


Recipe = FlashSACRecipe | DAggerRecipe


def load_recipe(path: str | Path) -> Recipe:
    """Load and validate a ``FlashSACRecipe`` or ``DAggerRecipe`` from YAML."""
    recipe_path = Path(path)
    raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):  # Invalid YAML content is a recipe value error.
        raise ValueError(f"Recipe {recipe_path} must be a YAML mapping")  # noqa: TRY004
    data = dict(raw)
    kind = str(data.get("kind", "flashsac")).lower()
    if kind == "flashsac":
        cls: type[Recipe] = FlashSACRecipe
    elif kind == "dagger":
        cls = DAggerRecipe
    else:
        raise ValueError(f"Unknown recipe kind {kind!r} in {recipe_path}; expected 'flashsac' or 'dagger'")

    valid_fields = {f.name for f in fields(cls)}
    unknown = set(data) - valid_fields
    if unknown:
        raise ValueError(f"Unknown fields in {recipe_path} for kind={kind!r}: {sorted(unknown)}")
    return cls(**data)


def apply_recipe_overrides(recipe: Recipe, overrides: Mapping[str, Any]) -> Recipe:
    """Merge non-None CLI overrides onto a loaded ``FlashSACRecipe`` or ``DAggerRecipe``."""
    clean = {k: v for k, v in overrides.items() if v is not None}
    if not clean:
        return recipe

    if isinstance(recipe, FlashSACRecipe):
        updates: dict[str, Any] = {}
        mapping = {
            "steps": "steps",
            "workers": "workers",
            "seed": "seed",
            "device": "device",
            "eval_num": "eval_num",
            "init_params": "init_params",
            "init_actor_params": "init_actor_params",
            "offline_data": "offline_data",
            "offline_ratio": "offline_ratio",
            "out": "out",
            "backend": "backend",
        }
        for src, dst in mapping.items():
            if src in clean:
                updates[dst] = clean[src]
        if "backend" in updates:
            b = "gymnasium" if updates["backend"] == "gym" else updates["backend"]
            updates["backend"] = b
            # Switching backend resolves the same logical task on the new backend.
            if b != recipe.backend:
                updates.setdefault("env", None)
            if b == "gymnasium":
                updates.setdefault("device", "cpu")
                updates.setdefault("jax_arrays", False)
                updates.setdefault("memory_backend", "cpu")
                updates.setdefault("reuse_for_eval", False)
                updates.setdefault("compute_dtype", "float32")
            elif b == "isaaclab":
                updates.setdefault("reuse_for_eval", False)
                updates.setdefault("eval_num", 0)
                updates.setdefault("eval_eps", 0)
        if "device" in updates and str(updates["device"]).startswith("cpu"):
            updates.setdefault("jax_arrays", False)
            updates.setdefault("memory_backend", "cpu")
        if "init_params" in updates and updates["init_params"] is not None:
            updates["init_actor_params"] = None
        if "init_actor_params" in updates and updates["init_actor_params"] is not None:
            updates["init_params"] = None
        return replace(recipe, **updates)

    # DAggerRecipe overrides
    updates = {}
    if "workers" in clean:
        updates["num_envs"] = int(clean["workers"])
    if "steps" in clean:
        updates["dagger_iters"] = max(1, int(clean["steps"]) // (
            int(updates.get("num_envs", recipe.num_envs)) * int(recipe.rollout_steps)
        ))
    if "seed" in clean:
        updates["seed"] = int(clean["seed"])
    if "device" in clean:
        updates["device"] = str(clean["device"])
    if "out" in clean:
        updates["out"] = str(clean["out"])
    if "backend" in clean:
        b = "gym" if clean["backend"] == "gymnasium" else str(clean["backend"])
        updates["backend"] = b
        if b == "gym":
            updates.setdefault("device", "cpu")
    if "init_params" in clean:
        updates["teacher"] = str(clean["init_params"])
    if "offline_data" in clean:
        updates["save_rlpd_dataset"] = str(clean["offline_data"])
    return replace(recipe, **updates)


def make_optimizer_factory(
    optimizer_name: str = "adam",
    *,
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
    grad_max: float | None = None,
) -> OptimizerFactory:
    """Create a ``jaxbl`` ``OptimizerFactory`` using only ``optax`` and ``jaxbl.optim``."""
    import optax
    from jaxbl.optim import track_optimizer

    name = optimizer_name.lower()

    def factory(learning_rate: optax.ScalarOrSchedule) -> optax.GradientTransformation:
        if name == "adam":
            optim: optax.GradientTransformation = optax.adam(learning_rate, b1=0.9, b2=0.999, eps=eps)
        elif name == "nadam":
            optim = optax.adam(learning_rate, b1=0.9, b2=0.999, eps=eps, nesterov=True)
        elif name == "adamw":
            optim = optax.adamw(
                learning_rate, b1=0.9, b2=0.999, eps=eps, weight_decay=weight_decay
            )
        elif name == "adopt":
            optim = optax.contrib.adopt(learning_rate, b1=0.9, b2=0.9999, eps=eps)
        elif name == "rmsprop":
            optim = optax.rmsprop(learning_rate, eps=eps)
        elif name == "sgd":
            optim = optax.sgd(learning_rate)
        elif name == "lion":
            optim = optax.lion(learning_rate, weight_decay=1e-5)
        else:
            raise ValueError(f"Unsupported optimizer {optimizer_name!r}")

        if grad_max is not None:
            optim = optax.chain(optax.clip_by_global_norm(grad_max), optim)
        return track_optimizer(optim, learning_rate, grad_max=grad_max)

    return factory


__all__ = [
    "NOMINAL_PHASES",
    "PIPELINE_RECIPE_PATHS",
    "DAggerRecipe",
    "FlashSACRecipe",
    "Recipe",
    "apply_recipe_overrides",
    "load_recipe",
    "make_optimizer_factory",
]
