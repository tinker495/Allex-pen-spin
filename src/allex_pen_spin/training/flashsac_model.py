"""Self-contained Flax FlashSAC actor/critic networks and builder factory.

Produces the exact parameter and batch-stat pytree layout expected by:
- ``jaxbl.FlashSAC.flashsac.FlashSAC`` (``project_unit_norm_params``, ``actor``/``critic`` apply fns)
- ``allex_pen_spin.viz.eval_policy.load_flashsac_policy`` (both ``backend="numpy"`` and ``backend="flax"``)
- ``scripts/train_blind_dagger.py``

Zero imports from ``jax-baseline``'s ``model_builder`` package.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.math.param_updates import project_unit_norm_params

ACTIVATIONS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "relu": jax.nn.relu,
    "tanh": jax.nn.tanh,
    "elu": jax.nn.elu,
    "gelu": jax.nn.gelu,
    "silu": jax.nn.silu,
    "sigmoid": jax.nn.sigmoid,
    "leaky_relu": jax.nn.leaky_relu,
    "identity": lambda x: x,
}
COMPUTE_DTYPES: tuple[str, ...] = ("float32", "bfloat16")


@lru_cache(maxsize=None)
def dot_general_in(compute_dtype: str) -> Callable[..., jax.Array]:
    """``jax.lax.dot_general`` with operands cast to ``compute_dtype`` and float32 output."""
    if compute_dtype not in COMPUTE_DTYPES:
        raise ValueError(f"Unsupported compute_dtype {compute_dtype!r}; expected one of {COMPUTE_DTYPES}")

    def dot_general(lhs: jax.Array, rhs: jax.Array, *args: Any, **kwargs: Any) -> jax.Array:
        return jax.lax.dot_general(
            lhs.astype(compute_dtype),
            rhs.astype(compute_dtype),
            *args,
            **kwargs,
        ).astype(jnp.float32)

    return dot_general


@dataclass(frozen=True)
class FlashSACNetworkConfig:
    """Validated FlashSAC residual encoder specification."""

    blocks: tuple[int, ...] = (256, 256)
    activation: str = "relu"
    compute_dtype: str = "float32"
    embedding_mode: str = "normal"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.blocks, tuple)
            or not self.blocks
            or any(type(w) is not int or w < 1 for w in self.blocks)
        ):
            raise ValueError(f"blocks must be a nonempty tuple of positive ints, got {self.blocks!r}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation {self.activation!r}; expected one of {sorted(ACTIVATIONS)}")
        if self.compute_dtype not in COMPUTE_DTYPES:
            raise ValueError(f"Unsupported compute_dtype {self.compute_dtype!r}; expected one of {COMPUTE_DTYPES}")
        if self.embedding_mode != "normal":
            raise ValueError(f"FlashSAC supports embedding_mode='normal', got {self.embedding_mode!r}")

    def to_model_dict(self) -> dict[str, Any]:
        """Serialize to the canonical model JSON format accepted by ``load_flashsac_policy``."""
        return {
            "type": "flashsac",
            "blocks": list(self.blocks),
            "activation": self.activation,
            "embedding_mode": self.embedding_mode,
        }

    @classmethod
    def from_spec(
        cls,
        spec: Any,
        *,
        default_blocks: Sequence[int] = (256, 256),
        default_activation: str = "relu",
        compute_dtype: str | None = None,
    ) -> FlashSACNetworkConfig:
        if isinstance(spec, cls):
            return cls(
                blocks=spec.blocks,
                activation=spec.activation,
                compute_dtype=compute_dtype or spec.compute_dtype,
                embedding_mode=spec.embedding_mode,
            )
        if spec is None:
            return cls(
                blocks=tuple(int(w) for w in default_blocks),
                activation=default_activation,
                compute_dtype=compute_dtype or "float32",
            )
        if isinstance(spec, (str, Path)):
            data = json.loads(Path(spec).read_text(encoding="utf-8"))
            return cls.from_spec(
                data,
                default_blocks=default_blocks,
                default_activation=default_activation,
                compute_dtype=compute_dtype,
            )
        if isinstance(spec, Mapping):
            kind = spec.get("type", "flashsac")
            if kind != "flashsac":
                raise ValueError(f"Expected FlashSAC model spec (type='flashsac'), got {kind!r}")
            blocks = tuple(int(w) for w in spec.get("blocks", default_blocks))
            activation = str(spec.get("activation", default_activation))
            dtype = str(compute_dtype or spec.get("compute_dtype", "float32"))
            embedding_mode = str(spec.get("embedding_mode", "normal"))
            return cls(
                blocks=blocks,
                activation=activation,
                compute_dtype=dtype,
                embedding_mode=embedding_mode,
            )
        if isinstance(spec, Sequence):
            return cls(
                blocks=tuple(int(w) for w in spec),
                activation=default_activation,
                compute_dtype=compute_dtype or "float32",
            )
        raise TypeError(f"Unsupported FlashSAC network spec: {type(spec).__name__}")


class UnitBatchNorm(nn.Module):
    """Batch normalization whose affine scale/bias stay unit-projected via FlashSAC updates."""

    @nn.compact
    def __call__(self, inputs: jax.Array, training: bool) -> jax.Array:
        width = inputs.shape[-1]
        scale = self.param("scale", nn.initializers.ones_init(), (width,))
        bias = self.param("bias", nn.initializers.zeros_init(), (width,))
        running_mean = self.variable("batch_stats", "mean", jnp.zeros, (width,))
        running_var = self.variable("batch_stats", "var", jnp.ones, (width,))
        if training:
            if inputs.shape[0] < 2:
                raise ValueError("FlashSAC training BatchNorm requires at least two samples")
            mean = jnp.mean(inputs, axis=0)
            variance = jnp.mean(jnp.square(inputs - mean), axis=0)
            # Normalize with population variance, store Bessel-corrected unbiased EMA.
            running_mean.value = 0.99 * running_mean.value + 0.01 * jax.lax.stop_gradient(mean)
            running_var.value = 0.99 * running_var.value + 0.01 * jax.lax.stop_gradient(
                variance * (inputs.shape[0] / (inputs.shape[0] - 1))
            )
        else:
            mean, variance = running_mean.value, running_var.value
        return (inputs - mean) * jax.lax.rsqrt(variance + 1e-5) * scale + bias


class Encoder(nn.Module):
    """FlashSAC inverted-bottleneck residual encoder with UnitBatchNorm and trailing RMSNorm."""

    network: FlashSACNetworkConfig = FlashSACNetworkConfig()

    @nn.compact
    def __call__(self, feature: jax.Array, training: bool) -> jax.Array:
        dot_general = dot_general_in(self.network.compute_dtype)
        activation = ACTIVATIONS[self.network.activation]
        feature = UnitBatchNorm(name="input_norm")(feature, training)
        feature = nn.Dense(
            self.network.blocks[0],
            use_bias=False,
            kernel_init=nn.initializers.orthogonal(),
            dot_general=dot_general,
            name="embed",
        )(feature)
        for block, width in enumerate(self.network.blocks):
            if feature.shape[-1] != width:
                feature = nn.Dense(
                    width,
                    use_bias=False,
                    kernel_init=nn.initializers.orthogonal(),
                    dot_general=dot_general,
                    name=f"block_{block}_project",
                )(feature)
            residual = feature
            feature = nn.Dense(
                width * 4,
                use_bias=False,
                kernel_init=nn.initializers.orthogonal(),
                dot_general=dot_general,
                name=f"block_{block}_expand",
            )(feature)
            feature = UnitBatchNorm(name=f"block_{block}_norm1")(feature, training)
            feature = activation(feature)
            feature = nn.Dense(
                width,
                use_bias=False,
                kernel_init=nn.initializers.orthogonal(),
                dot_general=dot_general,
                name=f"block_{block}_contract",
            )(feature)
            feature = UnitBatchNorm(name=f"block_{block}_norm2")(feature, training)
            feature = activation(feature) + residual
        return nn.RMSNorm(epsilon=1e-6, name="post_norm")(feature)


class Actor(nn.Module):
    """FlashSAC squashed-Gaussian policy head."""

    action_dim: int
    network: FlashSACNetworkConfig = FlashSACNetworkConfig(blocks=(256, 256))

    @nn.compact
    def __call__(
        self, features: jax.Array, training: bool = False
    ) -> tuple[jax.Array, jax.Array]:
        feature = Encoder(self.network)(features, training)
        mean = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(), name="mean")(
            feature
        )
        raw_log_std = nn.Dense(
            self.action_dim, kernel_init=nn.initializers.orthogonal(), name="std"
        )(feature)
        return mean, -10.0 + 6.0 * (1.0 + jax.nn.tanh(raw_log_std))


class Critic(nn.Module):
    """FlashSAC categorical distributional Q-network."""

    network: FlashSACNetworkConfig = FlashSACNetworkConfig(blocks=(512, 512))
    n_atoms: int = 101

    @nn.compact
    def __call__(
        self, features: jax.Array, actions: jax.Array, training: bool = False
    ) -> jax.Array:
        feature = Encoder(self.network)(jnp.concatenate((features, actions), axis=-1), training)
        return nn.Dense(self.n_atoms, kernel_init=nn.initializers.orthogonal(), name="value")(
            feature
        )


def _observation_role_keys(
    space: Mapping[str, Sequence[int]], role: Literal["actor", "critic"]
) -> tuple[str, ...]:
    for key in space:
        prefix, sep, name = key.partition("_")
        if prefix not in ("unified", "actor", "critic") or not sep or not name:
            raise ValueError(f"Observation key requires unified_, actor_, or critic_ prefix: {key!r}")
    keys = tuple(key for key in space if key.startswith(("unified_", f"{role}_")))
    if not keys:
        raise ValueError(f"Observation space {dict(space)} has no inputs for role={role!r}")
    return keys


class VectorPreProcess(nn.Module):
    """Role-aware vector observation concatenation matching ``jaxbl`` actor/critic conventions."""

    observation_space: Mapping[str, Sequence[int]]
    role: Literal["actor", "critic"] = "actor"

    def setup(self) -> None:
        self.observation_keys = _observation_role_keys(self.observation_space, self.role)

    def __call__(
        self,
        obses: Mapping[str, jax.Array],
        shared_features: Mapping[str, jax.Array] | None = None,
    ) -> jax.Array:
        features = dict(obses)
        if self.role == "critic":
            if shared_features is None:
                raise ValueError("Critic preprocessing requires actor-owned unified features")
            features.update(shared_features)
        return jnp.concatenate([features[key] for key in self.observation_keys], axis=1)

    def shared_features(self, obses: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
        return {key: obses[key] for key in self.observation_keys if key.startswith("unified_")}


def _make_apply_fn(
    module: nn.Module,
    *,
    method: Callable[..., Any] | None = None,
    mutable: bool | list[str] = False,
) -> Callable[..., Any]:
    def apply_fn(variables: Any, key: Any, *args: Any) -> Any:
        kwargs: dict[str, Any] = {"mutable": mutable}
        if key is not None:
            kwargs["rngs"] = {"params": key}
        if method is not None:
            kwargs["method"] = method
        return module.apply(variables, *args, **kwargs)

    return apply_fn


def _make_critic_apply_fn(
    critic_apply: Callable[..., Any],
    shared_preproc_apply: Callable[..., Any],
) -> Callable[..., Any]:
    def apply_fn(
        critic_vars: Any,
        actor_vars: Any,
        key: Any,
        observations: Mapping[str, jax.Array],
        *args: Any,
    ) -> Any:
        shared = jax.lax.stop_gradient(shared_preproc_apply(actor_vars, key, observations))
        return critic_apply(critic_vars, key, observations, shared, *args)

    return apply_fn


def _critic_ensemble(network: FlashSACNetworkConfig, n_atoms: int, size: int = 2) -> nn.Module:
    return nn.vmap(
        Critic,
        variable_axes={"params": 0, "batch_stats": 0},
        split_rngs={"params": True},
        in_axes=None,
        out_axes=0,
        axis_size=size,
    )(network=network, n_atoms=n_atoms)


def make_flashsac_model_builder(
    *,
    actor_blocks: Sequence[int] = (256, 256),
    critic_blocks: Sequence[int] = (512, 512),
    activation: str = "relu",
    compute_dtype: str = "float32",
    print_summary: bool = False,
) -> Callable[[Mapping[str, Sequence[int]], Sequence[int], dict[str, Any] | None], Callable[..., Any]]:
    """Return a ``jaxbl.FlashSAC``-compatible ``model_builder_maker``.

    Supports asymmetric actor/critic block widths (e.g. ``256x2`` Actor + ``512x2`` Critic, or
    ``512x2`` Actor + ``512x2`` Critic) and ``compute_dtype`` (``"float32"`` or ``"bfloat16"``).
    Options in ``policy_kwargs`` (``actor_blocks``, ``critic_blocks``, ``actor_model``,
    ``critic_model``, ``activation``, ``compute_dtype``, ``n_atoms``) override defaults.
    """
    default_actor_blocks = tuple(int(w) for w in actor_blocks)
    default_critic_blocks = tuple(int(w) for w in critic_blocks)
    default_activation = str(activation)
    default_compute_dtype = str(compute_dtype)

    def model_builder_maker(
        observation_space: Mapping[str, Sequence[int]],
        action_size: Sequence[int],
        policy_kwargs: dict[str, Any] | None = None,
    ) -> Callable[..., Any]:
        options = {} if policy_kwargs is None else dict(policy_kwargs)
        n_atoms = int(options.pop("n_atoms", 101))
        if n_atoms < 2:
            raise ValueError(f"FlashSAC n_atoms must be >= 2, got {n_atoms}")
        if not observation_space or any(
            len(shape) != 1 or shape[0] < 1 for shape in observation_space.values()
        ):
            raise ValueError("FlashSAC requires nonempty 1D vector observations")
        if len(action_size) != 1 or action_size[0] < 1:
            raise ValueError("FlashSAC requires a nonempty 1D vector action space")

        eff_dtype = str(options.pop("compute_dtype", default_compute_dtype))
        eff_act = str(options.pop("activation", default_activation))
        actor_spec = options.pop("actor_model", options.pop("actor_blocks", default_actor_blocks))
        critic_spec = options.pop("critic_model", options.pop("critic_blocks", default_critic_blocks))
        if options:
            raise ValueError(f"Unsupported FlashSAC policy_kwargs: {sorted(options)}")

        actor_cfg = FlashSACNetworkConfig.from_spec(
            actor_spec,
            default_blocks=default_actor_blocks,
            default_activation=eff_act,
            compute_dtype=eff_dtype,
        )
        critic_cfg = FlashSACNetworkConfig.from_spec(
            critic_spec,
            default_blocks=default_critic_blocks,
            default_activation=eff_act,
            compute_dtype=eff_dtype,
        )
        if policy_kwargs is not None:
            policy_kwargs["actor_model"] = actor_cfg
            policy_kwargs["critic_model"] = critic_cfg

        norm_space = {name: tuple(int(dim) for dim in shape) for name, shape in observation_space.items()}
        action_dim = int(action_size[0])

        def model_builder(key: jax.Array | None = None, print_model: bool = False) -> tuple[Any, ...]:
            class Merged_Actor(nn.Module):
                def setup(self) -> None:
                    self.preproc = VectorPreProcess(norm_space, role="actor")
                    self.act = Actor(action_dim=action_dim, network=actor_cfg)

                def __call__(
                    self, observation: Mapping[str, jax.Array], training: bool = False
                ) -> tuple[jax.Array, jax.Array]:
                    return self.act(self.preproc(observation), training)

                def shared_features(
                    self, observation: Mapping[str, jax.Array]
                ) -> dict[str, jax.Array]:
                    return self.preproc.shared_features(observation)

            class Merged_Critic(nn.Module):
                def setup(self) -> None:
                    self.preproc = VectorPreProcess(norm_space, role="critic")
                    self.critics = _critic_ensemble(critic_cfg, n_atoms=n_atoms, size=2)

                def __call__(
                    self,
                    observation: Mapping[str, jax.Array],
                    shared_features: Mapping[str, jax.Array],
                    actions: jax.Array,
                    training: bool = False,
                ) -> jax.Array:
                    return self.critics(self.preproc(observation, shared_features), actions, training)

            actor_model = Merged_Actor()
            critic_model = Merged_Critic()
            actor_fn = _make_apply_fn(actor_model, mutable=["batch_stats"])
            shared_preproc_fn = _make_apply_fn(actor_model, method=actor_model.shared_features)
            critic_fn = _make_critic_apply_fn(
                _make_apply_fn(critic_model, mutable=["batch_stats"]),
                shared_preproc_fn,
            )
            if key is None:
                return actor_fn, critic_fn

            dummy_obs = {
                name: np.zeros((1, *shape), dtype=np.float32) for name, shape in norm_space.items()
            }
            dummy_action = jnp.zeros((1, action_dim), dtype=jnp.float32)
            actor_key, critic_key = jax.random.split(key)

            policy_variables = actor_model.init(actor_key, dummy_obs, False)
            policy_variables["params"] = project_unit_norm_params(policy_variables["params"])
            shared_features = shared_preproc_fn(policy_variables, None, dummy_obs)

            critic_variables = critic_model.init(
                critic_key, dummy_obs, shared_features, dummy_action, False
            )
            critic_variables["params"] = project_unit_norm_params(critic_variables["params"])

            if print_model and print_summary:
                print(actor_model.tabulate(actor_key, dummy_obs, False))
                print(critic_model.tabulate(critic_key, dummy_obs, shared_features, dummy_action, False))
            return actor_fn, critic_fn, policy_variables, critic_variables

        return model_builder

    return model_builder_maker


__all__ = [
    "ACTIVATIONS",
    "COMPUTE_DTYPES",
    "Actor",
    "Critic",
    "Encoder",
    "FlashSACNetworkConfig",
    "UnitBatchNorm",
    "VectorPreProcess",
    "dot_general_in",
    "make_flashsac_model_builder",
]
