# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Linen modules used by both diffusion policies and their scalar critics."""

from typing import Callable, Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import Initializer, zeros_init


def get_activation(activation: str):
    functions = {
        "relu": jax.nn.relu,
        "elu": jax.nn.elu,
        "mish": mish,
        "silu": jax.nn.silu,
        "tanh": jax.nn.tanh,
    }
    if activation not in functions:
        raise ValueError(f"Unknown activation {activation!r}, expected one of {tuple(functions)}")
    return functions[activation]


def mish(x):
    return x * jnp.tanh(nn.softplus(x))


def orthogonal_init(scale: Optional[float] = None):
    if scale is None:
        scale = jnp.sqrt(2)
    return nn.initializers.orthogonal(scale)


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    output_dim: int = 0
    activation: Callable = nn.relu
    layer_norm: bool = False
    dropout: Optional[float] = None
    kernel_init: Initializer = orthogonal_init
    bias_init: Initializer = zeros_init

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        training: bool = False,
    ) -> jnp.ndarray:
        for size in self.hidden_dims:
            x = nn.Dense(size, kernel_init=self.kernel_init(), bias_init=self.bias_init())(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = self.activation(x)
            if self.dropout and self.dropout > 0:
                x = nn.Dropout(rate=self.dropout)(x, deterministic=not training)
        if self.output_dim > 0:
            x = nn.Dense(self.output_dim, kernel_init=self.kernel_init(), bias_init=self.bias_init())(x)
        return x


class PositionalEmbedding(nn.Module):
    output_dim: int
    max_positions: int = 10000

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False):
        half_dim = self.output_dim // 2
        f = jnp.log(self.max_positions) / (half_dim - 1)
        f = jnp.exp(jnp.arange(half_dim) * -f)
        f = x * f
        return jnp.concatenate([jnp.cos(f), jnp.sin(f)], axis=-1)


class LearnableFourierEmbedding(nn.Module):
    output_dim: int

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False):
        w = self.param('kernel', nn.initializers.normal(0.2),
                        (self.output_dim // 2, x.shape[-1]), jnp.float32)
        f = 2 * jnp.pi * x @ w.T
        return jnp.concatenate([jnp.cos(f), jnp.sin(f)], axis=-1)


def _check_output(role: str, y: jax.Array, leading: tuple[int, ...], width: int | None = None):
    """Check static shape and dtype even during tracing, before any broadcasting."""
    shape = getattr(y, "shape", ())
    if not shape or shape[:-1] != leading or not shape[-1] or (width and shape[-1] != width):
        raise ValueError(f"{role} must preserve {leading} and output width {width or '> 0'}, got {shape}")
    if y.dtype != jnp.float32:
        raise TypeError(f"{role} must output float32, got {y.dtype}")


class DDPMBackbone(nn.Module):
    noise_predictor: nn.Module
    time_embedding: nn.Module
    cond_embedding: nn.Module
    time_dim: int
    time_projection: nn.Module | None = None
    fusion: nn.Module | None = None
    separate_action: bool = False

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        time: jnp.ndarray,
        condition: jnp.ndarray,
        training: bool = False,
    ) -> jnp.ndarray:
        leading = x.shape[:-1]
        time = self.time_embedding(time, training=training)
        _check_output("time embedding", time, leading, self.time_dim)
        # Keep the original compact MLP_0 parameter path and initialization key.
        projection = self.time_projection
        if projection is None:
            projection = MLP(hidden_dims=(self.time_dim, self.time_dim), activation=mish)
        time = projection(time, training=training)
        _check_output("time projection", time, leading)
        condition = self.cond_embedding(condition, training=training)
        _check_output("conditioner", condition, leading)
        if self.fusion is None:
            parts = (time, condition) if self.separate_action else (x, time, condition)
            inputs = jnp.concatenate(parts, axis=-1)
        else:
            inputs = self.fusion(x, time, condition, training=training)
            _check_output("fusion", inputs, leading)
        if self.separate_action:
            eps = self.noise_predictor(x, inputs, training=training)
        else:
            eps = self.noise_predictor(inputs, training=training)
        _check_output("epsilon predictor", eps, leading, x.shape[-1])
        return eps


class Ensemblize(nn.Module):
    base: nn.Module
    ensemble_size: int

    @nn.compact
    def __call__(self, obs, action, training: bool = False) -> jnp.ndarray:
        def call_base(base_instance, obs, action, training):
            return base_instance(obs, action, training)

        vmap_fn = nn.vmap(
            call_base,
            variable_axes={True: 0},  # Surface all initialized collections to Model.create.
            split_rngs={"params": True, "dropout": True},
            in_axes=None,
            out_axes=0,
            axis_size=self.ensemble_size,
        )
        return vmap_fn(self.base, obs, action, training)


class ScalarCritic(nn.Module):
    backbone: nn.Module
    head: nn.Module | None = None
    kernel_init: Initializer = orthogonal_init
    bias_init: Initializer = zeros_init

    @nn.compact
    def __call__(
        self,
        obs: jnp.ndarray,
        action: Optional[jnp.ndarray] = None,
        training: bool = False,
    ) -> jnp.ndarray:
        if action is None:
            x = obs
        else:
            x = jnp.concatenate([obs, action], axis=-1)
        x = self.backbone(x, training=training)
        _check_output("critic backbone", x, obs.shape[:-1])
        if self.head is None:
            x = nn.Dense(1, kernel_init=self.kernel_init(), bias_init=self.bias_init())(x)
        else:
            x = self.head(x, training=training)
        _check_output("scalar critic head", x, obs.shape[:-1], 1)
        return x


class GaussianCritic(nn.Module):
    """FlowRL Gaussian return critic with a two-coordinate raw head."""

    backbone: nn.Module
    head: nn.Module | None = None

    @nn.compact
    def __call__(self, obs, action, training: bool = False):
        x = self.backbone(jnp.concatenate([obs, action], axis=-1), training=training)
        _check_output("critic backbone", x, obs.shape[:-1])
        if self.head is None:
            x = nn.Dense(2, kernel_init=orthogonal_init(), bias_init=zeros_init())(x)
        else:
            x = self.head(x, training=training)
        _check_output("Gaussian critic head", x, obs.shape[:-1], 2)
        return x[..., :1], jax.nn.softplus(x[..., 1:])


class TunableCoefficient(nn.Module):
    init_value: float

    @nn.compact
    def __call__(self) -> jnp.ndarray:
        return self.param("value", lambda key: jnp.full((), self.init_value, dtype=jnp.float32))


class PositiveTunableCoefficient(nn.Module):
    init_value: float

    @nn.compact
    def __call__(self) -> jnp.ndarray:
        log_value = self.param("value", lambda key: jnp.full((), jnp.log(self.init_value), dtype=jnp.float32))
        return jnp.exp(log_value)
