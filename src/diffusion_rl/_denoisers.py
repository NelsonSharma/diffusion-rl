"""Optional Linen epsilon predictors for fixed-width continuous action vectors."""

from dataclasses import dataclass
from typing import Literal

import flax.linen as nn
import jax
import jax.numpy as jnp

from ._networks import get_activation
from ._validation import _count, _finite


def _validate_common(patch_size: int, activation: str, dropout: float) -> None:
    _count("patch_size", patch_size)
    get_activation(activation)
    _finite(dropout=dropout)
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0,1)")


def _patches(x: jax.Array, context: jax.Array, size: int) -> tuple[jax.Array, jax.Array]:
    """Flatten only independent examples. Never normalize or attend across them."""
    if x.ndim < 1 or not x.shape[-1] or x.shape[-1] % size:
        raise ValueError("Action width must be positive and divisible by patch_size")
    if context.ndim < 1 or context.shape[:-1] != x.shape[:-1] or not context.shape[-1]:
        raise ValueError("Context must match leading action axes and have positive width")
    if x.dtype != jnp.float32 or context.dtype != jnp.float32:
        raise TypeError("Expected float32 actions and context")
    return x.reshape(-1, x.shape[-1] // size, size), context.reshape(-1, context.shape[-1])


@dataclass(frozen=True, kw_only=True)
class UNet1D:
    """Conditional 1D U-Net predictor. Each level has a width in channels.

    Group normalization spans positions and channels within each example.
    The context modulates every residual block by scale and shift (film)
    or shift alone (add). All settings are static.
    """

    channels: tuple[int, ...]
    blocks_per_level: int = 1
    kernel_size: int = 3
    groups: int = 1
    patch_size: int = 1
    conditioning: Literal["film", "add"] = "film"
    activation: str = "silu"
    dropout: float = 0.0

    def __post_init__(self) -> None:
        _validate_common(self.patch_size, self.activation, self.dropout)
        _count("blocks_per_level", self.blocks_per_level)
        _count("kernel_size", self.kernel_size)
        _count("groups", self.groups)
        if not isinstance(self.channels, tuple) or len(self.channels) < 2:
            raise ValueError("channels must be a tuple of at least two widths")
        for width in self.channels:
            _count("channel width", width)
            if width % self.groups or width // self.groups < 2:
                raise ValueError("Use equal groups with at least two channels each")
        if self.conditioning not in ("film", "add"):
            raise ValueError("U-Net conditioning must be film or add")

    def build(self) -> nn.Module:
        """Map float32 actions [...,A] and context [...,C] to epsilon [...,A].

        A must be divisible by patch_size. Set training=True with a dropout
        RNG for stochastic training when dropout is nonzero.
        """
        return _UNet(self)


class _ResidualBlock(nn.Module):
    spec: UNet1D
    width: int

    @nn.compact
    def __call__(self, x, context, *, training):
        cfg = self.spec
        skip = x if x.shape[-1] == self.width else nn.Dense(self.width)(x)
        h = nn.Conv(self.width, (cfg.kernel_size,))(x)
        h = nn.GroupNorm(num_groups=cfg.groups)(h)
        if cfg.conditioning == "film":
            scale, shift = jnp.split(nn.Dense(2 * self.width)(context), 2, axis=-1)
            h = h * (1 + scale[:, None, :]) + shift[:, None, :]
        else:
            h = h + nn.Dense(self.width)(context)[:, None, :]
        h = get_activation(cfg.activation)(h)
        h = nn.Dropout(cfg.dropout)(h, deterministic=not training)
        return skip + nn.Conv(self.width, (cfg.kernel_size,))(h)


class _UNet(nn.Module):
    spec: UNet1D

    @nn.compact
    def __call__(self, x, context, *, training=False):
        cfg = self.spec
        h, context = _patches(x, context, cfg.patch_size)
        skips = []
        for level, width in enumerate(cfg.channels):
            if level:
                h = nn.Conv(width, (cfg.kernel_size,), strides=(2,), padding="SAME")(h)
            for _ in range(cfg.blocks_per_level):
                h = _ResidualBlock(cfg, width)(h, context, training=training)
            if level < len(cfg.channels) - 1:
                skips.append(h)

        for skip in reversed(skips):
            # SAME stride two rounds up. Remove only the extra rightmost copy.
            h = jnp.repeat(h, 2, axis=1)[:, :skip.shape[1]]
            h = jnp.concatenate((h, skip), axis=-1)
            for _ in range(cfg.blocks_per_level):
                h = _ResidualBlock(cfg, skip.shape[-1])(h, context, training=training)
        return nn.Dense(cfg.patch_size)(h).reshape(x.shape)


@dataclass(frozen=True, kw_only=True)
class Transformer:
    """Bidirectional pre-norm transformer over adjacent action coordinates.

    Context enters as a prefix token or an additive embedding. Positions
    are learned or sinusoidal. Dropout acts on both residual branches.
    """

    depth: int
    model_dim: int
    num_heads: int
    ffn_dim: int
    patch_size: int = 1
    conditioning: Literal["token", "add"] = "token"
    position: Literal["learned", "sinusoidal"] = "learned"
    activation: str = "silu"
    dropout: float = 0.0

    def __post_init__(self) -> None:
        _validate_common(self.patch_size, self.activation, self.dropout)
        _count("depth", self.depth)
        _count("model_dim", self.model_dim, minimum=2)
        _count("num_heads", self.num_heads)
        _count("ffn_dim", self.ffn_dim)
        if self.model_dim % self.num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if self.conditioning not in ("token", "add"):
            raise ValueError("Transformer conditioning must be token or add")
        if self.position not in ("learned", "sinusoidal"):
            raise ValueError("position must be learned or sinusoidal")

    def build(self) -> nn.Module:
        """Map float32 actions [...,A] and context [...,C] to epsilon [...,A].

        A must be divisible by patch_size. Set training=True with a dropout
        RNG for stochastic training when dropout is nonzero.
        """
        return _Transformer(self)


class _Transformer(nn.Module):
    spec: Transformer

    @nn.compact
    def __call__(self, x, context, *, training=False):
        cfg = self.spec
        patches, context = _patches(x, context, cfg.patch_size)
        h = nn.Dense(cfg.model_dim)(patches)
        condition = nn.Dense(cfg.model_dim)(context)[:, None, :]
        if cfg.conditioning == "token":
            h = jnp.concatenate((condition, h), axis=1)
        else:
            h = h + condition

        if cfg.position == "learned":
            h = h + self.param("position", nn.initializers.normal(0.02), h.shape[1:])
        else:
            index = jnp.arange(cfg.model_dim)
            frequency = 10000.0 ** (-2 * (index // 2) / cfg.model_dim)
            angle = jnp.arange(h.shape[1])[:, None] * frequency
            h = h + jnp.where(index % 2 == 0, jnp.sin(angle), jnp.cos(angle))

        for _ in range(cfg.depth):
            attended = nn.MultiHeadDotProductAttention(num_heads=cfg.num_heads)(nn.LayerNorm()(h))
            h = h + nn.Dropout(cfg.dropout)(attended, deterministic=not training)
            hidden = nn.Dense(cfg.ffn_dim)(nn.LayerNorm()(h))
            update = nn.Dense(cfg.model_dim)(get_activation(cfg.activation)(hidden))
            h = h + nn.Dropout(cfg.dropout)(update, deterministic=not training)
        if cfg.conditioning == "token":
            h = h[:, 1:]
        return nn.Dense(cfg.patch_size)(nn.LayerNorm()(h)).reshape(x.shape)
