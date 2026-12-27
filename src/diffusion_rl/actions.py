"""Explicit action conversion at the caller boundary."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ._validation import _count, _finite


@dataclass(frozen=True)
class ActionBounds:
    """Per-coordinate executable bounds for a normalized [-1,1] policy.

    Host methods accept finite float32 [...,A] arrays. Out-of-range inputs
    raise unless clip=True. Neither method changes the agent or its samples.
    """

    low: tuple[float, ...]
    high: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.low, tuple) or not isinstance(self.high, tuple):
            raise TypeError("low and high must be tuples")
        if not self.low or len(self.low) != len(self.high):
            raise ValueError("Expected equally sized nonempty bounds")
        for low, high in zip(self.low, self.high, strict=True):
            _finite(low=low, high=high)
            if max(abs(low), abs(high), high - low) > float(jnp.finfo(jnp.float32).max):
                raise ValueError("Bounds and widths must fit float32")
        lo, hi = self._limits()
        if not jnp.all(jnp.isfinite(hi - lo) & (hi > lo)):
            raise ValueError("Each float32 high must exceed low with finite width")

    def _limits(self) -> tuple[jax.Array, jax.Array]:
        return jnp.asarray(self.low, jnp.float32), jnp.asarray(self.high, jnp.float32)

    def _checked(self, x: jax.Array, lo, hi, clip: bool) -> jax.Array:
        if not isinstance(clip, bool):
            raise TypeError("clip must be a bool")
        if x.ndim < 1 or x.shape[-1] != len(self.low):
            raise ValueError("Expected final action dimension to match bounds")
        if x.dtype != jnp.float32:
            raise TypeError("Expected float32 actions")
        if not jnp.all(jnp.isfinite(x)):
            raise ValueError("Actions must be finite")
        if clip:
            return jnp.clip(x, lo, hi)
        if not jnp.all((lo <= x) & (x <= hi)):
            raise ValueError("Action outside bounds")
        return x

    def normalize(self, action: jax.Array, *, clip: bool = False) -> jax.Array:
        """Map executable actions to normalized replay coordinates."""
        lo, hi = self._limits()
        x = self._checked(action, lo, hi, clip)
        return ((x - lo) / (hi - lo)) * 2 - 1

    def denormalize(self, action: jax.Array, *, clip: bool = False) -> jax.Array:
        """Map normalized actions to executable coordinates."""
        lo, hi = self._limits()
        z = self._checked(action, -1., 1., clip)
        weight = (z + 1) * .5
        return jnp.where(z <= 0, lo + weight * (hi - lo), hi - (1 - weight) * (hi - lo))


def _check_latent(z: jax.Array, width: int) -> None:
    if z.ndim < 1 or z.shape[-1] != width:
        raise ValueError(f"Expected latent width {width}")
    if z.dtype != jnp.float32:
        raise TypeError("Expected float32 latent actions")
    if not jnp.all(jnp.isfinite(z)):
        raise ValueError("Latent actions must be finite")


@dataclass(frozen=True)
class ArgmaxDecoder:
    """Fixed unordered categories, one continuous DPPO coordinate per category."""

    num_categories: int

    def __post_init__(self) -> None:
        _count("num_categories", self.num_categories, minimum=2)

    @property
    def latent_dim(self) -> int:
        """Required width of the continuous endpoint."""
        return self.num_categories

    def decode(self, z: jax.Array) -> jax.Array:
        """Host map from finite float32 [...,N] to int32 [...,1]. First maximum wins."""
        _check_latent(z, self.latent_dim)
        return jnp.argmax(z, axis=-1, keepdims=True).astype(jnp.int32)


@dataclass(frozen=True)
class OrdinalBins:
    """Ordered categories only. Supply one fixed cut between consecutive ranks."""

    thresholds: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.thresholds, tuple) or not self.thresholds:
            raise ValueError("thresholds must be a nonempty tuple")
        for cut in self.thresholds:
            _finite(threshold=cut)
            if abs(cut) > float(jnp.finfo(jnp.float32).max):
                raise ValueError("thresholds must fit float32")
        cuts = jnp.asarray(self.thresholds, dtype=jnp.float32)
        if not jnp.all(cuts[1:] > cuts[:-1]):
            raise ValueError("thresholds must increase strictly in float32")

    @property
    def latent_dim(self) -> int:
        """Ordinal decoding requires a scalar continuous endpoint."""
        return 1

    @property
    def num_categories(self) -> int:
        """Number of ranks including the two unbounded outer intervals."""
        return len(self.thresholds) + 1

    def decode(self, z: jax.Array) -> jax.Array:
        """Host map from finite float32 [...,1] to int32 [...,1]. Equality enters the higher bin."""
        _check_latent(z, self.latent_dim)
        cuts = jnp.asarray(self.thresholds, dtype=jnp.float32)
        return jnp.searchsorted(cuts, z, side="right").astype(jnp.int32)
