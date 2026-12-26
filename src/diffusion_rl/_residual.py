# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Additional FlowRL residual backbones for vector features and predictions."""

from typing import Callable, Optional, Sequence

import flax.linen as nn
import jax.numpy as jnp
from flax.linen.initializers import Initializer, zeros_init

from ._networks import orthogonal_init


class ResidualLinear(nn.Module):
    dim: int
    multiplier: int = 4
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
        residual = x
        if self.dropout and self.dropout > 0:
            x = nn.Dropout(rate=self.dropout)(x, deterministic=not training)
        if self.layer_norm:
            x = nn.LayerNorm()(x)
        x = nn.Dense(self.dim * self.multiplier, kernel_init=self.kernel_init(), bias_init=self.bias_init())(x)
        x = self.activation(x)
        x = nn.Dense(self.dim, kernel_init=self.kernel_init(), bias_init=self.bias_init())(x)

        if residual.shape != x.shape:
            residual = nn.Dense(self.dim, kernel_init=self.kernel_init(), bias_init=self.bias_init())(residual)

        return residual + x


class ResidualMLP(nn.Module):
    hidden_dims: Sequence[int]
    output_dim: int = 0
    multiplier: int = 4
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
        if len(self.hidden_dims) > 0:
            x = nn.Dense(self.hidden_dims[0], kernel_init=self.kernel_init(), bias_init=self.bias_init())(x)
        for size in self.hidden_dims:
            x = ResidualLinear(
                size,
                self.multiplier,
                self.activation,
                self.layer_norm,
                self.dropout,
                kernel_init=self.kernel_init,
                bias_init=self.bias_init,
            )(x, training)
        if self.output_dim > 0:
            x = self.activation(x)
            x = nn.Dense(self.output_dim, kernel_init=self.kernel_init(), bias_init=self.bias_init())(x)
        return x


class SimbaBlock(nn.Module):
    hidden_dim: int
    activation: Callable = nn.relu
    multiplier: int = 4

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        training: bool = False,
    ) -> jnp.ndarray:
        res = x
        x = nn.LayerNorm()(x)
        x = nn.Dense(self.hidden_dim * self.multiplier, kernel_init=nn.initializers.he_normal())(x)
        x = self.activation(x)
        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.he_normal())(x)
        return res + x


class Simba(nn.Module):
    """
    https://arxiv.org/abs/2410.09754
    """
    hidden_dims: Sequence[int]
    output_dim: int = 0
    activation: Callable = nn.relu
    multiplier: int = 4

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        training: bool = False,
    ) -> jnp.ndarray:
        # First projection
        x = nn.Dense(self.hidden_dims[0], kernel_init=orthogonal_init(1))(x)
        # Residual blocks
        for size in self.hidden_dims:
            x = SimbaBlock(
                size,
                self.activation,
                self.multiplier,
            )(x, training)
        # Final layer norm
        x = nn.LayerNorm()(x)
        # Output projection
        if self.output_dim > 0:
            # No activation here
            x = nn.Dense(self.output_dim, kernel_init=orthogonal_init(1))(x)
        return x


class BronetBlock(nn.Module):
    hidden_dim: int
    activation: Callable[[jnp.ndarray], jnp.ndarray]

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        training: bool = False,
    ) -> jnp.ndarray:
        res = nn.Dense(self.hidden_dim, kernel_init=orthogonal_init())(x)
        res = nn.LayerNorm()(res)
        res = self.activation(res)
        res = nn.Dense(self.hidden_dim, kernel_init=orthogonal_init())(res)
        res = nn.LayerNorm()(res)
        return res + x


class BroNet(nn.Module):
    """
    https://github.com/naumix/BiggerRegularizedCategorical/blob/a98a6378cfa4e875c0cf31de06801ae8cb8b1ed5/jaxrl/networks.py
    """
    hidden_dims: Sequence[int]
    output_dim: int = 0
    activation: Callable = nn.relu

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False):
        x = nn.Dense(self.hidden_dims[0], kernel_init=orthogonal_init())(x)
        x = nn.LayerNorm()(x)
        x = self.activation(x)
        for size in self.hidden_dims:
            x = BronetBlock(size, self.activation)(x)
        if self.output_dim > 0:
            x = nn.Dense(self.output_dim, kernel_init=orthogonal_init())(x)
        return x
