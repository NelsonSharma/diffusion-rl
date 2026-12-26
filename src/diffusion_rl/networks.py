"""Static network choices for continuous vector models."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import flax.linen as nn
from flax.linen.initializers import Initializer

from ._networks import MLP, get_activation, orthogonal_init
from ._residual import BroNet, ResidualMLP, Simba
from ._validation import _count, _finite

_BACKBONES = {"mlp": MLP, "residual": ResidualMLP, "simba": Simba, "bronet": BroNet}


@dataclass(frozen=True)
class Network:
    """One registered Linen network, with a hidden width per layer or block.

    MLP and residual support LayerNorm, dropout in [0,1) and zero-argument
    initializer factories. Residual and Simba support an expansion multiplier
    (default 4). Simba and BroNet require constant widths and use fixed norms
    and initializers. All settings are static.
    """

    family: Literal["mlp", "residual", "simba", "bronet"]
    hidden_dims: tuple[int, ...]
    activation: str
    layer_norm: bool = False
    dropout: float = 0.0
    multiplier: int | None = None
    kernel_init: Callable[[], Initializer] | None = None
    bias_init: Callable[[], Initializer] | None = None

    def __post_init__(self) -> None:
        if self.family not in _BACKBONES:
            raise ValueError(f"Unknown network {self.family!r}, choose from {tuple(_BACKBONES)}")
        get_activation(self.activation)
        if not isinstance(self.hidden_dims, tuple):
            raise TypeError("hidden_dims must be a tuple")
        for width in self.hidden_dims:
            _count("hidden width", width)
        if not isinstance(self.layer_norm, bool):
            raise TypeError("layer_norm must be a bool")
        _finite(dropout=self.dropout)
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        if self.multiplier is not None:
            _count("multiplier", self.multiplier)
            if self.family not in ("residual", "simba"):
                raise ValueError("Only residual and simba support multiplier")
        for init in (self.kernel_init, self.bias_init):
            if init is not None and not callable(init):
                raise TypeError("Expected an initializer factory")
        if self.family in ("simba", "bronet"):
            if len(set(self.hidden_dims)) != 1:
                raise ValueError(f"{self.family} requires nonempty equal hidden widths")
            if self.layer_norm or self.dropout or self.kernel_init is not None or self.bias_init is not None:
                raise ValueError(f"{self.family} has fixed normalization and initialization, no dropout")
        if not self.hidden_dims and (self.family != "mlp" or self.dropout or self.layer_norm):
            raise ValueError("Only a plain MLP can have no hidden layers")

    def build(self, output_dim: int = 0) -> nn.Module:
        """Build features (0) or project to output_dim. Input/output are float32 [...,D].

        Call with training=True and a dropout key for stochastic training.
        """
        _count("output_dim", output_dim, minimum=0)
        options = {}
        if self.family in ("mlp", "residual"):
            options.update(layer_norm=self.layer_norm, dropout=self.dropout,
                           kernel_init=self.kernel_init or orthogonal_init,
                           bias_init=self.bias_init or nn.initializers.zeros_init)
        if self.multiplier is not None:
            options["multiplier"] = self.multiplier
        return _BACKBONES[self.family](
            hidden_dims=self.hidden_dims, output_dim=output_dim,
            activation=get_activation(self.activation), **options,
        )
