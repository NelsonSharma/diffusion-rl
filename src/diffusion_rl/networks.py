"""Static network choices for continuous vector models."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import flax.linen as nn
from flax.linen.initializers import Initializer

from ._denoisers import Transformer, UNet1D
from ._networks import (
    DDPMBackbone, GaussianCritic, LearnableFourierEmbedding, MLP, PositionalEmbedding,
    ScalarCritic, get_activation, orthogonal_init,
)
from ._residual import BroNet, ResidualMLP, Simba
from ._validation import _count, _finite

if TYPE_CHECKING:
    from .config import DPMDConfig, OffPolicyDiffusionConfig, DPPOConfig, DPPODiffusionConfig, _OffPolicyConfig

__all__ = ["Network", "ModuleSpec", "NetworkSpec", "PredictorSpec", "Transformer", "UNet1D"]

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


ModuleSpec = nn.Module | Callable[[], nn.Module]
NetworkSpec = Network | ModuleSpec
PredictorSpec = NetworkSpec | UNet1D | Transformer


def _select(spec: PredictorSpec | None, widths: tuple[int, ...] | None,
            activation: str | None, role: str) -> PredictorSpec:
    """Preserve the original constructor, with one unambiguous source per role."""
    if spec is None:
        if widths is None or activation is None:
            raise ValueError(f"{role} requires MLP widths and activation or an explicit network")
        return Network("mlp", tuple(widths), activation)
    if widths is not None or activation is not None:
        raise ValueError(f"Set the legacy widths and activation to None when supplying {role}")
    return spec


def _module(spec: PredictorSpec, role: str, output_dim: int = 0) -> nn.Module:
    if isinstance(spec, (UNet1D, Transformer)):
        if role != "predictor":
            raise TypeError(f"{role} cannot use a predictor-only architecture")
        if output_dim % spec.patch_size:
            raise ValueError("act_dim must be divisible by patch_size")
        return spec.build()
    if isinstance(spec, Network):
        if role in ("fusion", "time embedding"):
            raise TypeError(f"{role} needs a custom Linen module or factory")
        return spec.build(output_dim)
    if not isinstance(spec, nn.Module) and callable(spec):
        spec = spec()
    if not isinstance(spec, nn.Module):
        raise TypeError(f"{role} must be a Linen module or a factory returning one")
    try:
        hash(spec)
    except TypeError as exc:
        raise TypeError(f"{role} requires hashable static Linen module settings for JIT") from exc
    return spec


def _actor(cfg: "OffPolicyDiffusionConfig | DPPODiffusionConfig", act_dim: int) -> DDPMBackbone:
    predictor = _select(cfg.predictor, cfg.hidden_dims, cfg.activation, "predictor")
    conditioner = cfg.conditioner
    if conditioner is None:
        activation = predictor.activation if isinstance(predictor, (Network, UNet1D, Transformer)) else "mish"
        conditioner = Network("mlp", (128, 128), activation)
    if cfg.time_embedding == "learnable_fourier":
        embedding = LearnableFourierEmbedding(cfg.time_dim)
    elif cfg.time_embedding == "positional":
        embedding = PositionalEmbedding(cfg.time_dim, 10000 if cfg.max_positions is None else cfg.max_positions)
    else:
        embedding = _module(cfg.time_embedding, "time embedding")
    return DDPMBackbone(
        noise_predictor=_module(predictor, "predictor", act_dim),
        separate_action=isinstance(predictor, (UNet1D, Transformer)),
        cond_embedding=_module(conditioner, "conditioner"),
        time_embedding=embedding,
        time_dim=cfg.time_dim,
        time_projection=None if cfg.time_projection is None else _module(cfg.time_projection, "time projection"),
        fusion=None if cfg.fusion is None else _module(cfg.fusion, "fusion"),
    )


def _critic(cfg: "DPMDConfig | DPPOConfig | _OffPolicyConfig", *,
            gaussian: bool = False) -> ScalarCritic | GaussianCritic:
    backbone = _select(cfg.critic_backbone, cfg.critic_hidden_dims, cfg.critic_activation, "critic backbone")
    critic = GaussianCritic if gaussian else ScalarCritic
    return critic(
        backbone=_module(backbone, "critic backbone"),
        head=None if cfg.critic_head is None else _module(cfg.critic_head, "critic head", 2 if gaussian else 1),
    )
