# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Static settings for the extracted MLP policies. Rebuild agents to change them."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Literal

from ._networks import get_activation


def _count(name: str, value: int, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(**settings: float) -> None:
    for name, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{name} must be a finite real number")


def _check_widths(widths: tuple[int, ...]) -> None:
    for width in widths:
        _count("MLP width", width)


@dataclass(frozen=True)
class _DiffusionConfig:
    hidden_dims: tuple[int, ...]
    activation: str
    time_dim: int
    steps: int
    clip_sampler: bool
    x_min: float
    x_max: float

    def __post_init__(self) -> None:
        _check_widths(self.hidden_dims)
        get_activation(self.activation)
        _count("steps", self.steps)
        _count("time_dim", self.time_dim)
        if self.time_dim % 2:
            raise ValueError("Fourier time_dim must be positive and even")
        if not isinstance(self.clip_sampler, bool):
            raise TypeError("clip_sampler must be a bool")
        _finite(x_min=self.x_min, x_max=self.x_max)
        if self.clip_sampler and not self.x_min < self.x_max:
            raise ValueError("Clipping requires x_min < x_max")


@dataclass(frozen=True)
class DPMDDiffusionConfig(_DiffusionConfig):
    """Cosine DDPM. Set lr_decay_steps and end_lr together for linear decay."""

    lr: float
    end_lr: float | None = None
    lr_decay_steps: int | None = None
    lr_decay_begin: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        _finite(lr=self.lr)
        _count("lr_decay_begin", self.lr_decay_begin, minimum=0)
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.lr_decay_steps is None:
            if self.end_lr is not None or self.lr_decay_begin:
                raise ValueError("Decay settings require lr_decay_steps")
        else:
            _count("lr_decay_steps", self.lr_decay_steps)
            _finite(end_lr=self.end_lr)
            if self.end_lr < 0:
                raise ValueError("Decay requires nonnegative end_lr")


@dataclass(frozen=True)
class DPMDConfig:
    """Twin Q critics, reference particles and best-of-num_samples evaluation."""

    critic_hidden_dims: tuple[int, ...]
    critic_activation: str
    critic_lr: float
    temp_lr: float
    discount: float
    num_samples: int
    num_particles: int
    target_kl: float
    ema: float
    old_policy_update_interval: int
    additive_noise: float
    diffusion: DPMDDiffusionConfig

    def __post_init__(self) -> None:
        _check_widths(self.critic_hidden_dims)
        if not isinstance(self.diffusion, DPMDDiffusionConfig):
            raise TypeError("DPMD requires DPMDDiffusionConfig")
        get_activation(self.critic_activation)
        _count("num_samples", self.num_samples)
        _count("num_particles", self.num_particles)
        _count("old_policy_update_interval", self.old_policy_update_interval)
        _finite(critic_lr=self.critic_lr, temp_lr=self.temp_lr, target_kl=self.target_kl,
                additive_noise=self.additive_noise, discount=self.discount, ema=self.ema)
        if not (0 <= self.discount <= 1 and 0 <= self.ema <= 1):
            raise ValueError("discount and ema must be in [0, 1]")
        if min(self.critic_lr, self.temp_lr) <= 0 or min(self.target_kl, self.additive_noise) < 0:
            raise ValueError("Expected positive learning rates and nonnegative KL and noise")


@dataclass(frozen=True)
class DPPODiffusionConfig(_DiffusionConfig):
    """FlowRL training scores by default, or a matched Gaussian at every step.

    In matched_gaussian mode min_logprob_denoising_std also floors sampling
    noise, including the final step. clip_sampler bounds the x0 estimate only.
    """

    noise_schedule: str
    min_logprob_denoising_std: float
    transition_mode: Literal["flowrl", "matched_gaussian"] = "flowrl"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.transition_mode not in ("flowrl", "matched_gaussian"):
            raise ValueError("transition_mode must be flowrl or matched_gaussian")
        if self.noise_schedule not in ("linear", "cosine"):
            raise ValueError("noise_schedule must be linear or cosine")
        _finite(min_logprob_denoising_std=self.min_logprob_denoising_std)
        if self.min_logprob_denoising_std <= 0:
            raise ValueError("min_logprob_denoising_std must be positive")


@dataclass(frozen=True)
class DPPOConfig:
    """Reverse-chain policy optimization with a scalar value and constant clipping."""

    critic_hidden_dims: tuple[int, ...]
    critic_activation: str
    actor_lr: float
    critic_lr: float
    gamma: float
    gae_lambda: float
    gamma_denoising: float
    clip_epsilon: float
    value_loss_coef: float
    use_clipped_value_loss: bool
    normalize_advantage: bool
    num_minibatches: int
    num_epochs: int
    max_grad_norm: float | None
    diffusion: DPPODiffusionConfig

    def __post_init__(self) -> None:
        _check_widths(self.critic_hidden_dims)
        if not isinstance(self.diffusion, DPPODiffusionConfig):
            raise TypeError("DPPO requires DPPODiffusionConfig")
        get_activation(self.critic_activation)
        _count("num_epochs", self.num_epochs)
        _count("num_minibatches", self.num_minibatches)
        if not isinstance(self.normalize_advantage, bool) or not isinstance(self.use_clipped_value_loss, bool):
            raise TypeError("normalize_advantage and use_clipped_value_loss must be bools")
        _finite(actor_lr=self.actor_lr, critic_lr=self.critic_lr, clip_epsilon=self.clip_epsilon,
                value_loss_coef=self.value_loss_coef, gamma=self.gamma, gae_lambda=self.gae_lambda,
                gamma_denoising=self.gamma_denoising)
        if not all(0 <= x <= 1 for x in (self.gamma, self.gae_lambda, self.gamma_denoising)):
            raise ValueError("Discount factors and gae_lambda must be in [0, 1]")
        if min(self.actor_lr, self.critic_lr, self.clip_epsilon) <= 0 or self.value_loss_coef < 0:
            raise ValueError("Expected positive learning rates and clipping, nonnegative value coefficient")
        if self.max_grad_norm is not None:
            _finite(max_grad_norm=self.max_grad_norm)
            if self.max_grad_norm <= 0:
                raise ValueError("max_grad_norm must be positive or None")
