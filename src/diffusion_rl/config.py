# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Static settings for the extracted MLP policies. Rebuild agents to change them."""

from dataclasses import dataclass


def _check_widths(widths: tuple[int, ...]) -> None:
    if any(width <= 0 for width in widths):
        raise ValueError("MLP widths must be positive")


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
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.time_dim <= 0 or self.time_dim % 2:
            raise ValueError("Fourier time_dim must be positive and even")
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
        if self.lr <= 0 or self.lr_decay_begin < 0:
            raise ValueError("Expected positive lr and nonnegative lr_decay_begin")
        if self.lr_decay_steps is None:
            if self.end_lr is not None or self.lr_decay_begin:
                raise ValueError("Decay settings require lr_decay_steps")
        elif self.lr_decay_steps <= 0 or self.end_lr is None or self.end_lr < 0:
            raise ValueError("Decay requires positive lr_decay_steps and nonnegative end_lr")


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
        if min(self.num_samples, self.num_particles, self.old_policy_update_interval) <= 0:
            raise ValueError("Candidate count, particle count and reference interval must be positive")
        if not (0 <= self.discount <= 1 and 0 <= self.ema <= 1):
            raise ValueError("discount and ema must be in [0, 1]")
        if min(self.critic_lr, self.temp_lr) <= 0 or min(self.target_kl, self.additive_noise) < 0:
            raise ValueError("Expected positive learning rates and nonnegative KL and noise")


@dataclass(frozen=True)
class DPPODiffusionConfig(_DiffusionConfig):
    """DDPM with a linear or cosine schedule and a log-probability std floor."""

    noise_schedule: str
    min_logprob_denoising_std: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.noise_schedule not in ("linear", "cosine"):
            raise ValueError("noise_schedule must be linear or cosine")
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
        if min(self.num_epochs, self.num_minibatches) <= 0:
            raise ValueError("num_epochs and num_minibatches must be positive")
        if not all(0 <= x <= 1 for x in (self.gamma, self.gae_lambda, self.gamma_denoising)):
            raise ValueError("Discount factors and gae_lambda must be in [0, 1]")
        if min(self.actor_lr, self.critic_lr, self.clip_epsilon) <= 0 or self.value_loss_coef < 0:
            raise ValueError("Expected positive learning rates and clipping, nonnegative value coefficient")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None")
