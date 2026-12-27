# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Static settings for continuous diffusion agents. Rebuild agents to change them."""

from dataclasses import dataclass, field
from typing import Literal

import jax.numpy as jnp
import optax

from .actions import ActionBounds, ArgmaxDecoder, OrdinalBins
from ._validation import _count, _finite
from .networks import ModuleSpec, Network, NetworkSpec, PredictorSpec, Transformer, UNet1D, _select


def _validate_decay(end_lr: float | None, steps: int | None, begin: int) -> None:
    _count("lr_decay_begin", begin, minimum=0)
    if steps is None:
        if end_lr is not None or begin:
            raise ValueError("Decay settings require lr_decay_steps")
    else:
        _count("lr_decay_steps", steps)
        _finite(end_lr=end_lr)
        if end_lr < 0:
            raise ValueError("Decay requires nonnegative end_lr")


@dataclass(frozen=True, kw_only=True)
class AdamConfig:
    """Optax Adam settings for one role. Linear decay counts updates of that role."""

    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    eps_root: float = 0.0
    end_lr: float | None = None
    lr_decay_steps: int | None = None
    lr_decay_begin: int = 0

    def __post_init__(self) -> None:
        _finite(b1=self.b1, b2=self.b2, eps=self.eps, eps_root=self.eps_root)
        if not (0 <= self.b1 < 1 and 0 <= self.b2 < 1 and self.eps > 0 and self.eps_root >= 0):
            raise ValueError("Adam requires b1,b2 in [0,1), eps > 0 and eps_root >= 0")
        _validate_decay(self.end_lr, self.lr_decay_steps, self.lr_decay_begin)

    def _build(self, lr: float, *, legacy: "OffPolicyDiffusionConfig | None" = None) -> optax.GradientTransformation:
        schedule = legacy if legacy is not None and legacy.lr_decay_steps is not None else self
        if schedule.lr_decay_steps is not None:
            lr = optax.linear_schedule(lr, schedule.end_lr, schedule.lr_decay_steps, schedule.lr_decay_begin)
        return optax.adam(lr, b1=self.b1, b2=self.b2, eps=self.eps, eps_root=self.eps_root)


@dataclass(frozen=True, kw_only=True)
class _AgentConfig:
    actor_optimizer: AdamConfig = AdamConfig()
    critic_optimizer: AdamConfig = AdamConfig()
    action_bounds: ActionBounds | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.actor_optimizer, AdamConfig) or not isinstance(self.critic_optimizer, AdamConfig):
            raise TypeError("actor_optimizer and critic_optimizer require AdamConfig")
        if (isinstance(self.diffusion, OffPolicyDiffusionConfig) and self.diffusion.lr_decay_steps is not None
                and self.actor_optimizer.lr_decay_steps is not None):
            raise ValueError("Specify actor decay only once")
        if self.action_bounds is not None:
            if not isinstance(self.action_bounds, ActionBounds):
                raise TypeError("action_bounds requires ActionBounds")
            if (self.diffusion.x_min, self.diffusion.x_max) != (-1, 1):
                raise ValueError("Action normalization requires [-1,1] coordinates")


@dataclass(frozen=True)
class _DiffusionConfig:
    hidden_dims: tuple[int, ...] | None
    activation: str | None
    time_dim: int
    steps: int
    clip_sampler: bool
    x_min: float
    x_max: float
    predictor: PredictorSpec | None = field(default=None, kw_only=True)
    conditioner: NetworkSpec | None = field(default=None, kw_only=True)
    time_embedding: str | ModuleSpec = field(default="learnable_fourier", kw_only=True)
    max_positions: int | None = field(default=None, kw_only=True)
    time_projection: NetworkSpec | None = field(default=None, kw_only=True)
    fusion: ModuleSpec | None = field(default=None, kw_only=True)
    t_min: float = field(default=0.001, kw_only=True)
    t_max: float | None = field(default=None, kw_only=True)
    t_schedule_n: float = field(default=1.0, kw_only=True)
    cosine_s: float | None = field(default=None, kw_only=True)
    beta0: float | None = field(default=None, kw_only=True)
    beta1: float | None = field(default=None, kw_only=True)

    @property
    def time_bounds(self) -> tuple[float, float]:
        """Forward time interval and reverse grid endpoints."""
        limit = 0.9946 if self.noise_schedule == "cosine" else 1.0
        return self.t_min, limit if self.t_max is None else self.t_max

    def __post_init__(self) -> None:
        _select(self.predictor, self.hidden_dims, self.activation, "predictor")
        _count("steps", self.steps)
        if self.noise_schedule not in ("linear", "cosine"):
            raise ValueError("noise_schedule must be linear or cosine")
        lo, hi = self.time_bounds
        _finite(t_min=lo, t_max=hi, t_schedule_n=self.t_schedule_n)
        if not 0 < lo < hi <= 1 or self.t_schedule_n <= 0:
            raise ValueError("Require 0 < t_min < t_max <= 1 and positive t_schedule_n")
        if self.noise_schedule == "cosine":
            if self.beta0 is not None or self.beta1 is not None or hi > 0.9946:
                raise ValueError("Cosine requires t_max <= 0.9946 and no linear betas")
            if self.cosine_s is not None:
                _finite(cosine_s=self.cosine_s)
                if self.cosine_s < 0:
                    raise ValueError("cosine_s must be nonnegative")
        else:
            if self.cosine_s is not None:
                raise ValueError("Linear schedule does not use cosine_s")
            for beta in (self.beta0, self.beta1):
                if beta is not None:
                    _finite(beta=beta)
                    if beta <= 0:
                        raise ValueError("Linear betas must be positive")
        _count("time_dim", self.time_dim)
        if isinstance(self.time_embedding, str):
            if self.time_embedding not in ("learnable_fourier", "positional"):
                raise ValueError("Unknown time embedding")
            if self.time_dim % 2:
                raise ValueError("Built-in time embeddings require even time_dim")
        if self.time_embedding == "positional":
            _count("positional time_dim", self.time_dim, minimum=4)
            if self.max_positions is not None:
                _count("max_positions", self.max_positions, minimum=2)
        elif self.max_positions is not None:
            raise ValueError("Only positional embeddings use max_positions")
        if not isinstance(self.clip_sampler, bool):
            raise TypeError("clip_sampler must be a bool")
        _finite(x_min=self.x_min, x_max=self.x_max)
        if self.clip_sampler and not self.x_min < self.x_max:
            raise ValueError("Clipping requires x_min < x_max")


@dataclass(frozen=True)
class OffPolicyDiffusionConfig(_DiffusionConfig):
    """DDPM with cosine default. Set lr_decay_steps and end_lr together for linear decay."""

    lr: float
    end_lr: float | None = None
    lr_decay_steps: int | None = None
    lr_decay_begin: int = 0
    noise_schedule: str = field(default="cosine", kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        _finite(lr=self.lr)
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        _validate_decay(self.end_lr, self.lr_decay_steps, self.lr_decay_begin)


@dataclass(frozen=True)
class DPMDDiffusionConfig(OffPolicyDiffusionConfig):
    """DPMD's existing actor configuration."""


@dataclass(frozen=True)
class DPMDConfig(_AgentConfig):
    """Twin Q critics, reference particles and best-of-num_samples evaluation."""

    critic_hidden_dims: tuple[int, ...] | None
    critic_activation: str | None
    critic_backbone: NetworkSpec | None = field(default=None, kw_only=True)
    critic_head: NetworkSpec | None = field(default=None, kw_only=True)
    critic_lr: float
    temp_lr: float
    temp_optimizer: AdamConfig = field(default=AdamConfig(), kw_only=True)
    discount: float
    num_samples: int
    num_particles: int
    target_kl: float
    ema: float
    old_policy_update_interval: int
    additive_noise: float
    diffusion: DPMDDiffusionConfig

    def __post_init__(self) -> None:
        _select(self.critic_backbone, self.critic_hidden_dims, self.critic_activation, "critic backbone")
        if not isinstance(self.diffusion, DPMDDiffusionConfig):
            raise TypeError("DPMD requires DPMDDiffusionConfig")
        super().__post_init__()
        if not isinstance(self.temp_optimizer, AdamConfig):
            raise TypeError("temp_optimizer requires AdamConfig")
        _count("num_samples", self.num_samples)
        _count("num_particles", self.num_particles, minimum=2)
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
        for spec in (self.predictor, self.conditioner, self.time_projection):
            if isinstance(spec, (Network, UNet1D, Transformer)) and spec.dropout:
                raise ValueError("DPPO sampling and scoring require a deterministic actor without dropout")
        if self.transition_mode not in ("flowrl", "matched_gaussian"):
            raise ValueError("transition_mode must be flowrl or matched_gaussian")
        _finite(min_logprob_denoising_std=self.min_logprob_denoising_std)
        if self.min_logprob_denoising_std <= 0:
            raise ValueError("min_logprob_denoising_std must be positive")
        if self.transition_mode == "matched_gaussian":
            limits = jnp.finfo(jnp.float32)
            if not float(limits.tiny) <= self.min_logprob_denoising_std <= float(limits.max):
                raise ValueError("Matched DPPO requires a positive normal float32 noise floor")


@dataclass(frozen=True)
class DPPOConfig(_AgentConfig):
    """Reverse-chain policy optimization with a scalar value and constant clipping."""

    critic_hidden_dims: tuple[int, ...] | None
    critic_activation: str | None
    critic_backbone: NetworkSpec | None = field(default=None, kw_only=True)
    critic_head: NetworkSpec | None = field(default=None, kw_only=True)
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
        _select(self.critic_backbone, self.critic_hidden_dims, self.critic_activation, "critic backbone")
        if not isinstance(self.diffusion, DPPODiffusionConfig):
            raise TypeError("DPPO requires DPPODiffusionConfig")
        super().__post_init__()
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


@dataclass(frozen=True, kw_only=True)
class DecodedDPPOConfig(DPPOConfig):
    """Matched continuous DPPO with one fixed deterministic execution map."""

    decoder: ArgmaxDecoder | OrdinalBins

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.decoder) not in (ArgmaxDecoder, OrdinalBins):
            raise TypeError("Decoded DPPO requires ArgmaxDecoder or OrdinalBins")
        if self.diffusion.transition_mode != "matched_gaussian":
            raise ValueError("Decoded DPPO requires matched_gaussian transitions")
        if self.action_bounds is not None:
            raise ValueError("Decoded DPPO cannot combine a decoder with action_bounds")


@dataclass(frozen=True, kw_only=True)
class _OffPolicyConfig(_AgentConfig):
    critic_hidden_dims: tuple[int, ...] | None
    critic_activation: str | None
    critic_lr: float
    discount: float
    ema: float
    diffusion: OffPolicyDiffusionConfig
    critic_backbone: NetworkSpec | None = None
    critic_head: NetworkSpec | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.diffusion, OffPolicyDiffusionConfig):
            raise TypeError("Expected OffPolicyDiffusionConfig")
        super().__post_init__()
        _select(self.critic_backbone, self.critic_hidden_dims, self.critic_activation, "critic backbone")
        _finite(critic_lr=self.critic_lr, discount=self.discount, ema=self.ema)
        if self.critic_lr <= 0 or not (0 <= self.discount <= 1 and 0 <= self.ema <= 1):
            raise ValueError("Require positive critic_lr and discount and ema in [0,1]")


@dataclass(frozen=True, kw_only=True)
class _ScoreConfig(_OffPolicyConfig):
    num_samples: int
    temp: float

    def __post_init__(self) -> None:
        super().__post_init__()
        _count("num_samples", self.num_samples)
        _finite(temp=self.temp)
        if self.temp <= 0:
            raise ValueError("temp must be positive")


@dataclass(frozen=True, kw_only=True)
class QSMConfig(_ScoreConfig):
    """Twin target Q gradients. exploration_std applies only to behavior draws."""

    exploration_std: float = 0.1

    def __post_init__(self) -> None:
        super().__post_init__()
        _finite(exploration_std=self.exploration_std)
        if self.exploration_std < 0:
            raise ValueError("exploration_std must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class IDEMConfig(QSMConfig):
    """FlowRL's iDEM adaptation with reverse proposals in [-1,1]."""

    num_reverse_samples: int

    def __post_init__(self) -> None:
        super().__post_init__()
        _count("num_reverse_samples", self.num_reverse_samples)
        if (self.diffusion.x_min, self.diffusion.x_max) != (-1, 1):
            raise ValueError("iDEM reverse sampling requires [-1,1] coordinates")


@dataclass(frozen=True, kw_only=True)
class SDACConfig(_ScoreConfig):
    """Soft Q weighting over reverse samples with bounds spanning zero."""

    num_reverse_samples: int
    critic_ensemble_size: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        _count("num_reverse_samples", self.num_reverse_samples, minimum=2)
        _count("critic_ensemble_size", self.critic_ensemble_size)
        if not self.diffusion.x_min <= 0 <= self.diffusion.x_max or self.diffusion.x_min == self.diffusion.x_max:
            raise ValueError("SDAC reverse bounds must span zero with positive width")


@dataclass(frozen=True, kw_only=True)
class QVPOConfig(_OffPolicyConfig):
    """Advantage-weighted training. Negative entropy_coef disables augmentation."""

    num_behavior_samples: int
    num_evaluate_samples: int
    num_train_samples: int
    entropy_coef: float
    reweight: Literal["adv"] = "adv"
    clip_grad_norm: float | None = None
    entropy_num_samples: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        _count("num_behavior_samples", self.num_behavior_samples)
        _count("num_evaluate_samples", self.num_evaluate_samples)
        _count("num_train_samples", self.num_train_samples, minimum=2)
        _count("entropy_num_samples", self.entropy_num_samples)
        _finite(entropy_coef=self.entropy_coef)
        if self.reweight != "adv":
            raise ValueError("Only reweight='adv' is implemented in FlowRL")
        if self.clip_grad_norm is not None:
            _finite(clip_grad_norm=self.clip_grad_norm)
            if self.clip_grad_norm <= 0:
                raise ValueError("clip_grad_norm must be positive or None")


@dataclass(frozen=True, kw_only=True)
class DACERConfig(_OffPolicyConfig):
    """Gaussian twin critics and periodic Gaussian-mixture entropy regulation."""

    alpha_lr: float
    alpha_optimizer: AdamConfig = AdamConfig()
    entropy_num_samples: int
    update_actor_every: int
    update_alpha_every: int
    reward_scale: float
    noise_scaler: float
    critic_ensemble_size: int = 2
    initial_alpha: float = 3.0
    target_entropy: float | None = None
    entropy_components: int = 3
    entropy_seed: int = 42

    def __post_init__(self) -> None:
        super().__post_init__()
        _count("critic_ensemble_size", self.critic_ensemble_size)
        if not isinstance(self.alpha_optimizer, AdamConfig):
            raise TypeError("alpha_optimizer requires AdamConfig")
        if self.critic_ensemble_size != 2:
            raise ValueError("DACER requires two Gaussian critics")
        _count("entropy_components", self.entropy_components)
        _count("entropy_num_samples", self.entropy_num_samples, max(2, self.entropy_components))
        _count("entropy_seed", self.entropy_seed, 0)
        if self.entropy_seed >= 2**32:
            raise ValueError("entropy_seed must fit an unsigned 32-bit integer")
        _count("update_actor_every", self.update_actor_every)
        _count("update_alpha_every", self.update_alpha_every)
        _finite(alpha_lr=self.alpha_lr, initial_alpha=self.initial_alpha,
                reward_scale=self.reward_scale, noise_scaler=self.noise_scaler)
        if min(self.alpha_lr, self.initial_alpha, self.reward_scale) <= 0 or self.noise_scaler < 0:
            raise ValueError("Require positive alpha_lr, initial_alpha, reward_scale and nonnegative noise_scaler")
        if self.target_entropy is not None:
            _finite(target_entropy=self.target_entropy)
        if self.diffusion.x_min >= self.diffusion.x_max:
            raise ValueError("DACER clips sampled actions and requires x_min < x_max")
