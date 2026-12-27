# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

from functools import partial
from importlib.util import find_spec

import jax
import jax.numpy as jnp

from ._diffusion import ContinuousDDPM
from ._model import Model, ema_update
from ._off_policy import OnlineAgent
from ._networks import TunableCoefficient
from .config import DACERConfig
from .types import Batch, Capabilities, Metric, Param, PRNGKey


def _select_target(means: jax.Array, samples: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Reproduce the pin's batch-dependent sample selection. See ALGORITHMS.md."""
    minimum = means.min(axis=0)
    # JAX clamps index 1 to row zero for B=1 in the pin (so the second draw wins).
    row = min(1, minimum.shape[0] - 1)
    return minimum, jnp.where(minimum[0] < minimum[row], samples[0], samples[1])


def _estimate_entropy(actions, *, components: int, seed: int):
    """Host-only mixture weight entropy plus weighted Gaussian entropies."""
    import numpy as np
    from sklearn.mixture import GaussianMixture
    total_entropy = []
    for action in actions:
        gmm = GaussianMixture(n_components=components, covariance_type='full', random_state=seed)
        gmm.fit(action)
        weights = gmm.weights_
        entropies = []
        for i in range(gmm.n_components):
            cov_matrix = gmm.covariances_[i]
            d = cov_matrix.shape[0]
            entropy = 0.5 * d * (1 + np.log(2 * np.pi)) + 0.5 * np.linalg.slogdet(cov_matrix)[1]
            entropies.append(entropy)
        entropy = -np.sum(weights * np.log(weights)) + np.sum(weights * np.array(entropies))
        total_entropy.append(entropy)
    final_entropy = sum(total_entropy) / len(total_entropy)
    return np.float32(final_entropy)


@partial(jax.jit, static_argnames=("deterministic", "num_samples", "noise_scaler"))
def jit_sample_actions(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    log_alpha: Model,
    obs: jnp.ndarray,
    deterministic: bool,
    num_samples: int,
    noise_scaler: float,
) -> tuple[PRNGKey, jnp.ndarray]:
    rng, xT_rng, noise_rng = jax.random.split(rng, 3)

    # sample
    obs_repeat = obs[..., jnp.newaxis, :].repeat(num_samples, axis=-2)
    xT = jax.random.normal(xT_rng, (*obs_repeat.shape[:-1], actor.x_dim))
    rng, actions, _ = actor.sample(rng, xT, obs_repeat)
    if num_samples == 1:
        actions = actions[:, 0]
    if not deterministic:
        actions = actions + jax.random.normal(noise_rng, actions.shape) * jnp.exp(log_alpha()) * noise_scaler
    return rng, actions.clip(actor.x_min, actor.x_max)


@partial(jax.jit, static_argnames=("discount", "ema", "reward_scale", "update_actor", "noise_scaler"))
def jit_update_dacer(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    critic: Model,
    critic_target: Model,
    log_alpha: Model,
    running_mean_q_std: jnp.ndarray,
    batch: Batch,
    discount: float,
    ema: float,
    reward_scale: float,
    update_actor: bool,
    noise_scaler: float,
) -> tuple[PRNGKey, ContinuousDDPM, Model, Model, jnp.ndarray, Metric]:
    reward = batch.reward * reward_scale

    def q_evaluate(rng: PRNGKey, model: Model, obs: jnp.ndarray, action: jnp.ndarray):
        rng, evaluate_rng = jax.random.split(rng)
        mean, std = model(obs, action)
        z = jax.random.normal(evaluate_rng, mean.shape)
        z = jnp.clip(z, -3.0, 3.0)
        q_value = mean + std * z
        return rng, mean, std, q_value

    rng, next_action = jit_sample_actions(
        rng,
        actor,
        log_alpha,
        batch.next_obs,
        deterministic=False,
        num_samples=1,
        noise_scaler=noise_scaler,
    )
    rng, q_mean_target, _, q_target = q_evaluate(
        rng,
        critic_target,
        batch.next_obs,
        next_action,
    )
    q_mean_target, q_target = _select_target(q_mean_target, q_target)
    q_mean_target = reward + discount * (1 - batch.terminal) * q_mean_target
    q_target = reward + discount * (1 - batch.terminal) * q_target

    def critic_loss_fn(critic_params: Param, dropout_rng: PRNGKey) -> tuple[jnp.ndarray, Metric]:
        both_q_mean, both_q_std = critic.apply(
            {"params": critic_params},
            batch.obs,
            batch.action,
            training=True,
            rngs={"dropout": dropout_rng},
        )

        def huber_loss(pred: jnp.ndarray, target: jnp.ndarray, delta: float) -> jnp.ndarray:
            error = pred - target
            return jnp.where(
                jnp.abs(error) <= delta,
                0.5 * jnp.square(error),
                delta * (jnp.abs(error) - 0.5 * delta)
            )

        def loss_fn(q_mean: jnp.ndarray, q_std: jnp.ndarray) -> jnp.ndarray:
            q_target_bounded = jax.lax.stop_gradient(
                q_mean + jnp.clip(q_target - q_mean, -3.0 * running_mean_q_std, 3.0 * running_mean_q_std)
            )
            q_std_detach = jax.lax.stop_gradient(jnp.maximum(q_std, 1e-6))
            bias = 0.1
            ratio = jnp.square(running_mean_q_std) / (jnp.square(q_std_detach) + bias)
            ratio = jax.lax.clamp(0.1, ratio, 10.0)
            huber_term = huber_loss(q_mean, q_mean_target, delta=50)
            std_huber_term = huber_loss(jax.lax.stop_gradient(q_mean), q_target_bounded, delta=50)
            std_term = q_std * (jnp.square(q_std_detach) - std_huber_term) / (q_std_detach + bias)
            q_loss = jnp.mean(ratio * (huber_term + std_term))
            return q_loss

        both_q_loss = jax.vmap(
            loss_fn,
            in_axes=(0, 0),
            out_axes=0,
        )(both_q_mean, both_q_std)

        return both_q_loss.sum(axis=0), {
            "loss/critic_loss": both_q_loss.sum(axis=0),
            "misc/q_std": both_q_std.mean(),
            "misc/q_mean": both_q_mean.mean(),
        }

    new_critic, critic_metrics = critic.apply_gradient(critic_loss_fn)
    new_critic_target = ema_update(new_critic, critic_target, ema)
    new_running_mean_q_std = ema * critic_metrics["misc/q_std"] + (1-ema) * running_mean_q_std

    # update actor
    def actor_loss_fn(actor_params: Param, dropout_rng: PRNGKey) -> tuple[jnp.ndarray, Metric]:
        _, rng1, rng2 = jax.random.split(dropout_rng, 3)
        new_xT = jax.random.normal(rng1, batch.action.shape)
        # Differentiate through every denoising step using the pre-update critic.
        policy = actor.replace(state=actor.state.replace(params=actor_params))
        _, new_action, _ = policy.sample(rng2, new_xT, batch.obs, training=True)
        new_q_mean, _ = critic(batch.obs, new_action)
        actor_loss = - new_q_mean.min(axis=0).mean()
        return actor_loss, {
            "loss/actor_loss": actor_loss,
            "misc/next_action_l1": jnp.abs(new_action).mean(),
        }

    if update_actor:
        new_actor, actor_metrics = actor.apply_gradient(actor_loss_fn)
    else:
        new_actor, actor_metrics = actor, {}

    return rng, new_actor, new_critic, new_critic_target, new_running_mean_q_std, {
        **critic_metrics,
        **actor_metrics,
        "misc/running_mean_q_std": new_running_mean_q_std,
    }


@partial(jax.jit, static_argnames=("entropy_num_samples", "target_entropy", "noise_scaler", "components", "seed"))
def jit_update_alpha(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    log_alpha: Model,
    batch: Batch,
    entropy_num_samples: int,
    target_entropy: float,
    noise_scaler: float,
    components: int,
    seed: int,
) -> tuple[PRNGKey, Model, Metric]:
    rng, action_samples = jit_sample_actions(
        rng,
        actor,
        log_alpha,
        batch.obs,
        deterministic=False,
        num_samples=entropy_num_samples,
        noise_scaler=noise_scaler,
    )

    def alpha_loss_fn(log_alpha_params: Param, dropout_rng: PRNGKey) -> tuple[jnp.ndarray, Metric]:
        log_alpha_value = log_alpha.apply(
            {"params": log_alpha_params},
        )
        loss = log_alpha_value * (entropy - target_entropy).mean()
        return loss, {
            "loss/alpha_loss": loss,
            "misc/entropy": entropy,
            "misc/alpha": jnp.exp(log_alpha_value),
        }

    estimate = partial(_estimate_entropy, components=components, seed=seed)
    entropy = jax.pure_callback(estimate, jax.ShapeDtypeStruct((), jnp.float32), action_samples)
    new_log_alpha, metrics = log_alpha.apply_gradient(alpha_loss_fn)

    return rng, new_log_alpha, metrics


class DACERAgent(OnlineAgent):
    """Distributional actor-critic with entropy-regulated exploration."""

    name = "DACERAgent"
    _state_fields = OnlineAgent._state_fields + ("log_alpha", "running_mean_q_std")
    capabilities = Capabilities(Batch, "twin_gaussian_q")

    def __init__(self, obs_dim: int, act_dim: int, cfg: DACERConfig, seed: int):
        if not isinstance(cfg, DACERConfig):
            raise TypeError("DACERAgent requires DACERConfig")
        if find_spec("sklearn") is None:
            raise ImportError("Install diffusion-rl[dacer] for Gaussian mixture entropy estimation")
        super().__init__(obs_dim, act_dim, cfg, seed)
        self.rng, actor_rng, critic_rng, alpha_rng = jax.random.split(self.rng, 4)
        self._init_models(actor_rng, critic_rng, gaussian=True, ensemble_size=cfg.critic_ensemble_size)
        self.log_alpha = Model.create(
            TunableCoefficient(init_value=jnp.log(cfg.initial_alpha)), alpha_rng, (),
            optimizer=cfg.alpha_optimizer._build(cfg.alpha_lr),
        )
        self.running_mean_q_std = jnp.array(1.0, dtype=jnp.float32)
        self.target_entropy = -0.9 * act_dim if cfg.target_entropy is None else cfg.target_entropy

    def train_step(self, batch: Batch, step: int) -> Metric:
        """Update critics every call. Actor and alpha periods start at internal index zero."""
        self.validate_batch(batch)
        rng, actor, critic, target, running_std, metrics = jit_update_dacer(
            self.rng,
            self.actor,
            self.critic,
            self.critic_target,
            self.log_alpha,
            self.running_mean_q_std,
            batch,
            self.cfg.discount,
            self.cfg.ema,
            self.cfg.reward_scale,
            self._n_training_steps % self.cfg.update_actor_every == 0,
            self.cfg.noise_scaler,
        )
        if self._n_training_steps % self.cfg.update_alpha_every == 0:
            rng, self.log_alpha, alpha_metrics = jit_update_alpha(
                rng,
                actor,
                self.log_alpha,
                batch,
                self.cfg.entropy_num_samples,
                self.target_entropy,
                self.cfg.noise_scaler,
                self.cfg.entropy_components,
                self.cfg.entropy_seed,
            )
            metrics.update(alpha_metrics)
        self.rng, self.actor, self.critic = rng, actor, critic
        self.critic_target, self.running_mean_q_std = target, running_std
        self._n_training_steps += 1
        return metrics

    def sample_actions(
        self,
        obs: jnp.ndarray,
        deterministic: bool = True,
    ) -> tuple[jnp.ndarray, Metric]:
        """Draw clipped [B,A] from float32 [B,O], advancing RNG. False adds exploration."""
        self._check_sample(obs, deterministic)
        self.rng, action = jit_sample_actions(
            self.rng,
            self.actor,
            self.log_alpha,
            obs,
            deterministic=deterministic,
            num_samples=1,
            noise_scaler=self.cfg.noise_scaler,
        )
        return action, {}
