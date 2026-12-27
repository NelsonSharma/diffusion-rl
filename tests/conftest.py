"""CPU-only synthetic inputs shared by smoke and numerical tests."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from diffusion_rl import Batch, DPMDConfig, DPMDDiffusionConfig, DPPOConfig, DPPODiffusionConfig


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.fixture
def dpmd_config():
    return DPMDConfig(
        critic_hidden_dims=(8,), critic_activation="relu", critic_lr=0.001,
        temp_lr=0.001, discount=0.9, num_samples=2, num_particles=3,
        target_kl=0.5, ema=0.01, old_policy_update_interval=2, additive_noise=0.1,
        diffusion=DPMDDiffusionConfig(
            hidden_dims=(8,), activation="mish", time_dim=4, steps=2,
            clip_sampler=True, x_min=-1.0, x_max=1.0, lr=0.001,
        ),
    )


@pytest.fixture
def dppo_config():
    return DPPOConfig(
        critic_hidden_dims=(8,), critic_activation="elu", critic_lr=0.001,
        actor_lr=0.001, gamma=0.9, gae_lambda=0.95, gamma_denoising=0.99,
        clip_epsilon=0.2, value_loss_coef=1.0, use_clipped_value_loss=True,
        normalize_advantage=True, num_minibatches=2, num_epochs=1, max_grad_norm=1.0,
        diffusion=DPPODiffusionConfig(
            hidden_dims=(8,), activation="mish", time_dim=4, steps=2,
            clip_sampler=True, x_min=-1.0, x_max=1.0, noise_schedule="cosine",
            min_logprob_denoising_std=0.1,
        ),
    )


@pytest.fixture
def parity_inputs():
    obs = jnp.arange(16, dtype=jnp.float32).reshape(4, 4) / 16
    rewards = jnp.array([[1.0], [-0.5], [0.25], [0.75]], dtype=jnp.float32)
    ends = jnp.array([[0.0], [1.0], [0.0], [0.0]], dtype=jnp.float32)
    return obs, rewards, ends


@pytest.fixture
def parity_dppo(dppo_config):
    return replace(dppo_config, num_epochs=2, diffusion=replace(dppo_config.diffusion, steps=4))


@pytest.fixture
def batch(parity_inputs):
    obs, rewards, terminal = parity_inputs
    actions = jnp.array([[.2, -.1], [-.5, .7], [.6, .2], [-.3, -.9]])
    return Batch(obs, actions, rewards, terminal, obs + 1)
