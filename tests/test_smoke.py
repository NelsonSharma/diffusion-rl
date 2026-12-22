"""Synthetic CPU exercises of the installed agents, with no collection loop."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import (
    Batch, DPMDAgent, DPMDConfig, DPMDDiffusionConfig,
    DPPOAgent, DPPOConfig, DPPODiffusionConfig, RolloutBatch,
)


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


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


def test_dpmd_single_candidate_preserves_vector():
    cfg = replace(dpmd_config(), num_samples=1)
    obs = jnp.ones((3, 4))
    selected, _ = DPMDAgent(4, 2, cfg, seed=7).sample_actions(obs)
    single, _ = DPMDAgent(4, 2, cfg, seed=7).sample_actions(obs, deterministic=False)
    assert selected.shape == (3, 2)
    np.testing.assert_allclose(selected, single, atol=1e-6)


def test_dpmd_cpu():
    agent = DPMDAgent(4, 2, dpmd_config(), seed=0)
    obs = jnp.ones((3, 4))
    action, info = agent.sample_actions(obs)
    assert action.shape == (3, 2) and action.dtype == jnp.float32
    assert np.isfinite(action).all() and info == {}
    batch = Batch(obs, action, jnp.ones((3, 1)), jnp.zeros((3, 1)), obs + 1)
    with pytest.raises(ValueError, match="reward"):
        agent.train_step(replace(batch, reward=batch.reward[:, 0]), step=0)
    metrics = agent.train_step(batch, step=0)
    assert {"loss/critic_loss", "loss/actor_loss", "loss/temp_loss"} <= metrics.keys()
    assert np.isfinite(list(metrics.values())).all()


def test_dppo_cpu():
    agent = DPPOAgent(4, 2, dppo_config(), seed=0)
    obs = jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4) / 16
    action, info = agent.sample_actions(obs.reshape(4, 4))
    assert action.shape == (4, 2) and action.dtype == jnp.float32
    assert info["log_prob"].shape == (4, 1)
    assert info["action_chains"].shape == (4, 3, 2)
    np.testing.assert_array_equal(info["action_chains"][:, -1], action)
    rollout = RolloutBatch(
        obs=obs, actions=action.reshape(2, 2, 2), next_obs=obs + 1,
        rewards=jnp.ones((2, 2, 1)), truncated=jnp.zeros((2, 2, 1)),
        terminated=jnp.zeros((2, 2, 1)),
        extras={"action_chains": info["action_chains"].reshape(2, 2, 3, 2)},
    )
    metrics = agent.train_step(rollout, step=0)
    assert {"loss/policy_loss", "loss/value_loss"} <= metrics.keys()
    assert np.isfinite(list(metrics.values())).all()


def test_config_rejects_invalid_diffusion():
    with pytest.raises(ValueError, match="steps"):
        replace(dpmd_config().diffusion, steps=0)
    with pytest.raises(ValueError, match="noise_schedule"):
        replace(dppo_config().diffusion, noise_schedule="unknown")
