"""Small CPU replays of the audited FlowRL source. See UPSTREAM.md."""

from copy import copy
from dataclasses import replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import (
    DACERAgent, DACERConfig, DPMDAgent, IDEMAgent, IDEMConfig,
    QSMAgent, QSMConfig, QVPOAgent, QVPOConfig, SDACAgent, SDACConfig,
)
from diffusion_rl._off_policy import reverse_samples
from diffusion_rl.dacer import _estimate_entropy, _select_target
from diffusion_rl.networks import Network
from diffusion_rl.qvpo import _best_advantage
from online_inputs import config


def check_ema(new, old, target, rate):
    for x, y, z in zip(jax.tree.leaves(new), jax.tree.leaves(old), jax.tree.leaves(target), strict=True):
        np.testing.assert_allclose(z, x * rate + y * (1 - rate), atol=2e-7)


@pytest.mark.parametrize("agent_type,cfg_type,actor_losses,critic_losses", [
    (QSMAgent, QSMConfig, [1.2409861, .47873488], [.81242305, 1.2042403]),
    (IDEMAgent, IDEMConfig, [3.5848095, 9.645294], [.81242305, .91385007]),
    (SDACAgent, SDACConfig, [.29905492, .19202986], [.61369592, 1.312837]),
    (QVPOAgent, QVPOConfig, [.07437949, .08185711], [.72280085, 1.0021248]),
    # FlowRL with the lower-mean sample selected before reducing the twin axis.
    (DACERAgent, DACERConfig, [.20244089, None], [-.53093672, 1.52398884]),
])
def test_source_replay(batch, agent_type, cfg_type, actor_losses, critic_losses):
    agent = agent_type(4, 2, config(cfg_type), seed=0)
    reward = np.array(batch.reward)
    action, info = agent.sample_actions(batch.obs)
    assert action.shape == (4, 2) and action.dtype == jnp.float32 and not info
    expected = [-1., -1.] if agent_type is DACERAgent else [-1.0000502, .9999895]
    np.testing.assert_allclose(action[0], expected, atol=2e-6)
    with pytest.raises(ValueError, match="binary"):
        agent.train_step(replace(batch, terminal=batch.terminal + .5), step=7)
    assert agent._n_training_steps == 0
    for i in range(2):
        target = agent.critic_target.params
        actor = agent.actor
        if agent_type is QVPOAgent:
            ref = agent.actor_target.params
        metrics = agent.train_step(batch, step=7)
        assert all(v.shape == () and np.isfinite(v) for v in metrics.values())
        assert all(np.isfinite(v).all() for v in jax.tree.leaves((agent.actor, agent.critic)))
        np.testing.assert_array_equal(batch.reward, reward)
        assert int(agent.critic.state.step) == agent._n_training_steps == i + 1
        check_ema(agent.critic.params, target, agent.critic_target.params, agent.cfg.ema)
        np.testing.assert_allclose(metrics["loss/critic_loss"], critic_losses[i], rtol=2e-5)
        if actor_losses[i] is not None:
            np.testing.assert_allclose(metrics["loss/actor_loss"], actor_losses[i], rtol=2e-5)
            assert agent.actor.state.step == actor.state.step + 1
        else:
            assert "loss/actor_loss" not in metrics
            jax.tree.map(np.testing.assert_array_equal, actor, agent.actor)
        if agent_type is QVPOAgent:
            check_ema(agent.actor.params, ref, agent.actor_target.params, agent.cfg.ema)
            assert float(agent.running_q_mean[0]) != 1 and float(agent.running_q_std[0]) != 1
        if agent_type in (IDEMAgent, SDACAgent):
            np.testing.assert_allclose(metrics["misc/weights"], .25, atol=1e-7)
        if agent_type is DACERAgent:
            assert agent.log_alpha.state.step == 1
            if i == 0:
                np.testing.assert_allclose(metrics["misc/entropy"], .72598827, atol=2e-5)
                np.testing.assert_allclose(metrics["loss/alpha_loss"], 2.7750816, atol=3e-5)
                np.testing.assert_allclose(agent.running_mean_q_std, .9 + .1 * metrics["misc/q_std"])
            else:
                assert "loss/alpha_loss" not in metrics
    if agent_type is DACERAgent:
        for expected in [(2, 1), (2, 2)]:
            metrics = agent.train_step(batch, step=0)
            assert (agent.actor.state.step, agent.log_alpha.state.step) == expected
            assert np.isfinite(list(metrics.values())).all()


def test_qvpo_flowrl_behavior_count_and_entropy_switch(batch):
    """The backup count does not affect collection. Zero still adds training rows."""
    def draw_and_update(count, coef):
        cfg = config(QVPOConfig, num_behavior_samples=count, entropy_coef=coef)
        agent = QVPOAgent(4, 2, cfg, seed=0)
        actions, _ = agent.sample_actions(batch.obs, deterministic=False)
        metrics = agent.train_step(batch, step=0)
        return actions, metrics, agent.rng

    actions, one, key = draw_and_update(1, 0.)
    more_actions, five, more_key = draw_and_update(5, 0.)
    np.testing.assert_array_equal(actions, more_actions)
    np.testing.assert_array_equal(key, more_key)
    np.testing.assert_allclose(one["loss/actor_loss"], five["loss/actor_loss"], rtol=2e-5)
    np.testing.assert_allclose([one["loss/critic_loss"], five["loss/critic_loss"]],
                               [.81242305, 1.0749766], rtol=2e-5)
    _, disabled, disabled_key = draw_and_update(1, -1.)
    np.testing.assert_allclose([one["loss/actor_loss"], disabled["loss/actor_loss"]],
                               [.066265434, .4949781], rtol=2e-5)
    assert not np.array_equal(key, disabled_key)


def test_advantage_selection_and_single_candidate(batch):
    q = jnp.array([[2., 5., -1.], [0., -2., -1.]])
    actions = jnp.arange(12).reshape(2, 3, 2)
    best, action, weight = _best_advantage(q, actions)
    np.testing.assert_array_equal(best, [[5.], [0.]])
    np.testing.assert_array_equal(action, [[2, 3], [6, 7]])
    np.testing.assert_array_equal(weight, [[3.], [1.]])
    cfg = config(QVPOConfig, num_evaluate_samples=1)
    ranked, _ = QVPOAgent(4, 2, cfg, 3).sample_actions(batch.obs)
    single, _ = QVPOAgent(4, 2, cfg, 3).sample_actions(batch.obs, deterministic=False)
    assert ranked.shape == single.shape == (4, 2)
    np.testing.assert_allclose(ranked, single, atol=2e-6)


@pytest.mark.parametrize("agent_cls", [DPMDAgent, SDACAgent])
def test_two_candidates_keep_actor_sensitive_to_q(agent_cls, dpmd_config, batch):
    cfg = (replace(dpmd_config, num_particles=2) if agent_cls is DPMDAgent
           else config(SDACConfig, num_reverse_samples=2))
    agent = agent_cls(4, 2, cfg, seed=0)
    # Hold particles, noise and actor fixed while zeroing only the online critic.
    control = copy(agent)
    critic = agent.critic
    control.critic = critic.replace(state=critic.state.replace(params=jax.tree.map(jnp.zeros_like, critic.params)))
    agent.train_step(batch, step=0)
    control.train_step(batch, step=0)
    assert any(not np.array_equal(x, y) for x, y in zip(
        jax.tree.leaves(agent.actor.state.opt_state), jax.tree.leaves(control.actor.state.opt_state),
        strict=True,
    ))


def test_reverse_bounds_and_noise_sign(batch):
    cfg = config(SDACConfig)
    diff = replace(cfg.diffusion, x_min=-.4, x_max=1.2)
    agent = SDACAgent(4, 2, replace(cfg, diffusion=diff), seed=2)
    _, at, _, signal, sigma, reverse, proposal = reverse_samples(agent.rng, agent.actor, batch.action, 8)
    assert proposal.shape == (8, 4, 2)
    assert np.isfinite(proposal).all() and proposal.min() >= -.40001 and proposal.max() <= 1.20001
    np.testing.assert_allclose(proposal * signal - reverse * sigma,
                               np.broadcast_to(at, proposal.shape), atol=1e-6)
    assert agent.critic(batch.obs, batch.action).shape == (3, 4, 1)


def test_gaussian_head_and_mixture(batch):
    cfg = config(DACERConfig, critic_head=Network("mlp", (4,), "silu"), target_entropy=-.5)
    agent = DACERAgent(4, 2, cfg, 0)
    mean, std = agent.critic(batch.obs, batch.action)
    assert mean.shape == std.shape == (2, 4, 1) and np.all(std > 0)
    assert agent.target_entropy == -.5
    grad = jax.grad(lambda a: agent.critic(batch.obs, a)[0].sum())(batch.action)
    assert np.isfinite(grad).all() and np.any(grad)
    samples = np.array([[[-1.], [1.], [-1.], [1.]]], dtype=np.float32)
    h = _estimate_entropy(samples, components=1, seed=42)
    np.testing.assert_allclose(h, .5 * np.log(2 * np.pi * np.e * (1 + 1e-6)), atol=1e-6)
    with pytest.raises(ValueError, match="Gaussian critic head"):
        DACERAgent(4, 2, replace(cfg, critic_head=lambda: Network("mlp", (5,), "relu").build(1)), 0)


@pytest.mark.parametrize("cls,changes", [
    (QSMConfig, {"temp": 0.}), (QSMConfig, {"exploration_std": -.1}),
    (IDEMConfig, {"num_reverse_samples": 0}), (SDACConfig, {"num_reverse_samples": 1}),
    (SDACConfig, {"critic_ensemble_size": 0}),
    (SDACConfig, {"num_samples": 1.5}), (QVPOConfig, {"num_train_samples": 1}),
    (QVPOConfig, {"clip_grad_norm": 0.}), (QVPOConfig, {"reweight": "exp"}),
    (DACERConfig, {"critic_ensemble_size": 3}), (DACERConfig, {"entropy_num_samples": 2}),
    (DACERConfig, {"initial_alpha": 0.}), (DACERConfig, {"target_entropy": float("nan")}),
    (DACERConfig, {"update_alpha_every": 0}), (DACERConfig, {"update_actor_every": False}),
])
def test_invalid_settings(cls, changes):
    with pytest.raises(ValueError):
        config(cls, **changes)


def test_role_and_domain_guards():
    with pytest.raises(TypeError, match="QSMConfig"):
        QSMAgent(3, 2, config(IDEMConfig), 1)
    with pytest.raises(TypeError, match="IDEMConfig"):
        IDEMAgent(3, 2, config(QSMConfig), 1)
    with pytest.raises(ValueError, match="critic"):
        DACERAgent.capabilities.check(critic="twin_scalar_q")
    for cls in (SDACConfig, IDEMConfig):
        with pytest.raises(ValueError):
            config(cls, diffusion=replace(config(cls).diffusion, x_min=.1))


class LinearQ(nn.Module):
    """Known action gradient for checking the score targets independently."""

    @nn.compact
    def __call__(self, x, *, training):
        bias = self.param("bias", nn.initializers.zeros, (1,))
        return x[..., -2:-1] - 2 * x[..., -1:] + bias


@pytest.mark.parametrize("agent_cls,cfg_cls", [(QSMAgent, QSMConfig), (IDEMAgent, IDEMConfig)])
def test_linear_critic_score_targets(agent_cls, cfg_cls, batch):
    cfg = config(cfg_cls, critic_hidden_dims=(), critic_head=LinearQ())
    agent = agent_cls(4, 2, cfg, 37)
    key = agent.rng
    if cfg_cls is IDEMConfig:
        key = jax.random.split(key, 3)[0]
    _, noisy, t, _ = agent.actor.add_noise(key, batch.action)
    signal, sigma = agent.actor.noise_schedule_func(t)
    # The weighted mean of identical gradients is independent of reverse samples.
    expected = -sigma * jnp.array([1., -2.]) / cfg.temp / (1.5 + 1e-6)
    if cfg_cls is IDEMConfig:
        expected = expected / signal
    predicted = agent.actor(noisy, t, batch.obs)
    _, _, metrics = agent._actor_step(batch)
    np.testing.assert_allclose(metrics["misc/eps_estimation_l1"], jnp.abs(expected).mean(), rtol=1e-5)
    np.testing.assert_allclose(metrics["loss/actor_loss"], jnp.mean((predicted - expected)**2), rtol=1e-5)


def test_dacer_targets_follow_lower_mean_per_transition():
    means = jnp.array([[[1.], [5.], [3.]], [[4.], [2.], [6.]]])
    samples = jnp.array([[[10.], [11.], [12.]], [[20.], [21.], [22.]]])
    minimum, draw = _select_target(means, samples)
    np.testing.assert_array_equal(minimum[:, 0], [1., 2., 3.])
    np.testing.assert_array_equal(draw[:, 0], [10., 21., 12.])
    order = jnp.array([1, 0, 2])
    shuffled = _select_target(means[:, order], samples[:, order])
    np.testing.assert_array_equal(shuffled[0], minimum[order])
    np.testing.assert_array_equal(shuffled[1], draw[order])
    _, singleton = _select_target(means[:, :1], samples[:, :1])
    np.testing.assert_array_equal(singleton, samples[0, :1])
    _, ties = _select_target(jnp.ones_like(means), samples)
    np.testing.assert_array_equal(ties, samples[1])


def test_missing_dacer_extra(monkeypatch):
    monkeypatch.setattr("diffusion_rl.dacer.find_spec", lambda module: None)
    with pytest.raises(ImportError, match="dacer"):
        DACERAgent(4, 2, config(DACERConfig), 0)


@pytest.mark.parametrize("agent_cls,cfg_cls", [(QSMAgent, QSMConfig), (IDEMAgent, IDEMConfig)])
def test_independent_exploration_stream(batch, agent_cls, cfg_cls):
    cfg = config(cfg_cls, num_samples=1, exploration_std=.3)
    reference = agent_cls(4, 2, cfg, 8)
    ranked, _ = reference.sample_actions(batch.obs)
    next_key, noise_key = jax.random.split(reference.rng)
    agent = agent_cls(4, 2, cfg, 8)
    explored, _ = agent.sample_actions(batch.obs, deterministic=False)
    expected = ranked + cfg.exploration_std * jax.random.normal(noise_key, ranked.shape)
    np.testing.assert_array_equal(agent.rng, next_key)
    np.testing.assert_allclose(explored, expected, atol=2e-6)
