"""Phase 3 role injection and external batch contracts."""

from dataclasses import replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import Batch, DPMDAgent, DPPOAgent, RolloutBatch
from diffusion_rl.networks import Network


class Project(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x, *, training):
        return nn.Dense(self.width)(x)


class Fusion(nn.Module):
    @nn.compact
    def __call__(self, x, time, condition, *, training):
        context = nn.Dense(x.shape[-1])(jnp.concatenate([time, condition], axis=-1))
        return jnp.concatenate([x, nn.tanh(context)], axis=-1)


def changed(before, after):
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(after))
    return any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after)))


def test_mixed_dpmd(dpmd_config, parity_inputs):
    diffusion = replace(
        dpmd_config.diffusion, hidden_dims=None, activation=None,
        predictor=Network("residual", (8, 6), "elu", multiplier=2, dropout=.2),
        time_embedding="positional", max_positions=128,
        time_projection=Network("mlp", (7,), "silu"), conditioner=lambda: Project(5),
        fusion=Fusion(),
    )
    cfg = replace(dpmd_config, diffusion=diffusion, critic_hidden_dims=None, critic_activation=None,
                  critic_backbone=Network("simba", (8,), "relu"), critic_head=Project(1))
    agent = DPMDAgent(4, 2, cfg, seed=11)
    obs, reward, terminal = parity_inputs
    action, _ = agent.sample_actions(obs)
    assert action.shape == (4, 2)
    assert agent.critic(obs, action).shape == (2, 4, 1)
    grad = jax.jit(jax.grad(lambda a: agent.critic(obs, a).sum()))(action)
    assert grad.shape == action.shape and np.isfinite(grad).all() and np.any(grad)
    assert not np.array_equal(*agent.critic(obs, action))
    assert "time_embedding" not in agent.actor.params
    assert agent.actor.params["fusion"]["Dense_0"]["kernel"].shape == (12, 2)
    batch = Batch(obs, action, reward, terminal, obs + 1)
    rng = agent.rng
    agent.validate_batch(batch)
    np.testing.assert_array_equal(agent.rng, rng)
    actor, critic = agent.actor.params, agent.critic.params
    metrics = agent.train_step(batch, step=0)
    assert np.isfinite(list(metrics.values())).all()
    for role in ("noise_predictor", "cond_embedding", "fusion", "time_projection"):
        assert changed(actor[role], agent.actor.params[role])
    assert changed(critic, agent.critic.params)
    assert not changed(agent.actor.params, agent.actor_target.params)


def test_custom_dppo(dppo_config, parity_inputs):
    diffusion = replace(
        dppo_config.diffusion, hidden_dims=None, activation=None, predictor=lambda: Project(2),
        conditioner=Network("bronet", (6,), "silu"), time_dim=3, time_embedding=Project(3),
        time_projection=Project(4), transition_mode="matched_gaussian", clip_sampler=False,
        noise_schedule="linear", t_max=.5,
    )
    cfg = replace(dppo_config, diffusion=diffusion, critic_hidden_dims=None, critic_activation=None,
                  critic_backbone=lambda: Project(5), critic_head=Network("mlp", (4,), "elu", dropout=.25),
                  num_minibatches=1)
    agent = DPPOAgent(4, 2, cfg, seed=5)
    obs, rewards, terminal = parity_inputs
    obs = obs.reshape(2, 2, 4)
    assert agent.critic(obs).shape == (2, 2, 1)
    actions, metadata = zip(*(agent.sample_actions(o) for o in obs))
    batch = RolloutBatch(obs, jnp.stack(actions), obs + 1, rewards.reshape(2, 2, 1),
                         jnp.zeros((2, 2, 1)), terminal.reshape(2, 2, 1),
                         jax.tree.map(lambda *xs: jnp.stack(xs), *metadata))
    agent.validate_batch(batch)
    actor, critic = agent.actor.params, agent.critic.params
    metrics = agent.train_step(batch, step=0)
    assert np.isfinite(list(metrics.values())).all()
    np.testing.assert_allclose(metrics["misc/policy_ratio"], 1., atol=2e-5)
    assert changed(actor["noise_predictor"], agent.actor.params["noise_predictor"])
    assert changed(critic["backbone"], agent.critic.params["backbone"])
    assert changed(critic["head"], agent.critic.params["head"])
    with pytest.raises(ValueError, match="Stale"):
        agent.validate_batch(batch)


def test_twin_dropout_training_only(dpmd_config):
    cfg = replace(dpmd_config, critic_hidden_dims=None, critic_activation=None,
                  critic_backbone=Network("mlp", (12,), "silu", dropout=.5))
    agent = DPMDAgent(3, 2, cfg, seed=9)
    obs, act = jnp.ones((8, 3)), jnp.ones((8, 2))

    def predict(seed, training):
        return agent.critic(obs, act, training=training, rngs={"dropout": jax.random.PRNGKey(seed)})

    np.testing.assert_array_equal(predict(1, False), predict(2, False))
    np.testing.assert_array_equal(predict(1, True), predict(1, True))
    assert not np.array_equal(predict(1, True), predict(2, True))


class BadFeatures(nn.Module):
    def __call__(self, x, *, training):
        return x[0]


class BadDtype(nn.Module):
    def __call__(self, x, *, training):
        return x.astype(jnp.int32)


def test_reject_invalid_roles(dppo_config):
    def agent(**options):
        return DPPOAgent(3, 2, replace(dppo_config, **options), seed=0)

    for field, module, error, message in [
        ("predictor", Project(1), ValueError, "epsilon predictor"),
        ("time_embedding", Project(2), ValueError, "time embedding"),
        ("conditioner", BadFeatures(), ValueError, "conditioner"),
        ("time_projection", BadDtype(), TypeError, "float32"),
        ("fusion", lambda: 123, TypeError, "fusion"),
        ("fusion", Network("mlp", (3,), "elu"), TypeError, "fusion"),
    ]:
        opts = dict(hidden_dims=None, activation=None) if field == "predictor" else {}
        with pytest.raises(error, match=message):
            agent(diffusion=replace(dppo_config.diffusion, **opts, **{field: module}))
    with pytest.raises(ValueError, match="scalar critic head"):
        agent(critic_head=Project(2))
    with pytest.raises(ValueError, match="legacy"):
        agent(critic_backbone=Project(6))
    with pytest.raises(ValueError, match="dropout"):
        replace(dppo_config.diffusion, conditioner=Network("mlp", (3,), "elu", dropout=.2))
    with pytest.raises(ValueError, match="positional"):
        replace(dppo_config.diffusion, time_embedding="positional", time_dim=2)
    with pytest.raises(ValueError, match="max_positions"):
        replace(dppo_config.diffusion, max_positions=4)


def test_capabilities_and_batches(dpmd_config, dppo_config):
    assert DPMDAgent.capabilities.batch_type is Batch
    assert DPPOAgent.capabilities.batch_type is RolloutBatch
    DPMDAgent.capabilities.check(critic="twin_scalar_q")
    DPPOAgent.capabilities.check(critic="scalar_v")
    for field, value in [("action_type", "discrete"), ("prediction", "score"),
                         ("solver", "ddim"), ("observation_type", "image"), ("critic", "twin_scalar_q")]:
        with pytest.raises(ValueError, match=field):
            DPPOAgent.capabilities.check(**{field: value})
    x = jnp.ones((2, 1))
    with pytest.raises(TypeError, match="RolloutBatch"):
        DPPOAgent(1, 1, dppo_config, 0).validate_batch(Batch(x, x, x, x, x))
    with pytest.raises(TypeError, match="Expected Batch"):
        DPMDAgent(1, 1, dpmd_config, 0).validate_batch(RolloutBatch(x, x, x, x, x, x))


class Stateful(nn.Module):
    @nn.compact
    def __call__(self, x, *, training):
        return nn.BatchNorm(use_running_average=not training)(x)


def test_never_discard_unhandled_collections(dpmd_config, dppo_config):
    with pytest.raises(ValueError, match="batch_stats"):
        DPPOAgent(3, 2, replace(dppo_config, diffusion=replace(
            dppo_config.diffusion, conditioner=Stateful())), seed=1)
    with pytest.raises(ValueError, match="batch_stats"):
        DPMDAgent(3, 2, replace(dpmd_config, critic_hidden_dims=None, critic_activation=None,
                               critic_backbone=Stateful()), seed=1)
