"""Phase 5 host settings and explicit action coordinates."""

from dataclasses import replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from diffusion_rl import ActionBounds, AdamConfig, DPMDAgent, DPPOAgent


def test_action_coordinates(dppo_config):
    bounds = ActionBounds((-3., 2.), (1., 14.))
    z = jnp.array([[[-1., 1.], [0., -.5]]])
    x = bounds.denormalize(z)
    np.testing.assert_array_equal(x, [[[-3., 14.], [-1., 5.]]])
    np.testing.assert_array_equal(bounds.normalize(x), z)
    np.testing.assert_array_equal(bounds.normalize(jnp.array([-9., 18.]), clip=True), [-1., 1.])
    np.testing.assert_array_equal(bounds.denormalize(jnp.array([2., -2.]), clip=True), [1., 2.])
    for method in (bounds.normalize, bounds.denormalize):
        with pytest.raises(ValueError, match="outside"):
            method(jnp.array([30., -30.]))
        with pytest.raises(ValueError, match="finite"):
            method(jnp.array([jnp.inf, 0.]), clip=True)
        with pytest.raises(ValueError, match="dimension"):
            method(jnp.zeros((3, 1)))
        with pytest.raises(TypeError, match="float32"):
            method(jnp.array([0, 0]))
    diffusion = replace(dppo_config.diffusion, transition_mode="matched_gaussian")
    cfg = replace(dppo_config, diffusion=diffusion)
    plain = DPPOAgent(4, 2, cfg, 7)
    mapped = DPPOAgent(4, 2, replace(cfg, action_bounds=bounds), 7)
    obs = jnp.ones((4, 4))
    expected = plain.sample_actions(obs)
    actual = mapped.sample_actions(obs)
    bounds.denormalize(actual[0], clip=True)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


@pytest.mark.parametrize("low,high", [
    ((), ()), ((1.,), (2., 3.)), ((1.,), (1.,)), ((2.,), (1.,)), ((1.,), (1. + 1e-9,)),
    ((-1.,), (np.inf,)), ((-3e38,), (3e38,)), ((False,), (True,)),
])
def test_invalid_bounds(low, high):
    with pytest.raises(ValueError):
        ActionBounds(low, high)


def test_static_options(dpmd_config):
    class Unhashable(nn.Module):
        widths: list[int]

    with pytest.raises(TypeError, match="hashable static"):
        diff = replace(dpmd_config.diffusion, conditioner=Unhashable([3]))
        DPMDAgent(4, 1, replace(dpmd_config, diffusion=diff), seed=7)
    cfg = replace(dpmd_config, action_bounds=ActionBounds((-2.,), (2.,)))
    with pytest.raises(ValueError, match="act_dim"):
        DPMDAgent(4, 2, cfg, seed=7)
    with pytest.raises(ValueError, match="coordinates"):
        replace(cfg, diffusion=replace(cfg.diffusion, x_min=-2.))
    with pytest.raises(ValueError, match="seed"):
        DPMDAgent(4, 1, cfg, seed=True)
    agent = DPMDAgent(4, 1, cfg, seed=7)
    key = agent.rng
    with pytest.raises(TypeError, match="static bool"):
        agent.sample_actions(jnp.ones((2, 4)), deterministic=jnp.array(True))
    np.testing.assert_array_equal(agent.rng, key)


@pytest.mark.parametrize("bad", [
    dict(b1=1.), dict(b2=-.1), dict(eps=0.), dict(eps_root=-1.), dict(b1=np.nan),
    dict(lr_decay_begin=1), dict(lr_decay_steps=1.5, end_lr=.001), dict(lr_decay_steps=1, end_lr=-1.),
])
def test_invalid_optimizer(bad):
    with pytest.raises(ValueError):
        AdamConfig(**bad)


def test_adam_schedules(dpmd_config):
    decay = dict(end_lr=.0002, lr_decay_steps=2, lr_decay_begin=1)
    adam = AdamConfig(b1=.6, b2=.7, eps=.01, eps_root=.002)
    diff = replace(dpmd_config.diffusion, **decay)
    scheduled = replace(adam, **decay)
    with pytest.raises(ValueError, match="only once"):
        replace(dpmd_config, actor_optimizer=scheduled, diffusion=diff)
    with pytest.raises(TypeError, match="AdamConfig"):
        replace(dpmd_config, critic_optimizer="adam")
    # Compare both schedule entry points to Optax through and beyond the decay.
    txs = [optax.adam(optax.linear_schedule(.001, .0002, 2, 1), b1=.6, b2=.7, eps=.01, eps_root=.002),
           scheduled._build(.001), adam._build(.001, legacy=diff)]
    states = [tx.init(jnp.ones(2)) for tx in txs]
    for i in range(5):
        updates = []
        for j, tx in enumerate(txs):
            update, states[j] = tx.update(jnp.array([i + .5, 1. - i]), states[j])
            updates.append(update)
        np.testing.assert_array_equal(updates[0], updates[1])
        np.testing.assert_array_equal(updates[0], updates[2])
