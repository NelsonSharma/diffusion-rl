"""Check both predictors through off-policy particles and on-policy chains."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import DPMDAgent, DPPOAgent, RolloutBatch
from diffusion_rl.networks import Network, Transformer, UNet1D


@pytest.fixture(params=[UNet1D(channels=(4, 8)), Transformer(depth=1, model_dim=8, num_heads=2, ffn_dim=12)])
def predictor(request):
    return request.param


def diffusion(cfg, predictor, **options):
    return replace(cfg.diffusion, hidden_dims=None, activation=None, predictor=predictor, t_max=.65,
                   conditioner=Network("mlp", (6,), "elu"), **options)


def check_update(agent, batch):
    before = agent.actor.params["noise_predictor"]
    metrics = agent.train_step(batch, step=0)
    assert all(np.isfinite(value).all() for value in metrics.values())
    after = agent.actor.params["noise_predictor"]
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(after))
    assert any(not np.array_equal(x, y) for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after),
                                                        strict=True))


def test_particle_update_and_checkpoint(predictor, dpmd_config, batch, tmp_path):
    diff = diffusion(dpmd_config, replace(predictor, dropout=.15))
    cfg = replace(dpmd_config, diffusion=diff)
    agent = DPMDAgent(4, 2, cfg, seed=3)
    check_update(agent, batch)
    jax.tree.map(np.testing.assert_array_equal, agent.actor.params, agent.actor_target.params)
    path = tmp_path / "actor.ckpt"
    agent.save_checkpoint(path)
    restored = DPMDAgent.load_checkpoint(path)
    assert restored.cfg == cfg
    expected, _ = agent.sample_actions(batch.obs)
    actual, _ = restored.sample_actions(batch.obs)
    assert actual.shape == batch.action.shape
    np.testing.assert_array_equal(expected, actual)


def test_matched_chain_and_update(predictor, dppo_config, batch):
    diff = diffusion(dppo_config, predictor, transition_mode="matched_gaussian")
    cfg = replace(dppo_config, diffusion=diff, num_minibatches=1)
    agent = DPPOAgent(4, 2, cfg, seed=4)
    actions, info = agent.sample_actions(batch.obs)
    chain = info["action_chains"]
    np.testing.assert_array_equal(actions, chain[:, -1])
    ts, bars, alphas, betas = agent.actor.coefficients()
    for k, i in enumerate(range(diff.steps, 0, -1)):
        x = chain[:, k]
        eps = agent.actor(x, jnp.full((x.shape[0], 1), ts[i]), batch.obs)
        mean, std = agent.actor.reverse_stats(x, eps, i, bars, alphas, betas)
        logp = jax.scipy.stats.norm.logpdf(chain[:, k + 1], mean, std).sum(-1)
        np.testing.assert_allclose(info["behavior_scores"][:, k], logp, atol=2e-5, rtol=2e-5)

    rollout = RolloutBatch(
        obs=batch.obs[None], actions=actions[None], next_obs=batch.next_obs[None],
        rewards=batch.reward[None], terminated=batch.terminal[None], truncated=jnp.zeros_like(batch.terminal[None]),
        extras={name: values[None] for name, values in info.items()},
    )
    check_update(agent, rollout)
