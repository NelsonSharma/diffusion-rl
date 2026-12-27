"""Synthetic contracts for the two optional vector epsilon predictors."""

from dataclasses import replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import DPMDAgent
from diffusion_rl.networks import Network, Transformer, UNet1D, _actor

UNET = UNet1D(channels=(4, 8), groups=2)
ATTENTION = Transformer(depth=1, model_dim=8, num_heads=2, ffn_dim=12)


class Context(nn.Module):
    def __call__(self, x, time, observation, *, training):
        return jnp.concatenate((time, observation, x.mean(-1, keepdims=True)), axis=-1)


@pytest.mark.parametrize("spec", [UNET, ATTENTION])
def test_conditioning_and_independent_examples(dpmd_config, spec):
    cfg = replace(dpmd_config.diffusion, hidden_dims=None, activation=None, predictor=spec,
                  time_embedding="positional", time_projection=Network("mlp", (5,), "elu"),
                  conditioner=Network("mlp", (6,), "silu"), fusion=Context())
    model = _actor(cfg, 5)
    x = jnp.linspace(-1., 1., 30).reshape(2, 3, 5)
    t = jnp.linspace(.1, .8, 6).reshape(2, 3, 1)
    obs = jnp.linspace(.1, 1., 24).reshape(2, 3, 4)
    params = model.init(jax.random.PRNGKey(2), x, t, obs)
    predict = jax.jit(model.apply)
    eps = predict(params, x, t, obs)
    assert eps.shape == x.shape and eps.dtype == jnp.float32
    single = jax.vmap(jax.vmap(model.apply, (None, 0, 0, 0)), (None, 0, 0, 0))
    np.testing.assert_allclose(eps, single(params, x, t, obs), atol=3e-6, rtol=3e-6)
    changed = predict(params, x.at[0, 1].add(10.), t, obs)
    np.testing.assert_array_equal(eps[1], changed[1])
    np.testing.assert_array_equal(eps[0, 0], changed[0, 0])

    def loss(p, a, time, condition):
        return jnp.mean(model.apply(p, a, time, condition) ** 2)

    params_grad, *inputs = jax.jit(jax.grad(loss, (0, 1, 2, 3)))(params, x, t, obs)
    for tree in [params_grad["params"]["noise_predictor"], *inputs]:
        assert all(np.isfinite(g).all() for g in jax.tree.leaves(tree))
        assert any(np.any(g) for g in jax.tree.leaves(tree))


@pytest.mark.parametrize("spec,width", [
    (UNET, 1), (ATTENTION, 1),
    (UNet1D(channels=(4, 6, 8), patch_size=2, blocks_per_level=2, conditioning="add",
            kernel_size=5, activation="elu"), 10),
    (Transformer(depth=2, model_dim=9, num_heads=3, ffn_dim=16, patch_size=2,
                 conditioning="add", position="sinusoidal"), 10),
])
def test_patch_projection_and_dropout(spec, width):
    model = replace(spec, dropout=.35).build()
    x = jnp.ones((6, width))
    context = jnp.arange(24, dtype=jnp.float32).reshape(6, 4) / 24
    variables = model.init(jax.random.PRNGKey(1), x, context)
    result = model.apply(variables, x, context)
    assert result.shape == x.shape and np.isfinite(result).all()
    np.testing.assert_array_equal(result, model.apply(variables, x, context))

    def train(seed):
        return model.apply(variables, x, context, training=True, rngs={"dropout": jax.random.PRNGKey(seed)})

    np.testing.assert_array_equal(train(3), train(3))
    assert not np.array_equal(train(3), train(4))
    with pytest.raises(ValueError, match="leading"):
        model.apply(variables, x, context[:1])
    with pytest.raises(TypeError, match="float32"):
        model.apply(variables, x.astype(jnp.int32), context)


@pytest.mark.parametrize("spec,changes", [
    (UNET, {"channels": (4,)}), (UNET, {"groups": 3}), (UNET, {"groups": 4}),
    (UNET, {"blocks_per_level": 0}), (UNET, {"kernel_size": 0}), (UNET, {"conditioning": "token"}),
    (ATTENTION, {"model_dim": 1}), (ATTENTION, {"num_heads": 3}), (ATTENTION, {"depth": 1.5}),
    (ATTENTION, {"ffn_dim": 0}), (ATTENTION, {"position": "unknown"}),
    (ATTENTION, {"conditioning": "film"}), (ATTENTION, {"patch_size": False}),
    (ATTENTION, {"dropout": 1.}), (UNET, {"activation": "unknown"}),
])
def test_invalid_denoiser(spec, changes):
    with pytest.raises(ValueError):
        replace(spec, **changes)


@pytest.mark.parametrize("spec", [UNET, ATTENTION])
def test_incompatible_roles(dpmd_config, dppo_config, spec):
    with pytest.raises(ValueError, match="dropout"):
        replace(dppo_config.diffusion, hidden_dims=None, activation=None, predictor=replace(spec, dropout=.1))
    with pytest.raises(ValueError, match="legacy"):
        replace(dpmd_config.diffusion, predictor=spec)
    diff = replace(dpmd_config.diffusion, hidden_dims=None, activation=None, predictor=replace(spec, patch_size=2))
    with pytest.raises(ValueError, match="patch_size"):
        DPMDAgent(4, 3, replace(dpmd_config, diffusion=diff), seed=0)
    with pytest.raises(TypeError, match="predictor-only"):
        _actor(replace(diff, conditioner=spec), 4)
    with pytest.raises(TypeError, match="predictor-only"):
        DPMDAgent(4, 2, replace(dpmd_config, critic_head=spec), seed=0)
