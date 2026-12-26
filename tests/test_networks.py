"""Vector feature, prediction and action-gradient contracts."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl.networks import Network


@pytest.mark.parametrize("spec", [
    Network("mlp", (6, 5), "elu", layer_norm=True),
    Network("residual", (6, 5), "silu", multiplier=2, layer_norm=True),
    Network("simba", (6, 6), "tanh", multiplier=3),
    Network("bronet", (6, 6), "mish"),
])
def test_features_projection_and_gradients(spec):
    x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4) / 24
    for out in (0, 2):
        model = spec.build(out)
        params = model.init(jax.random.PRNGKey(1), x)
        y = jax.jit(model.apply)(params, x)
        assert y.shape == (2, 3, out or spec.hidden_dims[-1])
        np.testing.assert_allclose(y, jax.vmap(model.apply, (None, 0))(params, x),
                                   atol=2e-6)
        grads = jax.grad(lambda p, z: model.apply(p, z)[..., 0].sum(), (0, 1))(params, x)
        for tree in grads:
            assert all(np.isfinite(g).all() for g in jax.tree.leaves(tree))
            assert any(np.any(g) for g in jax.tree.leaves(tree))


def test_initializer_and_dropout():
    net = Network("mlp", (16,), "relu", dropout=0.5, kernel_init=nn.initializers.ones_init,
                  bias_init=nn.initializers.ones_init).build()
    x = jnp.ones((4, 2))
    params = net.init(jax.random.PRNGKey(0), x)
    np.testing.assert_array_equal(net.apply(params, x), jnp.full((4, 16), 3.0))

    def train(seed):
        return net.apply(params, x, training=True, rngs={"dropout": jax.random.PRNGKey(seed)})

    np.testing.assert_array_equal(train(1), train(1))
    assert not np.array_equal(train(1), train(2))


@pytest.mark.parametrize("family,dims,options", [
    ("unknown", (4,), {}), ("simba", (), {}), ("bronet", (4, 5), {}),
    ("simba", (4, 5), {}), ("bronet", (4,), {"dropout": .5}),
    ("mlp", (4,), {"multiplier": 2}), ("residual", (4,), {"multiplier": 0}),
    ("simba", (4,), {"kernel_init": nn.initializers.ones_init}),
    ("residual", (4,), {"dropout": 1}), ("mlp", (0,), {}),
])
def test_incompatible_network_settings(family, dims, options):
    with pytest.raises(ValueError):
        Network(family, dims, "relu", **options)
