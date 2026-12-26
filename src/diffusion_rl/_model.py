# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Flax training state, Optax updates and target averaging."""

from functools import partial
from typing import Optional, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.struct import PyTreeNode, dataclass, field
from flax.training.train_state import TrainState

from .types import Metric, PRNGKey


def empty_optimizer() -> optax.GradientTransformation:
    """Returns an empty optimizer, which does not update any parameters."""
    def init_fn(params):
        return True  # bool is a valid opt_state
    def update_fn(grads, state, params=None):
        raise ValueError("Empty optimizer does not update any parameters.")
    return optax.GradientTransformation(init_fn, update_fn)


@dataclass
class Model(PyTreeNode):
    state: TrainState
    dropout_rng: PRNGKey = field(pytree_node=True)

    @classmethod
    def create(
        cls,
        network: nn.Module,
        rng: PRNGKey,  # PRNGKey
        inputs: Sequence[jnp.ndarray],  # sample of inputs
        optimizer: Optional[optax.GradientTransformation] = None,
        clip_grad_norm: float = None
    ) -> 'Model':
        param_rng, dropout_rng = jax.random.split(rng)
        variables = network.init(param_rng, *inputs)
        unsupported = set(variables) - {"params"}
        if unsupported:
            raise ValueError(f"Unsupported Flax variable collections: {sorted(unsupported)}")
        if not jax.tree.leaves(variables.get("params")):
            raise ValueError("The complete model must have trainable parameters")

        if optimizer is not None:
            if clip_grad_norm:
                optimizer = optax.chain(
                    optax.clip_by_global_norm(max_norm=clip_grad_norm),
                    optimizer
                )
        else:
            optimizer = empty_optimizer()

        state = TrainState.create(
            apply_fn=network.apply,
            params=variables["params"],
            tx=optimizer
        )
        return cls(
            state=state,
            dropout_rng=dropout_rng,
        )

    @property
    def params(self):
        return self.state.params

    def __call__(self, *args, **kwargs):
        return self.state.apply_fn(
            {'params': self.state.params},
            *args,
            **kwargs,
        )

    def apply(self, *args, **kwargs):
        return self.state.apply_fn(*args, **kwargs)

    def apply_gradient(self, loss_fn) -> Tuple['Model', Metric]:
        grad_fn = jax.grad(loss_fn, has_aux=True)  # here auxiliary data is just the info dict
        dropout_rng, next_dropout_rng = jax.random.split(self.dropout_rng)
        grads, info = grad_fn(self.state.params, dropout_rng)
        state = self.state.apply_gradients(grads=grads)
        return self.replace(
            state=state,
            dropout_rng=next_dropout_rng
        ), info


@partial(jax.jit, static_argnames=("ema_rate"))
def ema_update(
    src: Model,
    tgt: Model,
    ema_rate: float,
) -> Model:
    new_params = jax.tree_util.tree_map(
        lambda p, tp: p * ema_rate + tp * (1 - ema_rate),
        src.state.params,
        tgt.state.params,
    )
    return tgt.replace(state=tgt.state.replace(params=new_params))
