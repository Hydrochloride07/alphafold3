"""Verify per-recycle routing with the original Haiku parameter scope."""

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.model.components import triangle_attention
from alphafold3.model.network import evoformer
from mod.triattn import first_four_blocks

_KERNEL = "mod.triattn.sageattention2pp:attention_uncorrected"


def _forward():
    def attention(query):
        return triangle_attention.attention(
            query, query, query, bias=None, mask=None, implementation="xla"
        )

    def apply_recycle(recycle, history):
        def pairformer_fn(carry):
            index, blocks = carry
            weight = hk.get_parameter("weight", (), init=jnp.ones)
            starting = attention(weight)
            ending = attention(-weight)
            return index + 1, blocks.at[index].set(jnp.stack((starting, ending)))

        # Give the lightweight stack the identity of AF3's trunk stack body.
        pairformer_fn.__module__ = evoformer.__name__
        pairformer_fn.__qualname__ = "Evoformer.__call__.<locals>.pairformer_fn"
        stack = hk.experimental.layer_stack(48)(pairformer_fn)
        _, blocks = stack((jnp.int32(0), jnp.zeros((48, 2))))
        return history.at[recycle].set(blocks)

    history = jnp.zeros((11, 48, 2))
    if hk.running_init():
        history = apply_recycle(0, history)
    else:
        history = hk.fori_loop(0, 11, apply_recycle, history)
    return history, attention(jnp.float32(2))


def test_routes_first_four_in_every_pass_with_baseline_parameters(monkeypatch):
    def tagged_attention(query, *_args, kernel_spec=None, **_kwargs):
        assert kernel_spec in (None, _KERNEL)
        return query + (10 if kernel_spec == _KERNEL else 0)

    monkeypatch.setattr(triangle_attention, "attention", tagged_attention)
    transformed = hk.transform(_forward)
    weights = transformed.init(jax.random.PRNGKey(0))
    baseline, baseline_outside = transformed.apply(weights, None)

    with first_four_blocks.use_sage_first_four(_KERNEL):
        mixed, mixed_outside = jax.jit(transformed.apply)(weights, None)

    expected_delta = np.zeros((11, 48, 2))
    expected_delta[:, :4, :] = 10
    np.testing.assert_array_equal(mixed, baseline + expected_delta)
    np.testing.assert_array_equal(mixed_outside, baseline_outside)
    assert triangle_attention.attention is tagged_attention
