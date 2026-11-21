"""Use uncorrected SageAttention in the first four trunk Pairformer blocks."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import haiku as hk
import jax
import jax.numpy as jnp

from alphafold3.model.components import triangle_attention
from alphafold3.model.network import evoformer


@contextmanager
def use_sage_first_four(first_four_kernel):
    """Install layer-aware dispatch for one AF3 CLI invocation."""
    triangle_attention.load_kernel(first_four_kernel)
    original_layer_stack = hk.experimental.layer_stack
    original_attention = triangle_attention.attention
    layer_index = ContextVar("trunk_pairformer_layer_index", default=None)
    trunk_body_name = (
        f"{evoformer.Evoformer.__call__.__qualname__}.<locals>.pairformer_fn"
    )
    found_trunk = False

    def layer_stack(num_layers, *args, **kwargs):
        def wrap(layer_fn):
            nonlocal found_trunk
            if (layer_fn.__module__, layer_fn.__qualname__) != (
                evoformer.__name__,
                trunk_body_name,
            ):
                return original_layer_stack(num_layers, *args, **kwargs)(layer_fn)
            if args or kwargs:
                raise RuntimeError(
                    "Unexpected AF3 trunk Pairformer layer stack options"
                )
            found_trunk = True

            def indexed_layer(carry, index):
                token = layer_index.set(index)
                try:
                    return layer_fn(carry), None
                finally:
                    layer_index.reset(token)

            # Haiku defaults to a different parameter scope for per-layer inputs.
            stack = original_layer_stack(
                num_layers,
                with_per_layer_inputs=True,
                name="__layer_stack_no_per_layer",
            )(indexed_layer)

            def apply_stack(carry):
                result, _ = stack(carry, jnp.arange(num_layers, dtype=jnp.int32))
                return result

            return apply_stack

        return wrap

    def attention(
        query, key, value, *, bias, mask, implementation, kernel_spec=None, scale=None
    ):
        attend = partial(
            original_attention,
            query,
            key,
            value,
            bias=bias,
            mask=mask,
            implementation=implementation,
            scale=scale,
        )
        index = layer_index.get()
        if index is None:
            return attend(kernel_spec=kernel_spec)
        return jax.lax.cond(
            index < 4,
            lambda: attend(kernel_spec=first_four_kernel),
            lambda: attend(kernel_spec=kernel_spec),
        )

    hk.experimental.layer_stack = layer_stack
    triangle_attention.attention = attention
    try:
        yield
        if not found_trunk:
            raise RuntimeError("AF3 trunk Pairformer layer stack was not reached")
    finally:
        triangle_attention.attention = original_attention
        hk.experimental.layer_stack = original_layer_stack
