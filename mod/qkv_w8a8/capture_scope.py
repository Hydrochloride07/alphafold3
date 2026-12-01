"""Supply device-side capture indices to the uninstrumented AF3 release."""

from contextlib import contextmanager
import functools

import haiku as hk
import jax.numpy as jnp

from alphafold3.model.components import mapping
from alphafold3.model.network import modules
from mod.qkv_w8a8 import capture


@contextmanager
def _scope(**updates):
    token = capture._LOCAL.set({**capture._LOCAL.get(), **updates})
    try:
        yield
    finally:
        capture._LOCAL.reset(token)


@contextmanager
def native_release_scope():
    """Propagate recycle, layer, and chunk indices through native JAX loops."""
    original_loop = hk.fori_loop
    original_stack = hk.experimental.layer_stack
    original_subbatch = mapping.inference_subbatch

    def loop(lower, upper, body, initial):
        if getattr(body, '__name__', '') != 'recycle_body':
            return original_loop(lower, upper, body, initial)

        def indexed(index, carry):
            with _scope(stage='trunk', recycle=index):
                return body(index, carry)

        return original_loop(lower, upper, indexed, initial)

    def stack(*args, **kwargs):
        make_stack = original_stack(*args, **kwargs)

        def decorate(body):
            if getattr(body, '__name__', '') != 'pairformer_fn' or 'recycle' not in capture._LOCAL.get():
                return make_stack(body)
            if kwargs.get('with_per_layer_inputs'):
                raise RuntimeError('Unexpected per-layer inputs in the trunk pairformer stack')

            @functools.wraps(body)
            def indexed(state):
                layer, carry = state
                with _scope(layer=layer):
                    result = body(carry)
                return layer + 1, result

            stacked = make_stack(indexed)

            @functools.wraps(body)
            def invoke(carry):
                return stacked((jnp.int32(0), carry))[1]

            return invoke

        return decorate

    def subbatch(module, subbatch_size, batched_args, nonbatched_args,
                 input_subbatch_dim=0, output_subbatch_dim=None):
        grid = getattr(module, '__self__', None)
        is_trunk_grid = (isinstance(grid, modules.GridSelfAttention)
                         and grid.module_name.split('/')[-2:] in (
                             ['trunk_pairformer', 'pair_attention1'],
                             ['trunk_pairformer', 'pair_attention2'],
                         )
                         and 'layer' in capture._LOCAL.get())
        if not is_trunk_grid:
            return original_subbatch(module, subbatch_size, batched_args, nonbatched_args,
                                     input_subbatch_dim, output_subbatch_dim)
        if input_subbatch_dim != 0 or len(batched_args) != 2:
            raise RuntimeError('Unexpected trunk triangle attention chunk layout')
        activation, mask = batched_args
        indices = jnp.arange(activation.shape[0], dtype=jnp.int32)

        def chunk(act, keep, indices, *rest):
            with _scope(chunk_start=indices[0], chunk_end=indices[-1] + 1):
                return module(act, keep, *rest)

        return original_subbatch(chunk, subbatch_size, (activation, mask, indices),
                                 nonbatched_args, input_subbatch_dim, output_subbatch_dim)

    hk.fori_loop = loop
    hk.experimental.layer_stack = stack
    mapping.inference_subbatch = subbatch
    try:
        with _scope(stage='outside_trunk'):
            yield
    finally:
        mapping.inference_subbatch = original_subbatch
        hk.experimental.layer_stack = original_stack
        hk.fori_loop = original_loop
