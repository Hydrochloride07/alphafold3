"""Opt-in, trunk-only QKV projection replacement for native AF3 inference."""

from contextlib import contextmanager
import functools

import haiku as hk
import jax
import jax.numpy as jnp

from alphafold3.model.components import haiku_modules as hm
from alphafold3.model import model
from mod.qkv_w8a8 import kernels


_SCOPES = {
    ('trunk_pairformer', attention, projection)
    for attention in ('pair_attention1', 'pair_attention2')
    for projection in ('q_projection', 'k_projection', 'v_projection')
}
_VALUES = 'experimental_qkv_s8'
_SCALES = 'experimental_qkv_scale'


def pack_checkpoint(params):
    """Return a parameter tree with the six trunk projection scopes packed."""
    result = dict(params)
    found = set()
    pack_layers = jax.jit(jax.vmap(kernels.pack_weight))
    for path, scope_params in params.items():
        scope = tuple(path.split('/')[-3:])
        if scope not in _SCOPES:
            continue
        if scope in found:
            raise ValueError(f'Duplicate trunk projection scope: {path}')
        weights = jnp.asarray(scope_params['weights'])
        if weights.ndim != 4:
            raise ValueError(f'Expected layer-stacked weights for {path}: {weights.shape}')
        if scope[-1] != 'v_projection':
            weights = jnp.moveaxis(weights, -1, 1)
        packed = jax.block_until_ready(pack_layers(weights))
        result[path] = dict(scope_params, **{_VALUES: packed.values, _SCALES: packed.scales})
        found.add(scope)
    if found != _SCOPES:
        raise ValueError(f'Missing trunk projection scopes: {sorted(_SCOPES - found)}')
    return result


@contextmanager
def projection_hooks(af3, report):
    """Bind the projection ablation to a separate ModelRunner forward trace."""
    original_runner = af3.ModelRunner
    traced = set()

    def intercept(next_function, args, kwargs, context):
        linear = context.module
        if not isinstance(linear, hm.Linear) or context.method_name != '__call__':
            return next_function(*args, **kwargs)
        scope = tuple(linear.module_name.split('/')[-3:])
        if scope not in _SCOPES:
            return next_function(*args, **kwargs)
        if len(args) != 1 or kwargs or linear.use_bias or len(linear.output_shape) != 2:
            raise ValueError(f'Unexpected projection signature for {linear.module_name}')
        activation, = args
        values = hk.get_parameter(_VALUES, (activation.shape[-1], *linear.output_shape), jnp.int8)
        scales = hk.get_parameter(_SCALES, linear.output_shape, jnp.float32)
        traced.add(scope)
        return kernels.project(activation, kernels.PackedWeight(values, scales))

    class QuantizedRunner(original_runner):
        @functools.cached_property
        def _model(self):
            with jax.default_device(self._device):
                params = pack_checkpoint(self.model_params)

            @hk.transform
            def forward(batch):
                with hk.intercept_methods(intercept):
                    return model.Model(self._model_config)(batch)

            return functools.partial(jax.jit(forward.apply, device=self._device), params)

    af3.ModelRunner = QuantizedRunner
    try:
        yield
        if traced != _SCOPES:
            raise RuntimeError(f'Missing replaced projections: {sorted(_SCOPES - traced)}')
        report['traced_projections'] = ['/'.join(scope) for scope in sorted(traced)]
    finally:
        af3.ModelRunner = original_runner
