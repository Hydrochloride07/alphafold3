"""Connect independent Pairformer precision ablations to native AF3 inference."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from mod.pairformer_int8 import kernels

MODES = (
    'bf16', 'transition-w8a16', 'transition-w8a8', 'triangle-glu-w8a16',
    'triangle-glu-w8a8', 'triangle-contract-a8a8',
)

_OPERATORS = {
    'pair_transition': 'transition',
    'triangle_multiplication_outgoing': 'triangle_outgoing',
    'triangle_multiplication_incoming': 'triangle_incoming',
}
_VALUES = 'experimental_glu_s8'
_SCALES = 'experimental_glu_scale'


class _ModuleOverrides:
    def __init__(self, module, **overrides):
        self._module = module
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._module, name)


def _checkpoint_scopes(params):
    matches = {}
    for scope in params:
        before, marker, tail = scope.partition('/trunk_pairformer/')
        if marker and tail.split('/')[0] in _OPERATORS:
            operator = tail.split('/')[0]
            prefix = f'{before}{marker}{operator}'
            if operator in matches and matches[operator] != prefix:
                raise ValueError(f'Multiple trunk scopes found for {operator}')
            matches[operator] = prefix
    if matches.keys() != _OPERATORS.keys():
        raise ValueError('Checkpoint does not contain the expected trunk Pairformer scopes')
    return matches


def _glu_weights(params, operator, scope):
    if operator == 'pair_transition':
        w = params[f'{scope}/transition1']['weights']
        layers, channels, width = w.shape
        return w.reshape(layers, channels, 2, width // 2)
    gate = params[f'{scope}/gate']['weights']
    up = params[f'{scope}/projection']['weights']
    return jnp.stack((gate, up), axis=2)


def _uses_packed_weights(mode, operator):
    if operator == 'pair_transition':
        return mode.startswith('transition-')
    return mode.startswith('triangle-glu-')


class _ReplayCapture:
    def __init__(self, path, layer):
        self.path = path
        self.layer = layer
        self.fingerprints = {}
        self.arrays = {}
        self.seen = set()

    def prepare(self, params, operator, scope, weights):
        name = _OPERATORS[operator]
        if not 0 <= self.layer < weights.shape[0]:
            raise ValueError(f'Replay layer must be in [0, {weights.shape[0] - 1}]')
        values = np.asarray(weights[:, 0, :, :8], dtype=np.float32)
        signature = values[self.layer]
        if np.count_nonzero(np.all(values == signature, axis=(1, 2))) != 1:
            raise ValueError(f'Replay layer has an ambiguous GLU weight fingerprint for {operator}')
        self.fingerprints[operator] = signature
        self.arrays[f'{name}_glu_weights'] = np.asarray(weights[self.layer], dtype=np.float32)
        if operator == 'pair_transition':
            fields = {
                'norm_scale': ('input_layer_norm', 'scale'),
                'norm_offset': ('input_layer_norm', 'offset'),
                'output_weights': ('transition2', 'weights'),
            }
        else:
            fields = {
                'norm_scale': ('left_norm_input', 'scale'),
                'norm_offset': ('left_norm_input', 'offset'),
                'center_scale': ('center_norm', 'scale'),
                'center_offset': ('center_norm', 'offset'),
                'output_weights': ('output_projection', 'weights'),
                'gating_weights': ('gating_linear', 'weights'),
            }
        for key, (module, parameter) in fields.items():
            self.arrays[f'{name}_{key}'] = np.asarray(
                params[f'{scope}/{module}'][parameter][self.layer], dtype=np.float32,
            )

    def record(self, operator, weights, raw_act, mask):
        if raw_act.shape[0] != raw_act.shape[1] or raw_act.shape[0] > 2048:
            raise ValueError('Replay capture requires an unsharded pair tensor (N <= 2048)')
        name = _OPERATORS[operator]

        def save(act, pair_mask):
            # The first observed occurrence of the requested layer is retained.
            if name not in self.seen:
                self.arrays[f'{name}_act'] = np.asarray(act, dtype=np.float32)
                if pair_mask is not None:
                    self.arrays[f'{name}_mask'] = np.asarray(pair_mask, dtype=np.float32)
                self.seen.add(name)

        def callback():
            jax.debug.callback(save, raw_act, mask, ordered=True)

        signature = jnp.asarray(self.fingerprints[operator], dtype=weights.dtype)
        jax.lax.cond(jnp.all(weights[0, :, :8] == signature), callback, lambda: None)

    def write(self):
        jax.effects_barrier()
        if self.seen != set(_OPERATORS.values()):
            raise RuntimeError(f'Replay did not observe all trunk operators: {sorted(self.seen)}')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('xb') as stream:
            np.savez_compressed(stream, **self.arrays)


@contextmanager
def inference_hooks(af3, *, mode, report, capture_path=None, capture_layer=0):
    """Route only trunk pair operations during AF3 model tracing."""
    if mode not in MODES:
        raise ValueError(f'Unsupported mode {mode!r}')
    if capture_path is not None and mode != 'bf16':
        raise ValueError('Capture replay inputs with the BF16 control')

    from alphafold3.model.network import modules

    original_transition = modules.TransitionBlock.__call__
    original_triangle = modules.TriangleMultiplication.__call__
    original_tokamax = modules.tokamax
    original_jnp = modules.jnp
    original_inference = af3.ModelRunner.run_inference
    capture = _ReplayCapture(Path(capture_path), capture_layer) if capture_path else None
    active = ContextVar('pairformer_int8_operator', default=None)
    dispatched = set()
    prepare = jax.jit(jax.vmap(kernels.prepare_glu_weights))

    def transition(block, act, broadcast_dim=0):
        if block.module_name.split('/')[-2:] != ['trunk_pairformer', 'pair_transition']:
            return original_transition(block, act, broadcast_dim)
        token = active.set(('pair_transition', act, None))
        try:
            return original_transition(block, act, broadcast_dim)
        finally:
            active.reset(token)

    def triangle(block, act, mask):
        scope = block.module_name.split('/')
        operator = scope[-1]
        if scope[-2:-1] != ['trunk_pairformer'] or operator not in _OPERATORS:
            return original_triangle(block, act, mask)
        token = active.set((operator, act, mask))
        try:
            return original_triangle(block, act, mask)
        finally:
            active.reset(token)

    def glu(x, weights, *, activation=None, **kwargs):
        scope = active.get()
        if scope is None:
            return original_tokamax.gated_linear_unit(x, weights, activation=activation, **kwargs)
        operator, raw_act, mask = scope
        if capture is not None:
            capture.record(operator, weights, raw_act, mask)
        if _uses_packed_weights(mode, operator):
            if kwargs:
                raise ValueError(f'Unexpected Tokamax options for {operator}: {tuple(kwargs)}')
            if x.dtype != jnp.bfloat16:
                raise ValueError(f'Expected BF16 baseline activations for {operator}, got {x.dtype}')
            k, _, n = weights.shape
            values = hk.get_parameter(_VALUES, (k, 2 * n), jnp.int8)
            scales = hk.get_parameter(_SCALES, (2 * n,), jnp.float32)
            packed = kernels.QuantizedGluWeights(values, scales)
            dispatched.add(operator)
            return kernels.glu(x, packed, activation=activation, mode=mode.rsplit('-', 1)[1])
        return original_tokamax.gated_linear_unit(x, weights, activation=activation, **kwargs)

    def einsum(equation, *operands, **kwargs):
        scope = active.get()
        if (mode == 'triangle-contract-a8a8' and scope is not None
                and equation in ('cik,cjk->cij', 'ckj,cki->cij')):
            if kwargs or len(operands) != 2:
                raise ValueError('Unexpected arguments for the TriangleMul contraction')
            dispatched.add(scope[0])
            return kernels.triangle_contract(*operands, equation)
        return original_jnp.einsum(equation, *operands, **kwargs)

    def run_inference(runner, example, rng_key):
        if not getattr(runner, '_pairformer_int8_ready', False):
            started = time.monotonic()
            if 'w8' in mode or capture is not None:
                params = runner.model_params
                for operator, scope in _checkpoint_scopes(params).items():
                    use_packed = _uses_packed_weights(mode, operator)
                    if capture is None and not use_packed:
                        continue
                    weights = _glu_weights(params, operator, scope)
                    if capture is not None:
                        capture.prepare(params, operator, scope, weights)
                    if use_packed:
                        packed = jax.block_until_ready(prepare(jax.device_put(weights, runner._device)))
                        params.setdefault(scope, {}).update({_VALUES: packed.values, _SCALES: packed.scales})
            runner._pairformer_int8_ready = True
            report['setup_seconds'] = time.monotonic() - started
            report['device'] = str(runner._device)
            report['platform'] = runner._device.platform
        started = time.monotonic()
        result = original_inference(runner, example, rng_key)
        report['inference_seconds'].append({
            'bucket': int(example['seq_mask'].shape[0]),
            'valid_tokens': int(np.count_nonzero(example['seq_mask'])),
            'seconds': time.monotonic() - started,
        })
        return result

    modules.TransitionBlock.__call__ = transition
    modules.TriangleMultiplication.__call__ = triangle
    modules.tokamax = _ModuleOverrides(original_tokamax, gated_linear_unit=glu)
    modules.jnp = _ModuleOverrides(original_jnp, einsum=einsum)
    af3.ModelRunner.run_inference = run_inference
    try:
        yield
        if not report['inference_seconds']:
            raise RuntimeError('No AF3 inference ran')
        if mode == 'bf16':
            expected = set()
        elif mode.startswith('transition-'):
            expected = {'pair_transition'}
        else:
            expected = set(_OPERATORS) - {'pair_transition'}
        if dispatched != expected:
            raise RuntimeError(f'Expected ablations {sorted(expected)}, traced {sorted(dispatched)}')
        report['traced_operators'] = sorted(dispatched)
        if capture is not None:
            capture.write()
            report['capture_path'] = str(capture.path)
            report['capture_layer_zero_based'] = capture.layer
    finally:
        modules.TransitionBlock.__call__ = original_transition
        modules.TriangleMultiplication.__call__ = original_triangle
        modules.tokamax = original_tokamax
        modules.jnp = original_jnp
        af3.ModelRunner.run_inference = original_inference
