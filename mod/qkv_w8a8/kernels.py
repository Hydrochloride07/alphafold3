"""Integer linear projections for the AF3 trunk QKV precision ablation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from mod.pairformer_int8.kernels import _quantize


class PackedWeight(NamedTuple):
    values: jax.Array
    scales: jax.Array


def pack_weight(weight):
    """Quantize canonical [input channel, head, head channel] BF16 weights."""
    if weight.ndim != 3:
        raise ValueError(f'Expected [C,H,D] projection weights, got {weight.shape}')
    values, scales = _quantize(weight.astype(jnp.bfloat16), axis=0)
    return PackedWeight(values, scales)


def project(activation, packed):
    """Project [...,C] row-scaled BF16 activations to BF16 [...,H,D]."""
    if activation.dtype != jnp.bfloat16:
        raise ValueError(f'Expected BF16 projection input, got {activation.dtype}')
    if packed.values.ndim != 3 or activation.shape[-1] != packed.values.shape[0]:
        raise ValueError(f'Incompatible activation and weight shapes: '
                         f'{activation.shape}, {packed.values.shape}')
    values, scales = _quantize(activation, axis=-1)
    accumulated = jax.lax.dot_general(
        values, packed.values, (((activation.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    return (accumulated.astype(jnp.float32) * scales[..., None, None]
            * packed.scales).astype(activation.dtype)
