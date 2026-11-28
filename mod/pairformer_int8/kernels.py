"""Quantized kernels for AF3 Pairformer Transition and TriangleMultiplication."""

from collections.abc import Callable
from typing import Literal, NamedTuple

import jax
from jax import lax
import jax.numpy as jnp


GluMode = Literal['w8a8', 'w8a16']
TriangleEquation = Literal['cik,cjk->cij', 'ckj,cki->cij']


class QuantizedGluWeights(NamedTuple):
  """Flattened INT8 gate and up weights [K, 2N] with FP32 scales [2N]."""

  values: jax.Array
  scales: jax.Array


def _quantize(x: jax.Array, axis: int) -> tuple[jax.Array, jax.Array]:
  """Apply symmetric absmax quantization along an axis, returning its scale."""
  x_f32 = x.astype(jnp.float32)
  absmax = jnp.max(jnp.abs(x_f32), axis=axis, keepdims=True, initial=0)
  scale = jnp.where(absmax == 0, 1.0, absmax / 127.0)
  values = jnp.clip(jnp.rint(x_f32 / scale), -127, 127).astype(jnp.int8)
  return values, jnp.squeeze(scale, axis=axis)


def prepare_glu_weights(weights: jax.Array) -> QuantizedGluWeights:
  """Quantize Tokamax-layout weights [K, 2, N], with gate then up weights.

  Prepare once per parameter tensor when measuring inference with fixed weights.
  Each gate and up column has an independent scale over the input channels K.
  """
  if weights.ndim != 3 or weights.shape[1] != 2:
    raise ValueError(f'GLU weights must have shape [K, 2, N], got {weights.shape}')
  k, _, n = weights.shape
  values, scales = _quantize(weights.reshape(k, 2 * n), axis=0)
  return QuantizedGluWeights(values, scales)


def glu(
    x: jax.Array,
    weights_or_prepared: jax.Array | QuantizedGluWeights,
    *,
    activation: Callable[[jax.Array], jax.Array] | None,
    mode: GluMode = 'w8a8',
    output_dtype: jnp.dtype | None = None,
) -> jax.Array:
  """Apply the quantized first projection and Tokamax GPU GLU epilogue.

  The caller supplies the layer-normalized activation [..., K]. W8A8 assigns
  each activation row its own scale and accumulates into INT32. W8A16 casts
  dequantized weights to the activation dtype before a floating-point dot.
  """
  if mode not in ('w8a8', 'w8a16'):
    raise ValueError(f'Unsupported GLU quantization mode {mode!r}')
  weights = weights_or_prepared
  if not isinstance(weights, QuantizedGluWeights):
    weights = prepare_glu_weights(weights)

  dot_dimensions = (((x.ndim - 1,), (0,)), ((), ()))
  if mode == 'w8a8':
    x_values, x_scales = _quantize(x, axis=-1)
    acc = lax.dot_general(
        x_values, weights.values, dot_dimensions,
        preferred_element_type=jnp.int32,
    )
    projected = acc.astype(jnp.float32) * x_scales[..., None] * weights.scales
  else:
    weights_float = (weights.values.astype(jnp.float32) * weights.scales).astype(
        x.dtype
    )
    projected = lax.dot_general(
        x, weights_float, dot_dimensions, preferred_element_type=jnp.float32,
    )

  # Tokamax GPU kernels round the two projections to the input dtype, then
  # evaluate the activation and the gate/up product in FP32.
  projected = projected.astype(x.dtype).astype(jnp.float32)
  gate, up = jnp.split(projected, 2, axis=-1)
  if activation is not None:
    gate = activation(gate)
  return (gate * up).astype(x.dtype if output_dtype is None else output_dtype)


def triangle_contract(
    left: jax.Array, right: jax.Array, equation: TriangleEquation
) -> jax.Array:
  """Contract AF3 channel-first triangle operands with scales per K-vector.

  The operands are the masked left and right projections. Each output uses
  the outer product of the scales of its contributing vectors, so scaling can
  be applied after a single batched INT8 dot with INT32 accumulation.
  """
  if equation == 'cik,cjk->cij':
    i_vectors, j_vectors = left, right
  elif equation == 'ckj,cki->cij':
    i_vectors = jnp.swapaxes(right, -1, -2)
    j_vectors = jnp.swapaxes(left, -1, -2)
  else:
    raise ValueError(f'Unsupported triangle contraction {equation!r}')

  i_values, i_scales = _quantize(i_vectors, axis=-1)
  j_values, j_scales = _quantize(j_vectors, axis=-1)
  acc = lax.dot_general(
      i_values, j_values, (((2,), (2,)), ((0,), (0,))),
      preferred_element_type=jnp.int32,
  )
  result = acc.astype(jnp.float32) * i_scales[..., None] * j_scales[:, None, :]
  return result.astype(jnp.result_type(left, right))
