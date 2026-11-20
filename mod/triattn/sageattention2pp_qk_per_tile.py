"""Per-tile INT8 QK attention with unquantized P/V operands.

Each Q tile and each K tile has a scalar scale per INT8 component.
Keep the FP32 Q mean correction and the existing PV accumulation.
"""

from functools import partial

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_residual_ablation as residual


def _quantize_tiles(x, components):
  """Quantizes the final two axes with one scale for each tile."""
  return base._quantize(
      x, axis=(-2, -1), limit=127.0, dtype=jnp.int8, components=components,
  )


def _attention_head(query, key, value, bias, keep, *, length, scale, components, qk_dot):
  query_length, head_dim = query.shape
  query_tile = min(query_length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  blocks = keep.size // key_tile

  key_mean = jnp.where(keep[:, None], key, 0.0).sum(axis=0) / keep.sum()
  key = jnp.where(keep[:, None], key - key_mean, 0.0).reshape(blocks, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0)
  keep = keep.reshape(blocks, key_tile)
  key_terms = _quantize_tiles(key, components)
  value_terms = base._quantize(
      value.reshape(blocks, key_tile, head_dim),
      axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1,
  )

  def query_block(block_index):
    start = block_index * query_tile
    q = jax.lax.dynamic_slice_in_dim(query, start, query_tile)
    q_mean = q.mean(axis=0, keepdims=True)
    centered_q = q - q_mean
    if length < query_length:
      # Padding added for the final block does not set the INT8 scale.
      valid_query = start + jnp.arange(query_tile) < length
      centered_q = jnp.where(valid_query[:, None], centered_q, 0.0)
    q_terms = _quantize_tiles(centered_q, components)

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        k_terms = jax.tree.map(lambda x: x[index], key_terms)
        v_terms = jax.tree.map(lambda x: x[index], value_terms)
        mean_correction = jnp.dot(
            q_mean, key[index].T, precision=jax.lax.Precision.HIGHEST,
        )
        logits = (qk_dot(q_terms, k_terms) + mean_correction) * scale
        bias_tile = jax.lax.dynamic_slice(
            bias, (start, index * key_tile), (query_tile, key_tile)
        )
        logits = jnp.where(keep[index], logits + bias_tile, -jnp.inf)
        next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
        safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
        previous_weight = jnp.exp(row_max - safe_max)
        weights = jnp.exp(logits - safe_max)
        p_terms = base._quantize(
            weights, axis=None, limit=base._PROBABILITY_RANGE,
            dtype=jnp.float32, components=1,
        )
        return (
            next_max,
            denominator * previous_weight + weights.sum(axis=-1, keepdims=True),
            numerator * previous_weight + base._pv_dot(p_terms, v_terms),
        )

      return jax.lax.cond(jnp.any(keep[index]), update, lambda x: x, state)

    initial = (
        jnp.full((query_tile, 1), -jnp.inf, dtype=jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, head_dim), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, blocks, key_block, initial)
    return numerator / denominator

  indices = jnp.arange(query_length // query_tile)
  return jax.lax.map(query_block, indices).reshape(query.shape)


def _attention(*, query, key, value, bias, mask, scale, components, qk_dot) -> jax.Array:
  """Runs per-tile QK attention with the selected quantization components."""
  batch, length = query.shape[:2]
  if batch == 0 or length == 0:
    return jnp.empty_like(query)
  query_padding = -length % min(length, base._QUERY_TILE)
  key_padding = -length % base._KEY_TILE

  def head_major(x, padding):
    return jnp.pad(
        x.astype(jnp.float32).transpose(0, 2, 1, 3),
        ((0, 0), (0, 0), (0, padding), (0, 0)),
    )

  padded_bias = jnp.pad(
      bias[0].astype(jnp.float32), ((0, 0), (0, query_padding), (0, key_padding))
  )
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_row(inputs):
    q, k, v, valid = inputs

    def attend():
      return jax.vmap(
          lambda q, k, v, b: _attention_head(
              q, k, v, b, valid, length=length, scale=scale,
              components=components, qk_dot=qk_dot,
          )
      )(q, k, v, padded_bias)

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(jnp.any(valid), attend, all_masked)

  result = jax.lax.map(batch_row, (
      head_major(query, query_padding),
      head_major(key, key_padding),
      head_major(value, key_padding),
      keep,
  ))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


attention_uncorrected = partial(_attention, components=1, qk_dot=base._qk_dot)
attention_corrected = partial(_attention, components=2, qk_dot=base._qk_dot)
attention_first_order = partial(_attention, components=2, qk_dot=residual._qk_first_order)
