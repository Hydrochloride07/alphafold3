"""Route high-error Q/K tiles to unquantized FP32 operands.

Use per-thread main quantization to score each tile. A selected operand
keeps its original centered FP32 values. Each tile pair uses a single
QK product, with INT32 accumulation when both operands use integer codes.
"""

from functools import partial

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_per_thread_gated as gated
from mod.triattn import sageattention2pp_tile_residual as tile


def _classify(x, valid, threshold, layout, limit):
  main, _, mse = gated._primary(x, valid, layout, limit)
  return main, mse > threshold


def _qk_dot(query, key, q_main, k_main, q_float, k_float):
  def floating_dot():
    def decode(term):
      return term[0].astype(jnp.float32) * term[1]

    q = jax.lax.cond(q_float, lambda: query, lambda: decode(q_main))
    k = jax.lax.cond(k_float, lambda: key, lambda: decode(k_main))
    return jnp.dot(q, k.T, precision=jax.lax.Precision.HIGHEST)

  return jax.lax.cond(
      q_float | k_float, floating_dot, lambda: base._qk_dot((q_main,), (k_main,)),
  )


def _attention_head(
    query, key, value, bias, keep, valid_query, thresholds, scale, limit,
):
  query_tile = valid_query.shape[-1]
  head_dim = query.shape[-1]
  key_tile = base._KEY_TILE
  q_threshold, k_threshold = thresholds
  key = tile._center_key(key, keep).reshape(-1, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0).reshape(key.shape)
  keep = keep.reshape(-1, key_tile)

  # Mapping over tiles and heads keeps each branch predicate scalar under JIT.
  key_main, key_float = jax.lax.map(
      lambda inputs: _classify(*inputs, k_threshold, gated._KEY_LAYOUT, limit), (key, keep),
  )
  value_terms = base._quantize(
      value, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1,
  )

  def query_block(block_index):
    start = block_index * query_tile
    q = jax.lax.dynamic_slice_in_dim(query, start, query_tile)
    centered, mean = tile._center_query(q)
    valid = valid_query[block_index]
    centered = jnp.where(valid[:, None], centered, 0.0)
    q_main, q_float = _classify(
        centered, valid, q_threshold, gated._QUERY_LAYOUT, limit,
    )

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        k_main = jax.tree.map(lambda x: x[index], key_main)
        qk = _qk_dot(centered, key[index], q_main, k_main, q_float, key_float[index])
        mean_correction = jnp.dot(mean, key[index].T, precision=jax.lax.Precision.HIGHEST)
        logits = (qk + mean_correction) * scale
        bias_tile = jax.lax.dynamic_slice(
            bias, (start, index * key_tile), (query_tile, key_tile),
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
        v_terms = jax.tree.map(lambda x: x[index], value_terms)
        return (
            next_max,
            denominator * previous_weight + weights.sum(axis=-1, keepdims=True),
            numerator * previous_weight + base._pv_dot(p_terms, v_terms),
        )

      return jax.lax.cond(jnp.any(keep[index]), update, lambda x: x, state)

    initial = (
        jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, head_dim), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, keep.shape[0], key_block, initial)
    return numerator / denominator

  return jax.lax.map(query_block, jnp.arange(valid_query.shape[0])).reshape(query.shape)


def _attention(*, query, key, value, bias, mask, scale, limit) -> jax.Array:
  """Uses an unquantized operand when its tile MSE exceeds the threshold."""
  thresholds = tuple(
      tile._threshold(name, query.shape[1]) for name in (tile.Q_THRESHOLD_ENV, tile.K_THRESHOLD_ENV)
  )
  return _apply(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      thresholds=thresholds, limit=limit,
  )


def _apply(*, query, key, value, bias, mask, scale, thresholds, limit):
  batch, length = query.shape[:2]
  if batch == 0 or length == 0:
    return jnp.empty_like(query)
  query_tile, query_padding, key_padding = tile._sizes(length)
  valid_query = (jnp.arange(length + query_padding) < length).reshape(-1, query_tile)
  padded_bias = jnp.pad(
      bias[0].astype(jnp.float32), ((0, 0), (0, query_padding), (0, key_padding)),
  )
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_row(inputs):
    q, k, v, valid = inputs

    def attend():
      return jax.lax.map(
          lambda head: _attention_head(
              *head, valid, valid_query, thresholds, scale, limit,
          ),
          (q, k, v, padded_bias),
      )

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(jnp.any(valid), attend, all_masked)

  result = jax.lax.map(batch_row, (
      tile._head_major(query, query_padding), tile._head_major(key, key_padding),
      tile._head_major(value, key_padding), keep,
  ))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)

attention_int8 = partial(_attention, limit=127.0)
attention_int4 = partial(_attention, limit=7.0)
