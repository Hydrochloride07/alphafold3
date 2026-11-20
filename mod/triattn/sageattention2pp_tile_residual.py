"""Skip first-order INT8 QK residual products by tile residual MSE."""

import json
import math
import os

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base


Q_THRESHOLD_ENV = 'AF3_TRIATTN_Q_RESIDUAL_MSE'
K_THRESHOLD_ENV = 'AF3_TRIATTN_K_RESIDUAL_MSE'


def _threshold(name, length):
  value = json.loads(os.environ.get(name, '0'))
  if isinstance(value, dict):
    value = value[str(length)]
  if isinstance(value, bool) or not isinstance(value, (float, int)):
    raise ValueError(f'{name} must resolve to a nonnegative finite number')
  if not math.isfinite(value) or value < 0:
    raise ValueError(f'{name} must resolve to a nonnegative finite number')
  return float(value)


def _sizes(length):
  query_tile = min(length, base._QUERY_TILE)
  return query_tile, -length % query_tile, -length % base._KEY_TILE


def _head_major(x, padding):
  return jnp.pad(
      x.astype(jnp.float32).transpose(0, 2, 1, 3),
      ((0, 0), (0, 0), (0, padding), (0, 0)),
  )


def _center_query(query):
  mean = query.mean(axis=0, keepdims=True)
  return query - mean, mean


def _center_key(key, keep):
  mean = jnp.where(keep[:, None], key, 0.0).sum(axis=0) / jnp.maximum(keep.sum(), 1)
  return jnp.where(keep[:, None], key - mean, 0.0)


def _quantize(x):
  return base._quantize(x, axis=-1, limit=127.0, dtype=jnp.int8, components=1)[0]


def _primary(x, valid):
  term = _quantize(x)
  error = x - term[0].astype(jnp.float32) * term[1]
  sum_squared = jnp.where(valid[:, None], jnp.square(error), 0.0).sum()
  mse = sum_squared / (jnp.maximum(valid.sum(), 1) * x.shape[-1])
  return term, error, mse


def _quantize_tile(x, valid, threshold):
  main, error, mse = _primary(x, valid)
  use_residual = mse > threshold
  residual = jax.lax.cond(
      use_residual, _quantize,
      lambda x: (jnp.zeros(x.shape, jnp.int8), jnp.ones((*x.shape[:-1], 1), x.dtype)),
      error,
  )
  return main, residual, use_residual


def _attention_head(query, key, value, bias, keep, valid_query, thresholds, scale):
  query_tile = valid_query.shape[-1]
  head_dim = query.shape[-1]
  key_tile = base._KEY_TILE
  q_threshold, k_threshold = thresholds
  key = _center_key(key, keep).reshape(-1, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0).reshape(key.shape)
  keep = keep.reshape(-1, key_tile)

  # Mapping over tiles and heads keeps each branch predicate scalar under JIT.
  key_main, key_residual, use_key = jax.lax.map(
      lambda tile: _quantize_tile(*tile, k_threshold), (key, keep),
  )
  value_terms = base._quantize(
      value, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1,
  )

  def query_block(block_index):
    start = block_index * query_tile
    q = jax.lax.dynamic_slice_in_dim(query, start, query_tile)
    centered, mean = _center_query(q)
    q_main, q_residual, use_query = _quantize_tile(
        centered, valid_query[block_index], q_threshold,
    )

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        k_main = jax.tree.map(lambda x: x[index], key_main)
        k_residual = jax.tree.map(lambda x: x[index], key_residual)
        qk = base._qk_dot((q_main,), (k_main,))
        qk = jax.lax.cond(
            use_key[index], lambda dot: dot + base._qk_dot((q_main,), (k_residual,)),
            lambda dot: dot, qk,
        )
        qk = jax.lax.cond(
            use_query, lambda dot: dot + base._qk_dot((q_residual,), (k_main,)),
            lambda dot: dot, qk,
        )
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


def attention(*, query, key, value, bias, mask, scale) -> jax.Array:
  """Quantizes QK and keeps each residual tile whose MSE exceeds its threshold."""
  thresholds = tuple(_threshold(name, query.shape[1]) for name in (Q_THRESHOLD_ENV, K_THRESHOLD_ENV))
  return apply(query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
               thresholds=thresholds)


def apply(*, query, key, value, bias, mask, scale, thresholds) -> jax.Array:
  """Runs the kernel with scalar Q/K thresholds supplied as arguments."""
  batch, length = query.shape[:2]
  if batch == 0 or length == 0:
    return jnp.empty_like(query)
  query_tile, query_padding, key_padding = _sizes(length)
  valid_query = (jnp.arange(length + query_padding) < length).reshape(-1, query_tile)
  padded_bias = jnp.pad(
      bias[0].astype(jnp.float32), ((0, 0), (0, query_padding), (0, key_padding)),
  )
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_row(inputs):
    q, k, v, valid = inputs

    def attend():
      return jax.lax.map(
          lambda head: _attention_head(*head, valid, valid_query, thresholds, scale),
          (q, k, v, padded_bias),
      )

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(jnp.any(valid), attend, all_masked)

  result = jax.lax.map(batch_row, (
      _head_major(query, query_padding), _head_major(key, key_padding),
      _head_major(value, key_padding), keep,
  ))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


def tile_scores(query, key, mask):
  """Returns the kernel's Q/K residual MSE by (i, head, tile), with NaN for empty tiles."""
  length = query.shape[1]
  query_tile, query_padding, key_padding = _sizes(length)
  head_dim = query.shape[-1]
  key_tile = base._KEY_TILE
  q_valid = (jnp.arange(length + query_padding) < length).reshape(-1, query_tile)
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_scores(q, k, valid):
    k_valid = valid.reshape(-1, key_tile)

    def head_scores(q, k):
      q_scores = jax.vmap(lambda tile, valid: _primary(_center_query(tile)[0], valid)[2])(
          q.reshape(-1, query_tile, head_dim), q_valid,
      )
      k_scores = jax.vmap(lambda tile, valid: _primary(tile, valid)[2])(
          _center_key(k, valid).reshape(-1, key_tile, head_dim), k_valid,
      )
      return jnp.where(valid.any(), q_scores, jnp.nan), jnp.where(
          k_valid.any(axis=-1), k_scores, jnp.nan,
      )

    return jax.vmap(head_scores)(q, k)

  return jax.vmap(batch_scores)(
      _head_major(query, query_padding), _head_major(key, key_padding), keep,
  )
