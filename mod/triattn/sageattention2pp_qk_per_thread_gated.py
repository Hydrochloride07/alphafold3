"""Skip per-thread QK residual products using attention-tile residual MSE."""

from functools import partial

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_per_thread as per_thread
from mod.triattn import sageattention2pp_tile_residual as tile


_QUERY_LAYOUT = (32, 1)
_KEY_LAYOUT = (base._KEY_TILE, 2)


def _quantize(x, layout, limit):
  term, = per_thread._quantize_per_thread(x, *layout, (limit,))
  return term


def _primary(x, valid, layout, limit):
  term = _quantize(x, layout, limit)
  error = x - term[0].astype(jnp.float32) * term[1]
  sum_squared = jnp.where(valid[:, None], jnp.square(error), 0.0).sum()
  mse = sum_squared / (jnp.maximum(valid.sum(), 1) * x.shape[-1])
  return term, error, mse


def _quantize_tile(x, valid, threshold, layout, limits):
  main_limit, residual_limit = limits
  main, error, mse = _primary(x, valid, layout, main_limit)
  use_residual = mse > threshold
  residual = jax.lax.cond(
      use_residual, lambda x: _quantize(x, layout, residual_limit),
      lambda x: (jnp.zeros(x.shape, jnp.int8), jnp.ones((*x.shape[:-1], 1), x.dtype)),
      error,
  )
  return main, residual, use_residual


def _attention_head(
    query, key, value, bias, keep, valid_query, thresholds, scale, limits, include_second_order,
):
  query_tile = valid_query.shape[-1]
  head_dim = query.shape[-1]
  key_tile = base._KEY_TILE
  q_threshold, k_threshold = thresholds
  key = tile._center_key(key, keep).reshape(-1, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0).reshape(key.shape)
  keep = keep.reshape(-1, key_tile)

  # Mapping over tiles and heads keeps each branch predicate scalar under JIT.
  key_main, key_residual, use_key = jax.lax.map(
      lambda inputs: _quantize_tile(*inputs, k_threshold, _KEY_LAYOUT, limits), (key, keep),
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
    q_main, q_residual, use_query = _quantize_tile(
        centered, valid, q_threshold, _QUERY_LAYOUT, limits,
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
        if include_second_order:
          qk = jax.lax.cond(
              use_query & use_key[index],
              lambda dot: dot + base._qk_dot((q_residual,), (k_residual,)),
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


def _attention(*, query, key, value, bias, mask, scale, limits, include_second_order) -> jax.Array:
  """Keeps residual terms whose attention-tile MSE exceeds the configured cut."""
  thresholds = tuple(
      tile._threshold(name, query.shape[1]) for name in (tile.Q_THRESHOLD_ENV, tile.K_THRESHOLD_ENV)
  )
  return _apply(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      thresholds=thresholds, limits=limits, include_second_order=include_second_order,
  )


def _apply(*, query, key, value, bias, mask, scale, thresholds, limits, include_second_order):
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
              *head, valid, valid_query, thresholds, scale, limits, include_second_order,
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


def tile_scores(query, key, mask, *, main_limit):
  """Returns the kernel's Q/K residual MSE by (i, head, tile), with NaN for empty tiles."""
  length = query.shape[1]
  query_tile, query_padding, key_padding = tile._sizes(length)
  head_dim = query.shape[-1]
  key_tile = base._KEY_TILE
  q_valid = (jnp.arange(length + query_padding) < length).reshape(-1, query_tile)
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_scores(q, k, valid):
    k_valid = valid.reshape(-1, key_tile)

    def head_scores(q, k):
      centered_q, _ = jax.vmap(tile._center_query)(q.reshape(-1, query_tile, head_dim))
      centered_q = jnp.where(q_valid[..., None], centered_q, 0.0)
      q_scores = jax.vmap(lambda x, m: _primary(x, m, _QUERY_LAYOUT, main_limit)[2])(
          centered_q, q_valid,
      )
      k_scores = jax.vmap(lambda x, m: _primary(x, m, _KEY_LAYOUT, main_limit)[2])(
          tile._center_key(k, valid).reshape(-1, key_tile, head_dim), k_valid,
      )
      return jnp.where(valid.any(), q_scores, jnp.nan), jnp.where(
          k_valid.any(axis=-1), k_scores, jnp.nan,
      )

    return jax.vmap(head_scores)(q, k)

  return jax.vmap(batch_scores)(
      tile._head_major(query, query_padding), tile._head_major(key, key_padding), keep,
  )



attention_int8_corrected = partial(_attention, limits=(127., 127.), include_second_order=True)
attention_int8_first_order = partial(_attention, limits=(127., 127.), include_second_order=False)
attention_int4_corrected = partial(_attention, limits=(7., 7.), include_second_order=True)
attention_int4_first_order = partial(_attention, limits=(7., 7.), include_second_order=False)
attention_int8_int4_corrected = partial(_attention, limits=(127., 7.), include_second_order=True)
attention_int8_int4_first_order = partial(_attention, limits=(127., 7.), include_second_order=False)
