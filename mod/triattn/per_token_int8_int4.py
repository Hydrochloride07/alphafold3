"""Per-token INT8 main and symmetric INT4 residual first-order QK with a prior-recycle K residual omission."""

from contextvars import ContextVar

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_tile_residual as tile


# A one-event replay binds immutable source indices before JIT tracing.
prior_key_skip = ContextVar('per_token_prior_key_skip', default=None)


def _quantize_tile(x, valid, threshold):
  main, error, mse = tile._primary(x, valid)
  keep = mse > threshold
  residual = jax.lax.cond(
      keep,
      lambda e: base._quantize(e, axis=-1, limit=7., dtype=jnp.int8, components=1)[0],
      lambda e: (jnp.zeros(e.shape, jnp.int8), jnp.ones((*e.shape[:-1], 1), e.dtype)),
      error,
  )
  return main, residual, keep


def head(query, key, value, bias, keep, valid_query, thresholds, scale, skip_key):
  query_tile = valid_query.shape[-1]
  head_dim = query.shape[-1]
  key_tile = base._KEY_TILE
  q_threshold, k_threshold = thresholds
  key = tile._center_key(key, keep).reshape(-1, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0).reshape(key.shape)
  keep = keep.reshape(-1, key_tile)

  # Mapping over tiles and heads keeps each branch predicate scalar under JIT.
  indices = jnp.arange(len(key))
  key_main, key_residual, use_key = jax.lax.map(
      lambda i: _quantize_tile(
          key[i], keep[i], jnp.where(i == skip_key, jnp.inf, k_threshold),
      ),
      indices,
  )
  value_terms = base._quantize(
      value, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1,
  )

  def query_block(block_index):
    start = block_index * query_tile
    q = jax.lax.dynamic_slice_in_dim(query, start, query_tile)
    centered, mean = tile._center_query(q)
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


def apply(*, query, key, value, bias, mask, scale, thresholds, skip_key):
  """Applies the static threshold and one optional K omission per outer i/head."""
  batch, length, heads = query.shape[:3]
  if not batch or not length:
    return jnp.empty_like(query)
  if skip_key.shape != (batch, heads):
    raise ValueError('Expected one historical K index per outer i/head')
  qt, qp, kp = tile._sizes(length)
  q_valid = (jnp.arange(length + qp) < length).reshape(-1, qt)
  b = jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, qp), (0, kp)))
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, kp)))

  def row(inputs):
    q, k, v, valid, skip = inputs

    def attend():
      return jax.lax.map(
          lambda h: head(*h[:4], valid, q_valid, thresholds, scale, h[4]),
          (q, k, v, b, skip),
      )

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(valid.any(), attend, all_masked)

  result = jax.lax.map(row, (
      tile._head_major(query, qp), tile._head_major(key, kp),
      tile._head_major(value, kp), keep, skip_key,
  ))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


def attention(*, query, key, value, bias, mask, scale):
  """Ordinary AF3 plugin entry point with the original no-history fallback."""
  kwargs = dict(query=query, key=key, value=value, bias=bias, mask=mask, scale=scale)
  skip = prior_key_skip.get()
  if skip is None:
    skip = jnp.full((query.shape[0], query.shape[2]), -1, jnp.int32)
  thresholds = tuple(
      tile._threshold(name, query.shape[1]) for name in (tile.Q_THRESHOLD_ENV, tile.K_THRESHOLD_ENV)
  )
  return apply(**kwargs, thresholds=thresholds, skip_key=jnp.asarray(skip))
