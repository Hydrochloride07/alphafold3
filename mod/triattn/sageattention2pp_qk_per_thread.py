"""SageAttention2 interleaved per-thread QK scales with QK-only quantization.

Use INT8 carriers for both precisions and INT32 dots. Query groups contain
four rows per 32-query warp and key groups contain 16 rows per 64-key tile.
Preserve Q/K centering, FP32 P/V operands, and FP16 PV partial sums.
"""

from functools import partial

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_residual_ablation as residual


def _quantize_per_thread(x, block_rows, group_width, limits):
  """Groups equal row offsets within each consecutive stripe of eight tokens."""
  *leading, length, channels = x.shape
  padded_length = length + (-length % block_rows)
  if padded_length != length:
    x = jnp.pad(x, [(0, 0)] * len(leading) + [(0, padded_length - length), (0, 0)])

  # Q uses {j, j+8, j+16, j+24} per warp. K uses adjacent pairs at
  # j, j+8, ..., j+56 for even j in each key tile.
  stripes = block_rows // 8
  groups = 8 // group_width
  grouped = x.reshape(
      *leading, padded_length // block_rows, stripes, groups, group_width, channels,
  ).swapaxes(-4, -3)

  def restore(rows):
    rows = rows.swapaxes(-4, -3).reshape(*leading, padded_length, rows.shape[-1])
    return rows[..., :length, :]

  terms = []
  for limit in limits:
    (codes, scale), = base._quantize(
        grouped, axis=(-3, -2, -1), limit=limit, dtype=jnp.int8, components=1,
    )
    terms.append((restore(codes), restore(jnp.broadcast_to(scale, (*codes.shape[:-1], 1)))))
    grouped = grouped - codes.astype(jnp.float32) * scale
  return tuple(terms)


def _attention_head(query, key, value, bias, keep, *, length, scale, limits, qk_dot):
  query_length, head_dim = query.shape
  query_tile = min(query_length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  blocks = keep.size // key_tile

  key_mean = jnp.where(keep[:, None], key, 0.0).sum(axis=0) / keep.sum()
  key = jnp.where(keep[:, None], key - key_mean, 0.0).reshape(blocks, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0)
  keep = keep.reshape(blocks, key_tile)
  key_terms = _quantize_per_thread(key, key_tile, 2, limits)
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
      # Padding added for the final block does not set the quantization scale.
      valid_query = start + jnp.arange(query_tile) < length
      centered_q = jnp.where(valid_query[:, None], centered_q, 0.0)
    q_terms = _quantize_per_thread(centered_q, 32, 1, limits)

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


def _attention(*, query, key, value, bias, mask, scale, limits, qk_dot) -> jax.Array:
  """Runs per-thread QK attention with the selected component limits."""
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
              limits=limits, qk_dot=qk_dot,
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


attention_int8_uncorrected = partial(_attention, limits=(127.0,), qk_dot=base._qk_dot)
attention_int8_corrected = partial(_attention, limits=(127.0, 127.0), qk_dot=base._qk_dot)
attention_int8_first_order = partial(
    _attention, limits=(127.0, 127.0), qk_dot=residual._qk_first_order,
)
attention_int4_uncorrected = partial(_attention, limits=(7.0,), qk_dot=base._qk_dot)
attention_int4_corrected = partial(_attention, limits=(7.0, 7.0), qk_dot=base._qk_dot)
attention_int4_first_order = partial(
    _attention, limits=(7.0, 7.0), qk_dot=residual._qk_first_order,
)
attention_int8_int4_corrected = partial(_attention, limits=(127.0, 7.0), qk_dot=base._qk_dot)
attention_int8_int4_first_order = partial(
    _attention, limits=(127.0, 7.0), qk_dot=residual._qk_first_order,
)
