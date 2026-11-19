"""Single-stage quantization ablations for SageAttention2++ (8+8).

The control is sageattention2pp:attention_uncorrected. Every entry point here
uses one operand component, with the same tiling, scales for PV, FP16 PV
rounding, mask, and output dtype as that control.
"""

from functools import partial

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base


def _attention_head(q, k, v, bias, keep, *, scale, quantize_qk, quantize_pv):
  query_length, head_dim = q.shape
  key_tile = base._KEY_TILE
  blocks = keep.size // key_tile
  query_tile = min(query_length, base._QUERY_TILE)
  precision = jax.lax.Precision.HIGHEST

  key_mean = jnp.where(keep[:, None], k, 0.0).sum(axis=0) / keep.sum()
  k = jnp.where(keep[:, None], k - key_mean, 0.0).reshape(blocks, key_tile, head_dim)
  v = jnp.where(keep[:, None], v, 0.0).reshape(blocks, key_tile, head_dim)
  keep = keep.reshape(blocks, key_tile)
  if quantize_qk:
    k_terms = base._quantize(k, axis=-1, limit=127.0, dtype=jnp.int8, components=1)

  # FP32 operands retain the same normalization and FP16 overflow bound
  # when the E4M3 conversion is bypassed.
  pv_dtype = jnp.float8_e4m3fn if quantize_pv else jnp.float32
  v_terms = base._quantize(
      v, axis=-2, limit=base._VALUE_RANGE, dtype=pv_dtype, components=1
  )

  def query_block(block_index):
    start = block_index * query_tile
    query = jax.lax.dynamic_slice_in_dim(q, start, query_tile)
    q_mean = query.mean(axis=0, keepdims=True)
    centered_q = query - q_mean
    if quantize_qk:
      q_terms = base._quantize(
          centered_q, axis=-1, limit=127.0, dtype=jnp.int8, components=1
      )

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        key = k[index].T
        if quantize_qk:
          qk = base._qk_dot(q_terms, jax.tree.map(lambda x: x[index], k_terms))
        else:
          qk = jnp.dot(centered_q, key, precision=precision)
        mean_correction = jnp.dot(q_mean, key, precision=precision)
        logits = (qk + mean_correction) * scale
        bias_tile = jax.lax.dynamic_slice(
            bias, (start, index * key_tile), (query_tile, key_tile)
        )
        logits = jnp.where(keep[index], logits + bias_tile, -jnp.inf)
        next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
        safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
        previous_weight = jnp.exp(row_max - safe_max)
        weights = jnp.exp(logits - safe_max)
        p_terms = base._quantize(
            weights, axis=None, limit=base._PROBABILITY_RANGE, dtype=pv_dtype,
            components=1,
        )
        pv = base._pv_dot(p_terms, jax.tree.map(lambda x: x[index], v_terms))
        return (
            next_max,
            denominator * previous_weight + weights.sum(axis=-1, keepdims=True),
            numerator * previous_weight + pv,
        )

      return jax.lax.cond(jnp.any(keep[index]), update, lambda x: x, state)

    initial = (
        jnp.full((query_tile, 1), -jnp.inf, dtype=jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, head_dim), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, blocks, key_block, initial)
    return numerator / denominator

  return jax.lax.map(query_block, jnp.arange(query_length // query_tile)).reshape(q.shape)


def _attention(*, query, key, value, bias, mask, scale, quantize_qk, quantize_pv):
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
              q, k, v, b, valid, scale=scale,
              quantize_qk=quantize_qk, quantize_pv=quantize_pv,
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


attention_no_qk = partial(_attention, quantize_qk=False, quantize_pv=True)
attention_no_pv = partial(_attention, quantize_qk=True, quantize_pv=False)
attention_no_qk_pv = partial(_attention, quantize_qk=False, quantize_pv=False)
