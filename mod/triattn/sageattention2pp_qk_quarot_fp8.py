"""QuaRot triangle attention with one FP8 E4M3FN QK term."""

from contextvars import ContextVar

import jax
import jax.numpy as jnp
import numpy as np

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_quarot as quarot
from mod.triattn import sageattention2pp_tile_residual as tile


FP8_DTYPE = jnp.dtype(jnp.float8_e4m3fn)
FP8_LIMIT = float(jnp.finfo(FP8_DTYPE).max)


def quantize_fp8(x):
  """Returns symmetric, per-token E4M3FN codes and FP32 reconstruction scales."""
  x = x.astype(jnp.float32)
  scale = jnp.max(jnp.abs(x), axis=-1, keepdims=True) / FP8_LIMIT
  scale = jnp.where(scale > 0.0, scale, 1.0)
  codes = jnp.clip(x / scale, -FP8_LIMIT, FP8_LIMIT).astype(FP8_DTYPE)
  return codes, scale


def qk_dot(q_term, k_term):
  """Multiplies FP8 values via a portable FP32 dot and applies both scales."""
  q_codes, q_scale = q_term
  k_codes, k_scale = k_term
  with jax.named_scope('qk_fp8_dot'):
    dot = jnp.dot(
        q_codes.astype(jnp.float32), k_codes.astype(jnp.float32).T,
        precision=jax.lax.Precision.HIGHEST,
    )
    return dot * q_scale * k_scale.T


def _attention_head(query, key, value, bias, keep, *, matrix, scale):
  query_length, head_dim = query.shape
  query_tile = min(query_length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  key_blocks = keep.size // key_tile
  key = quarot.center_key(key, keep).reshape(key_blocks, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0).reshape(key.shape)
  keep = keep.reshape(key_blocks, key_tile)
  rotated_key = quarot.rotate_centered(key, matrix)
  with jax.named_scope('k_fp8_quantization'):
    key_terms = quantize_fp8(rotated_key)
  value_terms = base._quantize(
      value, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1,
  )

  def query_block(block_index):
    start = block_index * query_tile
    q = jax.lax.dynamic_slice_in_dim(query, start, query_tile)
    q_centered, q_mean = quarot.center_query(q)
    rotated_q = quarot.rotate_centered(q_centered, matrix)
    with jax.named_scope('q_fp8_quantization'):
      q_term = quantize_fp8(rotated_q)

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        k_term = jax.tree.map(lambda x: x[index], key_terms)
        v_terms = jax.tree.map(lambda x: x[index], value_terms)
        with jax.named_scope('q_mean_correction'):
          mean_correction = jnp.dot(
              q_mean, key[index].T, precision=jax.lax.Precision.HIGHEST,
          )
        bias_tile = jax.lax.dynamic_slice(
            bias, (start, index * key_tile), (query_tile, key_tile),
        )
        logits = (qk_dot(q_term, k_term) + mean_correction) * scale
        logits = jnp.where(keep[index], logits + bias_tile, -jnp.inf)
        next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
        safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
        previous_weight = jnp.exp(row_max - safe_max)
        weights = jnp.exp(logits - safe_max)
        p_terms = base._quantize(
            weights, axis=None, limit=base._PROBABILITY_RANGE,
            dtype=jnp.float32, components=1,
        )
        with jax.named_scope('pv_accumulation'):
          pv = base._pv_dot(p_terms, v_terms)
        return (
            next_max,
            denominator * previous_weight + weights.sum(axis=-1, keepdims=True),
            numerator * previous_weight + pv,
        )

      return jax.lax.cond(jnp.any(keep[index]), update, lambda x: x, state)

    initial = (
        jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, head_dim), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, key_blocks, key_block, initial)
    return numerator / denominator

  blocks = jnp.arange(query_length // query_tile)
  return jax.lax.map(query_block, blocks).reshape(query.shape)


def attention(*, query, key, value, bias, mask, scale, rotation='identity', rotation_seed=0):
  """Runs one-term QK with per-token FP8 codes in each head."""
  batch, length, heads, head_dim = query.shape
  if batch == 0 or length == 0:
    return jnp.empty_like(query)
  matrices = None
  if rotation != 'identity':
    matrices = jnp.asarray(
        quarot.rotation_matrices(rotation, rotation_seed, heads, head_dim, dtype=np.float32),
    )
  matrix_axis = None if matrices is None else 0
  _, query_padding, key_padding = tile._sizes(length)
  padded_bias = jnp.pad(
      bias[0].astype(jnp.float32), ((0, 0), (0, query_padding), (0, key_padding)),
  )
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_row(inputs):
    q, k, v, valid = inputs

    def attend():
      return jax.vmap(
          lambda q, k, v, b, matrix: _attention_head(
              q, k, v, b, valid, matrix=matrix, scale=scale,
          ),
          in_axes=(0, 0, 0, 0, matrix_axis),
      )(q, k, v, padded_bias, matrices)

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(jnp.any(valid), attend, all_masked)

  result = jax.lax.map(batch_row, (
      tile._head_major(query, query_padding), tile._head_major(key, key_padding),
      tile._head_major(value, key_padding), keep,
  ))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


replay_kernel = ContextVar('quarot_fp8_replay_kernel', default=attention)


def replay_attention(**inputs):
  """Applies CLI configuration when the verifier traces a fresh replayer."""
  return replay_kernel.get()(**inputs)
