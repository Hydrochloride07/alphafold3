"""QuaRot triangle attention with independent Q/K residual MSE gates."""

from contextvars import ContextVar
import math
from numbers import Real

import jax
import jax.numpy as jnp
import numpy as np

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_quarot as quarot
from mod.triattn import sageattention2pp_tile_residual as tile


RESIDUAL_LIMITS = {4: 7.0, 8: 127.0}


def _threshold(value):
  if isinstance(value, bool) or not isinstance(value, Real):
    raise ValueError('MSE cutoffs must be finite nonnegative numbers')
  value = float(value)
  if not math.isfinite(value) or value < 0:
    raise ValueError('MSE cutoffs must be finite nonnegative numbers')
  return value


def normalize_cutoffs(cutoffs):
  """Validates a global cutoff or an object keyed by padded capture length."""
  if cutoffs is None:
    return None
  if not isinstance(cutoffs, dict):
    return _threshold(cutoffs)
  result = {}
  for key, value in cutoffs.items():
    if isinstance(key, bool) or not isinstance(key, (str, int)):
      raise ValueError('MSE cutoff keys must be positive sequence lengths')
    length = int(key)
    if length <= 0 or length in result:
      raise ValueError('MSE cutoff keys must be unique positive sequence lengths')
    result[length] = _threshold(value)
  return result


def _cutoff_for_length(cutoffs, length):
  if isinstance(cutoffs, dict):
    if length not in cutoffs:
      raise ValueError(f'Missing MSE cutoff for sequence length {length}')
    return cutoffs[length]
  return cutoffs


def _matrices(query, rotation, seed):
  if rotation == 'identity':
    return None
  return jnp.asarray(quarot.rotation_matrices(
      rotation, seed, query.shape[-2], query.shape[-1], dtype=np.float32,
  ))


def _map_heads(run_head, heads, matrices):
  # A vmap would batch the gate predicates and evaluate both branches.
  if matrices is None:
    return jax.lax.map(lambda head: run_head(*head, None), heads)
  return jax.lax.map(lambda head: run_head(*head), (*heads, matrices))


def _prepare_query(query, matrix):
  centered, mean = quarot.center_query(query)
  return quarot.rotate_centered(centered, matrix), mean


def _prepare_keys(key, keep, matrix):
  centered = quarot.center_key(key, keep).reshape(-1, base._KEY_TILE, key.shape[-1])
  return centered, quarot.rotate_centered(centered, matrix)


def _residual(error, limit):
  # Symmetric INT4 values use the same portable INT8 carriers as the main term.
  residual, = base._quantize(
      error, axis=-1, limit=limit, dtype=jnp.int8, components=1,
  )
  return residual


def _gated_terms(x, valid, cutoff, limit):
  main, error, mse = tile._primary(x, valid)
  if cutoff is None:
    return main, _residual(error, limit), None

  def omit(error):
    return jnp.zeros(error.shape, jnp.int8), jnp.ones_like(error[..., :1])

  use_residual = mse > cutoff
  residual = jax.lax.cond(use_residual, lambda x: _residual(x, limit), omit, error)
  return main, residual, use_residual


def _add_residual(logits, q, k, use_residual):
  def add(logits):
    return logits + base._qk_dot((q,), (k,))

  if use_residual is None:
    return add(logits)
  return jax.lax.cond(use_residual, add, lambda x: x, logits)


def _attention_head(
    query, key, value, bias, matrix, *, keep, valid_query, cutoffs, limit, scale,
):
  query_tile = valid_query.shape[-1]
  key_tile = base._KEY_TILE
  q_cutoff, k_cutoff = cutoffs
  key, rotated_key = _prepare_keys(key, keep, matrix)
  value = jnp.where(keep[:, None], value, 0.0).reshape(key.shape)
  keep = keep.reshape(-1, key_tile)
  with jax.named_scope('k_residual_quantization'):
    key_main, key_residual, use_key = jax.lax.map(
        lambda block: _gated_terms(*block, k_cutoff, limit), (rotated_key, keep),
    )
  value_terms = base._quantize(
      value, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1,
  )

  def query_block(block_index):
    start = block_index * query_tile
    q = jax.lax.dynamic_slice_in_dim(query, start, query_tile)
    rotated_q, mean = _prepare_query(q, matrix)
    with jax.named_scope('q_residual_quantization'):
      q_main, q_residual, use_query = _gated_terms(
          rotated_q, valid_query[block_index], q_cutoff, limit,
      )

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        k_main = jax.tree.map(lambda x: x[index], key_main)
        k_residual = jax.tree.map(lambda x: x[index], key_residual)
        qk = base._qk_dot((q_main,), (k_main,))
        with jax.named_scope('k_residual_dot'):
          qk = _add_residual(qk, q_main, k_residual, use_key[index] if use_key is not None else None)
        with jax.named_scope('q_residual_dot'):
          qk = _add_residual(qk, q_residual, k_main, use_query)
        with jax.named_scope('q_mean_correction'):
          mean_correction = jnp.dot(mean, key[index].T, precision=jax.lax.Precision.HIGHEST)
        bias_tile = jax.lax.dynamic_slice(
            bias, (start, index * key_tile), (query_tile, key_tile),
        )
        logits = jnp.where(keep[index], (qk + mean_correction) * scale + bias_tile, -jnp.inf)
        next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
        safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
        previous_weight = jnp.exp(row_max - safe_max)
        weights = jnp.exp(logits - safe_max)
        p_terms = base._quantize(
            weights, axis=None, limit=base._PROBABILITY_RANGE,
            dtype=jnp.float32, components=1,
        )
        v_terms = jax.tree.map(lambda x: x[index], value_terms)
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
        jnp.zeros((query_tile, query.shape[-1]), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, keep.shape[0], key_block, initial)
    return numerator / denominator

  return jax.lax.map(query_block, jnp.arange(valid_query.shape[0])).reshape(query.shape)


def attention(
    *, query, key, value, bias, mask, scale, residual_bits=8, q_mse=None, k_mse=None,
    rotation='hadamard', rotation_seed=0,
) -> jax.Array:
  """Keeps each first-order residual if its post-rotation INT8 MSE exceeds its cutoff."""
  batch, length = query.shape[:2]
  if batch == 0 or length == 0:
    return jnp.empty_like(query)
  if residual_bits not in RESIDUAL_LIMITS:
    raise ValueError('Residual width must be 4 or 8 bits')
  cutoffs = tuple(_cutoff_for_length(normalize_cutoffs(spec), length) for spec in (q_mse, k_mse))
  matrices = _matrices(query, rotation, rotation_seed)
  query_tile, query_padding, key_padding = tile._sizes(length)
  valid_query = (jnp.arange(length + query_padding) < length).reshape(-1, query_tile)
  padded_bias = jnp.pad(
      bias[0].astype(jnp.float32), ((0, 0), (0, query_padding), (0, key_padding)),
  )
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_row(inputs):
    q, k, v, valid = inputs

    def attend():
      def run_head(q, k, v, b, matrix):
        return _attention_head(
            q, k, v, b, matrix, keep=valid, valid_query=valid_query,
            cutoffs=cutoffs, limit=RESIDUAL_LIMITS[residual_bits], scale=scale,
        )

      return _map_heads(run_head, (q, k, v, padded_bias), matrices)

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(jnp.any(valid), attend, all_masked)

  result = jax.lax.map(batch_row, (
      tile._head_major(query, query_padding), tile._head_major(key, key_padding),
      tile._head_major(value, key_padding), keep,
  ))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


def tile_scores(query, key, mask, *, rotation='hadamard', rotation_seed=0):
  """Returns post-rotation main INT8 MSE by (i, head, tile), with NaN for empty tiles."""
  batch, length, heads, head_dim = query.shape
  if length == 0:
    empty = jnp.empty((batch, heads, 0), jnp.float32)
    return empty, empty
  matrices = _matrices(query, rotation, rotation_seed)
  query_tile, query_padding, key_padding = tile._sizes(length)
  valid_query = (jnp.arange(length + query_padding) < length).reshape(-1, query_tile)
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_padding)))

  def batch_scores(inputs):
    q, k, valid = inputs
    k_valid = valid.reshape(-1, base._KEY_TILE)

    def head_scores(q, k, matrix):
      def query_score(block):
        q, valid = block
        rotated_q, _ = _prepare_query(q, matrix)
        return tile._primary(rotated_q, valid)[2]

      _, rotated_k = _prepare_keys(k, valid, matrix)
      q_scores = jax.lax.map(
          query_score, (q.reshape(-1, query_tile, head_dim), valid_query),
      )
      k_scores = jax.lax.map(lambda block: tile._primary(*block)[2], (rotated_k, k_valid))
      return q_scores, jnp.where(k_valid.any(axis=-1), k_scores, jnp.nan)

    def all_masked():
      return (
          jnp.full((heads, valid_query.shape[0]), jnp.nan, jnp.float32),
          jnp.full((heads, k_valid.shape[0]), jnp.nan, jnp.float32),
      )

    return jax.lax.cond(
        valid.any(), lambda: _map_heads(head_scores, (q, k), matrices), all_masked,
    )

  return jax.lax.map(batch_scores, (
      tile._head_major(query, query_padding), tile._head_major(key, key_padding), keep,
  ))


replay_kernel = ContextVar('quarot_gated_replay_kernel', default=attention)


def replay_attention(**inputs):
  """Applies CLI configuration when the verifier traces a fresh replayer."""
  return replay_kernel.get()(**inputs)
