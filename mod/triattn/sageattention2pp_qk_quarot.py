"""Fixed signed Hadamard rotation for per-token INT8 triangle attention."""

from contextvars import ContextVar

import jax
import jax.numpy as jnp
import numpy as np

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_residual_ablation as baseline


ROTATIONS = ('identity', 'hadamard')
COMPENSATIONS = ('both', 'k', 'q', 'none')


def rotation_signs(seed, num_heads=4, head_dim=32):
  """Draws binary signs in head-major order with NumPy PCG64."""
  rng = np.random.Generator(np.random.PCG64(seed))
  return 2 * rng.integers(0, 2, size=(num_heads, head_dim), dtype=np.int8) - 1


def rotation_matrices(rotation, seed, num_heads=4, head_dim=32, *, dtype=np.float64):
  """Returns the row-vector matrices D_h H / sqrt(head_dim) on the host."""
  if rotation == 'identity':
    return np.broadcast_to(np.eye(head_dim, dtype=dtype), (num_heads, head_dim, head_dim))
  if rotation != 'hadamard':
    raise ValueError(f'Unknown rotation: {rotation!r}')
  if head_dim <= 0 or head_dim & (head_dim - 1):
    raise ValueError('Signed Hadamard rotation needs a positive power-of-two head width')
  hadamard = np.ones((1, 1), dtype=np.int8)
  while hadamard.shape[0] < head_dim:
    hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
  signs = rotation_signs(seed, num_heads, head_dim)
  return (signs[..., None] * hadamard / np.sqrt(head_dim)).astype(dtype)


def center_query(query):
  q_mean = query.mean(axis=0, keepdims=True)
  return query - q_mean, q_mean


def center_key(key, keep):
  key_mean = jnp.where(keep[:, None], key, 0.0).sum(axis=0) / keep.sum()
  return jnp.where(keep[:, None], key - key_mean, 0.0)


def rotate_centered(x, matrix):
  """Uses FP32 for the explicit rotation; None bypasses the transform."""
  if matrix is None:
    return x
  with jax.named_scope('quarot_rotation'):
    return jnp.dot(
        x.astype(jnp.float32), jnp.asarray(matrix, dtype=jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )


def qk_components(compensation):
  """Returns the respective number of quantized Q and K components."""
  if compensation not in COMPENSATIONS:
    raise ValueError(f'Unknown compensation: {compensation!r}')
  return 1 + (compensation in ('both', 'q')), 1 + (compensation in ('both', 'k'))


def quantize_centered(centered, matrix, components):
  return base._quantize(
      rotate_centered(centered, matrix), axis=-1, limit=127.0, dtype=jnp.int8,
      components=components,
  )


def logit_tile(q_terms, k_terms, q_mean, key, bias, keep, *, scale, compensation):
  """Computes one masked logit tile with the mean correction in original coordinates."""
  if compensation == 'both':
    qk = baseline._qk_first_order(q_terms, k_terms)
  else:
    qk = base._qk_dot(q_terms, k_terms)
  with jax.named_scope('q_mean_correction'):
    mean_correction = jnp.dot(q_mean, key.T, precision=jax.lax.Precision.HIGHEST)
  return jnp.where(keep, (qk + mean_correction) * scale + bias, -jnp.inf)


def _attention_head(query, key, value, bias, keep, *, scale, matrix, compensation):
  query_length, head_dim = query.shape
  query_tile = min(query_length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  blocks = keep.size // key_tile
  q_components, k_components = qk_components(compensation)

  key = center_key(key, keep).reshape(blocks, key_tile, head_dim)
  value = jnp.where(keep[:, None], value, 0.0)
  keep = keep.reshape(blocks, key_tile)
  key_terms = quantize_centered(key, matrix, k_components)
  value_terms = base._quantize(
      value.reshape(blocks, key_tile, head_dim),
      axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1,
  )

  def query_block(block_index):
    start = block_index * query_tile
    q = jax.lax.dynamic_slice_in_dim(query, start, query_tile)
    q_centered, q_mean = center_query(q)
    q_terms = quantize_centered(q_centered, matrix, q_components)

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        k_terms = jax.tree.map(lambda x: x[index], key_terms)
        v_terms = jax.tree.map(lambda x: x[index], value_terms)
        bias_tile = jax.lax.dynamic_slice(
            bias, (start, index * key_tile), (query_tile, key_tile)
        )
        logits = logit_tile(
            q_terms, k_terms, q_mean, key[index], bias_tile, keep[index],
            scale=scale, compensation=compensation,
        )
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
        jnp.full((query_tile, 1), -jnp.inf, dtype=jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, head_dim), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, blocks, key_block, initial)
    return numerator / denominator

  indices = jnp.arange(query_length // query_tile)
  return jax.lax.map(query_block, indices).reshape(query.shape)


def attention(
    *, query, key, value, bias, mask, scale, rotation='hadamard',
    rotation_seed=0, compensation='both',
) -> jax.Array:
  """Runs triangle attention with a fixed rotation shared by Q and K."""
  batch, length, num_heads, head_dim = query.shape
  if batch == 0 or length == 0:
    return jnp.empty_like(query)
  matrices = None
  if rotation != 'identity':
    matrices = jnp.asarray(
        rotation_matrices(rotation, rotation_seed, num_heads, head_dim, dtype=np.float32)
    )
  matrix_axis = None if matrices is None else 0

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
          lambda q, k, v, b, matrix: _attention_head(
              q, k, v, b, valid, scale=scale, matrix=matrix, compensation=compensation,
          ),
          in_axes=(0, 0, 0, 0, matrix_axis),
      )(q, k, v, padded_bias, matrices)

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(jnp.any(valid), attend, all_masked)

  result = jax.lax.map(batch_row, (
      head_major(query, query_padding), head_major(key, key_padding),
      head_major(value, key_padding), keep,
  ))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


replay_kernel = ContextVar('replay_kernel', default=attention)


def replay_attention(**inputs):
  """Applies CLI configuration when the verifier traces a fresh replayer."""
  return replay_kernel.get()(**inputs)
