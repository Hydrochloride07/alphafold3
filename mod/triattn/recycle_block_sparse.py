"""Replay whole-tile masks with floating or three-term INT8 QK and floating PV."""

from contextvars import ContextVar

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_per_thread_gated as gated
from mod.triattn import sageattention2pp_tile_residual as tile

# The AF3 plugin ABI has no recycle or outer-index argument.
replay_mask = ContextVar('recycle_block_sparse_mask', default=None)


def _terms(x, layout):
  primary = gated._quantize(x, layout, 127.)
  residual = x - primary[0].astype(jnp.float32) * primary[1]
  return primary, gated._quantize(residual, layout, 127.)


def _head(q, k, v, bias, valid, keep, scale, qt, kt, int8, length):
  dim = q.shape[-1]
  if int8:
    k = tile._center_key(k, valid)
  k = k.reshape(-1, kt, dim)
  v = jnp.where(valid[:, None], v, 0.).reshape(k.shape)
  valid = valid.reshape(-1, kt)
  if int8:
    km, kr = jax.lax.map(lambda x: _terms(x, gated._KEY_LAYOUT), k)
    vt = base._quantize(v, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1)

  def query_block(qi):
    start = qi * qt
    query = jax.lax.dynamic_slice_in_dim(q, start, qt)
    if int8:
      centered, mean = tile._center_query(query)
      centered = jnp.where((start + jnp.arange(qt) < length)[:, None], centered, 0.)
      qm, qr = _terms(centered, gated._QUERY_LAYOUT)

    def visit(ki, state):
      def attend(state):
        maximum, denom, numer, count = state
        if int8:
          a, b = jax.tree.map(lambda x: x[ki], (km, kr))
          dot = base._qk_dot((qm,), (a,))
          dot = dot + base._qk_dot((qm,), (b,))
          dot = dot + base._qk_dot((qr,), (a,))
          dot = dot + jnp.dot(mean, k[ki].T, precision=jax.lax.Precision.HIGHEST)
        else:
          dot = jnp.dot(query, k[ki].T, precision=jax.lax.Precision.HIGHEST)
        bias_tile = jax.lax.dynamic_slice(bias, (start, ki * kt), (qt, kt))
        logits = jnp.where(valid[ki], dot * scale + bias_tile, -jnp.inf)
        next_max = jnp.maximum(maximum, logits.max(axis=-1, keepdims=True))
        previous = jnp.exp(maximum - next_max)
        weights = jnp.exp(logits - next_max)
        if int8:
          pt = base._quantize(weights, axis=None, limit=base._PROBABILITY_RANGE,
                              dtype=jnp.float32, components=1)
          pv = base._pv_dot(pt, jax.tree.map(lambda x: x[ki], vt))
        else:
          pv = jnp.dot(weights, v[ki], precision=jax.lax.Precision.HIGHEST)
        return (next_max, denom * previous + weights.sum(axis=-1, keepdims=True),
                numer * previous + pv, count + 1)

      # Keep this predicate scalar. Batching it with vmap would execute both branches.
      return jax.lax.cond(keep[qi, ki] & valid[ki].any(), attend, lambda x: x, state)

    initial = (jnp.full((qt, 1), -jnp.inf), jnp.zeros((qt, 1)), jnp.zeros((qt, dim)),
               jnp.int32(0))
    _, denom, numer, count = jax.lax.fori_loop(0, len(k), visit, initial)
    return numer / denom, count

  out, counts = jax.lax.map(query_block, jnp.arange(len(keep)))
  return out.reshape(q.shape), counts


def apply_with_counts(*, query, key, value, bias, mask, scale, keep_tiles=None,
                      q_tile=128, k_tile=64, int8=False):
  """Uses keep_tiles[I,H,Q,K] and returns output and branch visits[I,H,Q]."""
  batch, length, heads = query.shape[:3]
  if not batch or not length:
    return jnp.empty_like(query), jnp.zeros((batch, heads, 0), jnp.int32)
  if min(q_tile, k_tile) <= 0 or (int8 and (q_tile, k_tile) != (128, 64)):
    raise ValueError('INT8 requires Q128 x K64 and tile sizes must be positive')
  qt, kt = min(length, q_tile), k_tile
  qp, kp = -length % qt, -length % kt
  nq, nk = (length + qp) // qt, (length + kp) // kt
  shape = (batch, heads, nq, nk)
  if keep_tiles is None:
    keep_tiles = jnp.ones(shape, bool)
  if keep_tiles.shape != shape or keep_tiles.dtype != jnp.bool_:
    raise ValueError(f'Expected boolean keep_tiles with shape {shape}')
  padded_bias = jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, qp), (0, kp)))
  valid = jnp.pad(mask[:, 0, 0], ((0, 0), (0, kp)))

  def batch_row(inputs):
    q, k, v, key_valid, selected = inputs
    nonempty = key_valid.reshape(nk, kt).any(axis=-1)
    # Match the dense fallback contract even if a caller supplied a stale mask.
    selected = jnp.where((selected & nonempty).any(axis=-1, keepdims=True), selected, True)

    def attend():
      return jax.lax.map(
          lambda args: _head(*args[:4], key_valid, args[4], scale, qt, kt, int8, length),
          (q, k, v, padded_bias, selected),
      )

    def all_masked():
      return (jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape),
              jnp.zeros((heads, nq), jnp.int32))

    return jax.lax.cond(key_valid.any(), attend, all_masked)

  out, counts = jax.lax.map(batch_row, (tile._head_major(query, qp), tile._head_major(key, kp),
                                       tile._head_major(value, kp), valid, keep_tiles))
  return out[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype), counts


def _attention(int8, **kwargs):
  binding = replay_mask.get()
  if binding is None:
    return apply_with_counts(**kwargs, int8=int8)[0]
  keep, qt, kt = binding
  return apply_with_counts(**kwargs, keep_tiles=keep, q_tile=qt, k_tile=kt, int8=int8)[0]


def attention(*, query, key, value, bias, mask, scale):
  return _attention(True, query=query, key=key, value=value, bias=bias, mask=mask, scale=scale)


def attention_float(*, query, key, value, bias, mask, scale):
  return _attention(False, query=query, key=key, value=value, bias=bias, mask=mask, scale=scale)
