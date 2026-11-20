"""First-order per-thread INT8 attention with explicit per-i/head tile masks."""

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_per_thread_gated as gated
from mod.triattn import sageattention2pp_tile_residual as tile


def _terms(x, layout, use):
  main = gated._quantize(x, layout, 127.)
  def residual():
    return gated._quantize(x - main[0].astype(jnp.float32) * main[1], layout, 127.)
  extra = jax.lax.cond(use, residual, lambda: (jnp.zeros_like(main[0]), jnp.ones_like(main[1])))
  return main, extra


def head(q, k, v, bias, valid, q_valid, q_keep, k_keep, scale):
  """Returns FP32 output just before the wrapper's dtype conversion."""
  dim = q.shape[-1]
  qt, kt = q_valid.shape[-1], base._KEY_TILE
  k = tile._center_key(k, valid).reshape(-1, kt, dim)
  v = jnp.where(valid[:, None], v, 0.).reshape(k.shape)
  valid = valid.reshape(-1, kt)
  km, kr = jax.lax.map(lambda args: _terms(args[0], gated._KEY_LAYOUT, args[1]), (k, k_keep))
  vt = base._quantize(v, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1)

  def query_block(qi):
    start = qi * qt
    centered, mean = tile._center_query(jax.lax.dynamic_slice_in_dim(q, start, qt))
    qm, qr = _terms(jnp.where(q_valid[qi, :, None], centered, 0.), gated._QUERY_LAYOUT, q_keep[qi])

    def update(ki, state):
      def attend(state):
        maximum, denom, numer = state
        a, b = jax.tree.map(lambda x: x[ki], (km, kr))
        dot = base._qk_dot((qm,), (a,))
        dot = jax.lax.cond(k_keep[ki], lambda x: x + base._qk_dot((qm,), (b,)), lambda x: x, dot)
        dot = jax.lax.cond(q_keep[qi], lambda x: x + base._qk_dot((qr,), (a,)), lambda x: x, dot)
        shift = jnp.dot(mean, k[ki].T, precision=jax.lax.Precision.HIGHEST)
        logits = (dot + shift) * scale + jax.lax.dynamic_slice(bias, (start, ki * kt), (qt, kt))
        logits = jnp.where(valid[ki], logits, -jnp.inf)
        next_max = jnp.maximum(maximum, logits.max(axis=-1, keepdims=True))
        safe = jnp.where(jnp.isneginf(next_max), 0., next_max)
        prev = jnp.exp(maximum - safe)
        weights = jnp.exp(logits - safe)
        pt = base._quantize(weights, axis=None, limit=base._PROBABILITY_RANGE,
                            dtype=jnp.float32, components=1)
        pv = base._pv_dot(pt, jax.tree.map(lambda x: x[ki], vt))
        return next_max, denom * prev + weights.sum(axis=-1, keepdims=True), numer * prev + pv
      return jax.lax.cond(valid[ki].any(), attend, lambda x: x, state)

    initial = (jnp.full((qt, 1), -jnp.inf), jnp.zeros((qt, 1)), jnp.zeros((qt, dim)))
    _, denom, numer = jax.lax.fori_loop(0, len(k), update, initial)
    return numer / denom

  return jax.lax.map(query_block, jnp.arange(len(q_keep))).reshape(q.shape)


def masked_attention(*, query, key, value, bias, mask, scale, q_keep, k_keep):
  """Masks are supplied by the caller, shape [chunk, head, tile]."""
  batch, length, heads = query.shape[:3]
  if not batch or not length:
    return jnp.empty_like(query)
  qt, qp, kp = tile._sizes(length)
  if q_keep.shape != (batch, heads, (length + qp) // qt) or k_keep.shape != (
      batch, heads, (length + kp) // base._KEY_TILE):
    raise ValueError('Residual masks must match the chunk, heads and padded tile counts')
  q_valid = (jnp.arange(length + qp) < length).reshape(-1, qt)
  b = jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, qp), (0, kp)))
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, kp)))

  def row(inputs):
    q, k, v, valid, qm, km = inputs
    def attend():
      return jax.lax.map(lambda h: head(q[h], k[h], v[h], b[h], valid, q_valid,
                                       qm[h], km[h], scale), jnp.arange(heads))
    return jax.lax.cond(valid.any(), attend,
                        lambda: jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape))

  result = jax.lax.map(row, (tile._head_major(query, qp), tile._head_major(key, kp),
                            tile._head_major(value, kp), keep, q_keep, k_keep))
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


# The ordinary AF3 plugin contract carries no recycle, direction or global i.
# The replay adapter binds an explicitly indexed mask during JIT tracing.
from contextvars import ContextVar

prior_key_mask = ContextVar('prior_key_mask', default=None)


def attention(*, query, key, value, bias, mask, scale):
  kwargs = dict(query=query,key=key,value=value,bias=bias,mask=mask,scale=scale)
  prior = prior_key_mask.get()
  if prior is None:
    return gated.attention_int8_first_order(**kwargs)
  batch, length, heads = query.shape[:3]
  qt, qp, _ = tile._sizes(length)
  return masked_attention(**kwargs, q_keep=jnp.ones((batch, heads, (length+qp)//qt), bool),
                          k_keep=jnp.asarray(prior))
