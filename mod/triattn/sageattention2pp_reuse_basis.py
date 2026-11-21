"""Reuse quantized Q/K and their product from a registered earlier recycle."""

from contextvars import ContextVar
from functools import partial

import jax
import jax.numpy as jnp
from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_tile_residual as fallback

replay_basis = ContextVar('triattn_replay_basis', default=None)


def _geometry(length):
  qt, qp, kp = fallback._sizes(length)
  return qt, base._KEY_TILE, qp, kp


def _keep(mask, kp):
  return jnp.pad(mask[:, 0, 0], ((0, 0), (0, kp)))


def _center_keys(key, mask):
  return jax.vmap(
    lambda heads, keep: jax.vmap(fallback._center_key, (0, None))(heads, keep)
  )(key, mask)


def _quantize(x, bits):
  return base._quantize(
    x, axis=-1, limit=float((1 << (bits - 1)) - 1), dtype=jnp.int8, components=1
  )[0]


def _decode(term):
  integer, step = term
  return integer.astype(jnp.float32) * step


@partial(jax.jit, static_argnames=('cache_precision', 'base_bits'))
def prepare(query, key, mask, *, cache_precision='fp32', base_bits=8):
  """Materialize the history-only state once, before any target is evaluated."""
  length = query.shape[1]
  qt, kt, qp, kp = _geometry(length)
  valid = _keep(mask, kp)
  q = _quantize(fallback._head_major(query, qp), base_bits)
  k = _quantize(_center_keys(fallback._head_major(key, kp), valid), base_bits)

  def product(q_int, q_step, k_int, k_step):
    # No query centering, so the current round needs no Q-mean dot product.
    acc = jnp.dot(q_int, k_int.T, preferred_element_type=jnp.int32)
    prec = jnp.float32 if cache_precision == 'fp32' else jnp.float16
    return (acc.astype(jnp.float32) * q_step * k_step.T).astype(prec)

  cache = jax.vmap(jax.vmap(product))(*q, *k)
  batch, heads = cache.shape[:2]
  cache = cache.reshape(batch, heads, (length + qp) // qt, qt, (length + kp) // kt, kt)
  return q, k, cache.transpose(0, 1, 2, 4, 3, 5)


def deltas(query, key, mask, basis):
  _, _, qp, kp = _geometry(query.shape[1])
  q, k, _ = basis
  keep = _keep(mask, kp)
  return (
    fallback._head_major(query, qp) - _decode(q),
    _center_keys(fallback._head_major(key, kp), keep) - _decode(k),
  )


def _head(
  dq, dk, fixed_q, fixed_k, cached, value, bias, keep, scale, bits, cross, fold
):
  qt, kt = cached.shape[-2:]
  nq, nk = cached.shape[:2]
  d = dq.shape[-1]
  dq = dq.reshape(nq, qt, d)
  dk = dk.reshape(nk, kt, d)
  qb = tuple(x.reshape(nq, qt, -1) for x in fixed_q)
  kb = tuple(x.reshape(nk, kt, -1) for x in fixed_k)
  q_delta, k_delta = _quantize(dq, bits), _quantize(dk, bits)
  q_right = _quantize(_decode(qb) + dq, 8) if fold == 'query' else qb
  k_right = _quantize(_decode(kb) + dk, 8) if fold == 'key' else kb
  value = jnp.where(keep[:, None], value, 0.0).reshape(nk, kt, d)
  values = base._quantize(
    value, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1
  )
  keep = keep.reshape(nk, kt)

  def query_block(index):
    def key_block(j, state):
      def update(state):
        maximum, denominator, numerator = state
        q1 = jax.tree.map(lambda x: x[index], q_delta)
        k1 = jax.tree.map(lambda x: x[j], k_delta)
        qk = cached[index, j].astype(jnp.float32)
        q_live = jax.tree.map(lambda x: x[index], q_right)
        k_live = jax.tree.map(lambda x: x[j], k_right)
        qk = qk + base._qk_dot((q_live,), (k1,)) + base._qk_dot((q1,), (k_live,))
        if cross:
          qk = qk + base._qk_dot((q1,), (k1,))
        b = jax.lax.dynamic_slice(bias, (index * qt, j * kt), (qt, kt))
        logits = jnp.where(keep[j], qk * scale + b, -jnp.inf)
        next_maximum = jnp.maximum(maximum, logits.max(axis=-1, keepdims=True))
        safe_maximum = jnp.where(jnp.isfinite(next_maximum), next_maximum, 0.0)
        previous = jnp.exp(maximum - safe_maximum)
        weights = jnp.exp(logits - safe_maximum)
        probabilities = base._quantize(
          weights,
          axis=None,
          limit=base._PROBABILITY_RANGE,
          dtype=jnp.float32,
          components=1,
        )
        tile_values = jax.tree.map(lambda x: x[j], values)
        return (
          next_maximum,
          denominator * previous + weights.sum(axis=-1, keepdims=True),
          numerator * previous + base._pv_dot(probabilities, tile_values),
        )

      return jax.lax.cond(keep[j].any(), update, lambda x: x, state)

    initial = (jnp.full((qt, 1), -jnp.inf), jnp.zeros((qt, 1)), jnp.zeros((qt, d)))
    _, denominator, numerator = jax.lax.fori_loop(0, nk, key_block, initial)
    return numerator / denominator

  return jax.lax.map(query_block, jnp.arange(nq)).reshape(nq * qt, d)


def apply(
  *,
  query,
  key,
  value,
  bias,
  mask,
  scale,
  basis,
  residual_bits=8,
  cross=False,
  bound=None,
  fold=None,
):
  """Apply historical basis state; optionally fall back for large current drift."""
  length = query.shape[1]
  qt, _, qp, kp = _geometry(length)
  q, k, cached = basis
  dq, dk = deltas(query, key, mask, basis)
  keep = _keep(mask, kp)
  v = fallback._head_major(value, kp)
  b = jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, qp), (0, kp)))
  current_q, current_k = (
    fallback._head_major(query, qp),
    fallback._head_major(key, kp),
  )
  qvalid = (jnp.arange(length + qp) < length).reshape(-1, qt)

  def row(inputs):
    a, c, q0, k0, logits, values, valid, q_now, k_now = inputs

    def attend():
      def head(inputs):
        aq, ck, qh, kh, prior, vh, bh, xq, xk = inputs

        def reuse():
          return _head(
            aq, ck, qh, kh, prior, vh, bh, valid, scale, residual_bits, cross, fold
          )

        if bound is None:
          return reuse()
        change = (
          scale
          * jnp.max(jnp.linalg.norm(aq, axis=-1))
          * jnp.max(jnp.where(valid, jnp.linalg.norm(ck, axis=-1), 0.0))
        )
        return jax.lax.cond(
          change <= bound,
          reuse,
          lambda: fallback._attention_head(
            xq, xk, vh, bh, valid, qvalid, (0.0, 0.0), scale
          ),
        )

      return jax.lax.map(head, (a, c, q0, k0, logits, values, b, q_now, k_now))

    return jax.lax.cond(
      valid.any(),
      attend,
      lambda: jnp.broadcast_to(values[:, :length].mean(axis=1, keepdims=True), a.shape),
    )

  out = jax.lax.map(row, (dq, dk, q, k, cached, v, keep, current_q, current_k))
  return out[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


def attention(**operands):
  """Replay plugin using explicitly bound state. Missing history uses the baseline."""
  state = replay_basis.get()
  return fallback.attention(**operands) if state is None else apply(**operands, **state)
