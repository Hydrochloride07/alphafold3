"""Top-k support-set PV with shared-mean compensation (experiment 2 candidate kernel).

Implements the experiment-2 output
    out = U + eps * mean(V_valid),
    U = sum_{k in S_K} p_k V_k,  eps = 1 - sum_{k in S_K} p_k,
with ``mean(V_valid)`` computed once per ``(i, head)`` and shared across queries,
``S_K`` = stochastic-free top-``K`` keys of the full FP64-equivalent softmax with
ties broken toward the smaller key index.  Computed in FP32 and written back in
the input dtype (BF16 on replay), matching the gate's FP64 reference.

``eps = 0`` (K >= valid keys) returns ``U`` exactly; an all-masked ``i`` returns
the broadcast whole-axis ``mean(V)``.  This module is the formal
``--triangle_attention_kernel=mod.triattn.topk_exp2_pv:attention`` candidate used
to exercise the full-shape single-call contract of ``verify.py``.  The primary
experiment-2 evidence (``analysis/triattn/results/topk-five/exp2``) is the
offline same-gate scoring; this kernel reproduces the ``mean_comp`` variant.

Override defaults with ``AF3_TOPK_EXP2_K`` (default 64) and
``AF3_TOPK_EXP2_METHOD`` (``u`` | ``renorm`` | ``mean_comp``, default
``mean_comp``); ``AF3_TOPK_EXP2_BF16`` = ``0`` disables the BF16 write-back.
"""

import os

import jax
import jax.numpy as jnp


def _config():
  k = int(os.environ.get('AF3_TOPK_EXP2_K', '64'))
  method = os.environ.get('AF3_TOPK_EXP2_METHOD', 'mean_comp')
  writeback = os.environ.get('AF3_TOPK_EXP2_BF16', '1') != '0'
  if method not in ('u', 'renorm', 'mean_comp'):
    raise ValueError(f'Unknown AF3_TOPK_EXP2_METHOD={method!r}')
  return k, method, writeback


def _head(query, key, value, bias, valid, scale, k, method):
  """query/key/value [N, D], bias [N, N], valid [N] bool -> [N, D] FP32."""
  n, d = query.shape
  q = query.astype(jnp.float32)
  kk = key.astype(jnp.float32)
  v = value.astype(jnp.float32)
  finite = jnp.where(valid, 0.0, -jnp.inf)
  logits = jnp.dot(q, kk.T) * jnp.float32(scale) + bias.astype(jnp.float32)
  logits = logits + finite[None, :]
  nvalid = jnp.sum(valid)
  row_max = jnp.max(logits, axis=-1, keepdims=True)
  row_max = jnp.where(jnp.isfinite(row_max), row_max, 0.0)
  weights = jnp.where(valid[None, :], jnp.exp(logits - row_max), 0.0)
  denom = jnp.sum(weights, axis=-1, keepdims=True)
  p = jnp.where(denom > 0.0, weights / jnp.where(denom > 0.0, denom, 1.0), 0.0)
  # Tie-break toward the smaller key index: subtract an index-scaled epsilon.
  index = jnp.arange(n, dtype=jnp.float32)
  ranked = p - index[None, :] * jnp.float32(1e-30)
  take = min(int(k), int(n))
  _, idx = jax.lax.top_k(ranked, take)
  pk = jnp.take_along_axis(p, idx, axis=-1)
  mass = jnp.sum(pk, axis=-1)
  eps = 1.0 - mass
  valid_f = valid.astype(jnp.float32)[:, None]
  count = jnp.maximum(jnp.sum(valid_f), 1.0)
  mean_valid = jnp.sum(v * valid_f, axis=0) / count
  mean_axis = jnp.mean(v, axis=0)

  def accumulate(carry, step):
    weight = pk[:, step][:, None]
    gathered = v[idx[:, step]]
    return carry + weight * gathered, None

  U, _ = jax.lax.scan(accumulate, jnp.zeros((n, d), jnp.float32), jnp.arange(take))
  if method == 'u':
    out = U
  elif method == 'renorm':
    out = U / jnp.where(mass > 0.0, mass, 1.0)[:, None]
  else:
    out = U + eps[:, None] * mean_valid[None, :]
  out = jnp.where(nvalid > 0, out, jnp.broadcast_to(mean_axis, out.shape))
  return out


def _event(query, key, value, bias, mask, scale, k, method):
  """query/key/value [N, H, D], bias [H, N, N], mask [N] -> [N, H, D]."""
  query = jnp.transpose(query, (1, 0, 2))
  key = jnp.transpose(key, (1, 0, 2))
  value = jnp.transpose(value, (1, 0, 2))
  out = jax.vmap(_head, in_axes=(0, 0, 0, 0, None, None, None, None))(
      query, key, value, bias, mask, scale, k, method,
  )
  return jnp.transpose(out, (1, 0, 2))


def attention(*, query, key, value, bias, mask, scale):
  k, method, writeback = _config()
  batch, length = query.shape[:2]
  out_dtype = query.dtype
  mask2d = mask[:, 0, 0, :]
  if batch == 0 or length == 0:
    return jnp.zeros_like(query)
  result = jax.vmap(_event, in_axes=(0, 0, 0, None, 0, None, None, None))(
      query.astype(jnp.float32), key.astype(jnp.float32), value.astype(jnp.float32),
      bias[0].astype(jnp.float32), mask2d, float(scale), k, method,
  )
  return result.astype(out_dtype) if writeback else result
