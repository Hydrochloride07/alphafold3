"""CPU FP64 oracle replay of experiment 3's query-tile key-tile union.

This full-shape JAX callback validates the frozen kernel contract. Its host
sorting and probability computation are included for accuracy reproduction.
It supplies no GPU performance evidence.
"""

import os

import jax
import numpy as np


def _host_replay(query, key, value, bias, mask, *, scale, threshold):
  query, key, value, bias, mask = map(np.asarray, (query, key, value, bias, mask))
  result = np.empty(query.shape, dtype=query.dtype)
  for i in range(query.shape[0]):
    keys = np.flatnonzero(mask[i, 0, 0])
    for head in range(query.shape[2]):
      values = value[i, :, head].astype(np.float64)
      if not keys.size:
        result[i, :, head] = values.mean(axis=0)
        continue
      values = values[keys]
      shared_mean = values.mean(axis=0)
      key_head = key[i, keys, head].astype(np.float64)
      for start in range(0, query.shape[1], 128):
        stop = min(start + 128, query.shape[1])
        logits = query[i, start:stop, head].astype(np.float64) @ key_head.T
        logits *= scale
        logits += bias[0, head, start:stop].astype(np.float64)[:, keys]
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        order = np.argsort(-p, axis=1, kind='stable')
        cumulative = np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
        budgets = np.minimum((cumulative < threshold).sum(axis=1) + 1, len(keys))
        ranks = np.arange(len(keys))[None, :]
        needed_tiles = np.unique((keys[order] // 64)[ranks < budgets[:, None]])
        retained = np.isin(keys // 64, needed_tiles)
        weights = p[:, retained]
        mass = weights.sum(axis=1)
        result[i, start:stop, head] = (
            weights @ values[retained] + (1 - mass[:, None]) * shared_mean)
  return result


def attention(*, query, key, value, bias, mask, scale):
  threshold = float(os.environ.get('AF3_TOPK_EXP3_MASS', '0.99'))
  if threshold not in (0.95, 0.99):
    raise ValueError('AF3_TOPK_EXP3_MASS must be 0.95 or 0.99')

  def replay(q, k, v, b, m):
    return _host_replay(q, k, v, b, m, scale=float(scale), threshold=threshold)

  return jax.pure_callback(
      replay, jax.ShapeDtypeStruct(query.shape, query.dtype),
      query, key, value, bias, mask)
