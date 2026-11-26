"""Online QK compensation gates with scalar per-tile dot branches."""

from dataclasses import dataclass
import json
import os

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_tile_residual as tiled
from mod.triattn import shared_bias_order

CONFIG_ENV = 'AF3_TRIATTN_COARSE_GATE'
SCORE_NAMES = ('valid', 'first', 'q_mse', 'k_mse', 'mass', 'q_risk', 'k_risk', 'oracle', 'key_tile')


@dataclass(frozen=True)
class Config:
  mode: str = 'full'
  order: str = 'natural'
  q_threshold: float | None = None
  k_threshold: float | None = None

  def __post_init__(self):
    if self.mode not in ('full', 'mse', 'mass', 'risk', 'oracle'):
      raise ValueError(f'Unsupported compensation mode {self.mode}')
    if self.order not in ('natural', 'bias'):
      raise ValueError(f'Unsupported key order {self.order}')
    if self.mode == 'full' and (self.q_threshold is not None or self.k_threshold is not None):
      raise ValueError('Full compensation does not use thresholds')
    for cut in (self.q_threshold, self.k_threshold):
      if cut is not None and not (0 <= cut < float('inf')):
        raise ValueError('Thresholds must be finite and nonnegative')


def _terms(x, valid, needs_mse):
  if needs_mse:
    main, error, mse = tiled._primary(x, valid)
    return main, tiled._quantize(error), mse
  return *base._quantize(x, axis=-1, limit=127.0, dtype=jnp.int8, components=2), None


def _head(q, k, v, bias, keep, q_valid, order, *, scale, config, observe, count_dots):
  channels = q.shape[-1]
  query_tile = q_valid.shape[-1]
  key_tile = base._KEY_TILE
  precision = jax.lax.Precision.HIGHEST
  centered_k = tiled._center_key(k, keep)
  k = centered_k.reshape(-1, key_tile, channels)
  v = jnp.where(keep[:, None], v, 0.0).reshape(k.shape)
  flat_keep = keep
  keep = keep.reshape(-1, key_tile)
  masses = observe or config.mode in ('mass', 'risk')
  mse_scores = observe or config.mode in ('mse', 'risk')
  oracle_scores = observe or config.mode == 'oracle'
  k_main, k_residual, k_mse = jax.vmap(lambda x, valid: _terms(x, valid, mse_scores))(k, keep)
  value_terms = base._quantize(v, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float32, components=1)
  if observe:
    empty_stats = jnp.zeros((len(SCORE_NAMES),), dtype=jnp.float32)
  elif count_dots:
    empty_stats = jnp.zeros((3,), dtype=jnp.int32)
  else:
    empty_stats = None

  def query_block(block):
    start = block * query_tile
    query = jax.lax.dynamic_slice_in_dim(q, start, query_tile)
    centered, mean = tiled._center_query(query)
    real_queries = q_valid[block]
    q_main, q_residual, q_mse = _terms(centered, real_queries, mse_scores)
    if oracle_scores:
      bias_block = jax.lax.dynamic_slice_in_dim(bias, start, query_tile)
      exact = jnp.dot(query, centered_k.T, precision=precision) * scale + bias_block
      exact = jnp.where(flat_keep, exact, -jnp.inf)
      exact_lse = jax.nn.logsumexp(exact, axis=-1, keepdims=True)
    if observe or config.mode == 'risk':
      q_rms = jnp.sqrt(q_mse)
      k_rms = jnp.sqrt(k_mse)

    def key_block(state, index):
      def update(state):
        row_max, denominator, numerator, coarse_lse, seen = state
        main_k = jax.tree.map(lambda x: x[index], k_main)
        residual_k = jax.tree.map(lambda x: x[index], k_residual)
        qk = base._qk_dot((q_main,), (main_k,))
        correction = jnp.dot(mean, k[index].T, precision=precision)
        bias_tile = jax.lax.dynamic_slice(bias, (start, index * key_tile), (query_tile, key_tile))

        mass = None
        if masses:
          coarse_logits = jnp.where(keep[index], (qk + correction) * scale + bias_tile, -jnp.inf)
          tile_lse = jax.nn.logsumexp(coarse_logits, axis=-1, keepdims=True)
          coarse_lse = jnp.logaddexp(coarse_lse, tile_lse)
          mass = jnp.where(real_queries[:, None], jnp.exp(tile_lse - coarse_lse), 0.0).max()
        if oracle_scores:
          exact_tile = jax.lax.dynamic_slice_in_dim(exact, index * key_tile, key_tile, axis=1)
          exact_mass = jnp.where(real_queries[:, None], jnp.exp(exact_tile - exact_lse), 0.0).sum(axis=-1).max()
        if observe or config.mode == 'risk':
          q_risk, k_risk = mass * q_rms, mass * k_rms[index]

        if config.mode == 'mse':
          q_score, k_score = q_mse, k_mse[index]
        elif config.mode == 'mass':
          q_score = k_score = mass
        elif config.mode == 'risk':
          q_score, k_score = q_risk, k_risk
        elif config.mode == 'oracle':
          q_score = k_score = exact_mass
        else:
          q_score = k_score = None

        protect = ~seen if config.mode in ('risk', 'mass') else False
        if config.k_threshold is None:
          k_take = True
          qk += base._qk_dot((q_main,), (residual_k,))
        else:
          k_take = protect | (k_score > config.k_threshold)
          qk = jax.lax.cond(
              k_take,
              lambda x: x + base._qk_dot((q_main,), (residual_k,)),
              lambda x: x, qk,
          )
        if config.q_threshold is None:
          q_take = True
          qk += base._qk_dot((q_residual,), (main_k,))
        else:
          q_take = protect | (q_score > config.q_threshold)
          qk = jax.lax.cond(
              q_take,
              lambda x: x + base._qk_dot((q_residual,), (main_k,)),
              lambda x: x, qk,
          )

        logits = jnp.where(keep[index], (qk + correction) * scale + bias_tile, -jnp.inf)
        next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
        safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
        carry = jnp.exp(row_max - safe_max)
        weights = jnp.exp(logits - safe_max)
        p_terms = base._quantize(
            weights, axis=None, limit=base._PROBABILITY_RANGE, dtype=jnp.float32, components=1,
        )
        pv = base._pv_dot(p_terms, jax.tree.map(lambda x: x[index], value_terms))
        if observe:
          stats = jnp.stack((
              1.0, (~seen).astype(jnp.float32), q_mse, k_mse[index],
              mass, q_risk, k_risk, exact_mass, index.astype(jnp.float32),
          ))
        elif count_dots:
          stats = jnp.array((1, q_take, k_take), dtype=jnp.int32)
        else:
          stats = None
        return (
            next_max, denominator * carry + weights.sum(axis=-1, keepdims=True),
            numerator * carry + pv, coarse_lse, jnp.bool_(True),
        ), stats

      return jax.lax.cond(keep[index].any(), update, lambda x: (x, empty_stats), state)

    initial = (
        jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, channels), jnp.float32),
        jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
        jnp.bool_(False),
    )
    (_, den, num, _, _), stats = jax.lax.scan(key_block, initial, order[block])
    return num / den, stats

  out, stats = jax.lax.map(query_block, jnp.arange(q_valid.shape[0]))
  return out.reshape(q.shape), stats


def apply(*, query, key, value, bias, mask, scale, config, observe=False, count_dots=False):
  if observe and count_dots:
    raise ValueError('Select either score observation or executed-dot counting')
  batch, length, heads, _ = query.shape
  if batch == 0 or length == 0:
    if observe:
      raise ValueError('Tile observation requires a populated capture')
    return ((jnp.empty_like(query), jnp.zeros(3, jnp.int32))
            if count_dots else jnp.empty_like(query))
  qt, qp, kp = tiled._sizes(length)
  qt_count, kt_count = (length + qp) // qt, (length + kp) // base._KEY_TILE
  q_valid = (jnp.arange(length + qp) < length).reshape(qt_count, qt)
  padded_bias = jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, qp), (0, kp)))
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, kp)))
  if config.order == 'bias':
    order = shared_bias_order.key_order(padded_bias, length, qt)
  else:
    order = jnp.broadcast_to(jnp.arange(kt_count), (heads, qt_count, kt_count))
  if observe:
    empty_stats = jnp.zeros((heads, qt_count, kt_count, len(SCORE_NAMES)), dtype=jnp.float32)
  elif count_dots:
    empty_stats = jnp.zeros((heads, qt_count, kt_count, 3), dtype=jnp.int32)
  else:
    empty_stats = None

  def row(inputs):
    q, k, v, valid = inputs

    def attend():
      return jax.lax.map(
          lambda x: _head(*x[:4], valid, q_valid, x[4], scale=scale, config=config,
                          observe=observe, count_dots=count_dots),
          (q, k, v, padded_bias, order),
      )

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape), empty_stats

    return jax.lax.cond(valid.any(), attend, all_masked)

  out, stats = jax.lax.map(row, (
      tiled._head_major(query, qp), tiled._head_major(key, kp), tiled._head_major(value, kp), keep,
  ))
  if observe:
    return stats
  out = out[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)
  return (out, stats.sum(axis=(0, 1, 2, 3))) if count_dots else out


def attention(*, query, key, value, bias, mask, scale):
  config = Config(**json.loads(os.environ.get(CONFIG_ENV, '{}')))
  return apply(query=query, key=key, value=value, bias=bias, mask=mask, scale=scale, config=config)
