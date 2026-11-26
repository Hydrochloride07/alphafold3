"""Triangle attention PV ablations with an optional shared value mean."""

from dataclasses import dataclass
import json
import os

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_residual_ablation as residual
from mod.triattn import sageattention2pp_tile_residual as tiled


CONFIG_ENV = 'AF3_TRIATTN_PV_CONFIG'


@dataclass(frozen=True)
class Config:
  center: bool = False
  quantize_p: bool = False
  quantize_v: bool = False
  accumulator: str = 'fp16'
  qk: str = 'fp32'

  def __post_init__(self):
    if self.accumulator not in ('fp16', 'fp32') or self.qk not in ('fp32', 'int8-first-order'):
      raise ValueError('Unsupported accumulator or QK mode')


def _pv(p_terms, v_terms, accumulator):
  if accumulator == 'fp16':
    return base._pv_dot(p_terms, v_terms)
  ((p, p_scale),), ((v, v_scale),) = p_terms, v_terms
  p, v = p.astype(jnp.float32), v.astype(jnp.float32)
  first = jnp.dot(p[:, :base._PV_STEP], v[:base._PV_STEP], precision=jax.lax.Precision.HIGHEST)
  second = jnp.dot(p[:, base._PV_STEP:], v[base._PV_STEP:], precision=jax.lax.Precision.HIGHEST)
  return (first + second) * p_scale * v_scale


def _head(q, k, v, bias, keep, *, scale, config):
  length, channels = q.shape
  query_tile = min(length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  precision = jax.lax.Precision.HIGHEST

  k = tiled._center_key(k, keep).reshape(-1, key_tile, channels)
  v = jnp.where(keep[:, None], v, 0.0)
  if config.center:
    center = v.sum(axis=0) / keep.sum()
    v = jnp.where(keep[:, None], v - center, 0.0)
  v = v.reshape(k.shape)
  keep = keep.reshape(-1, key_tile)
  quantized_qk = config.qk == 'int8-first-order'
  if quantized_qk:
    kt = base._quantize(k, axis=-1, limit=127.0, dtype=jnp.int8, components=2)
  v_dtype = jnp.float8_e4m3fn if config.quantize_v else jnp.float32
  p_dtype = jnp.float8_e4m3fn if config.quantize_p else jnp.float32
  vt = base._quantize(v, axis=-2, limit=base._VALUE_RANGE, dtype=v_dtype, components=1)

  def query_block(number):
    start = number * query_tile
    query = jax.lax.dynamic_slice_in_dim(q, start, query_tile)
    centered, mean = tiled._center_query(query)
    if quantized_qk:
      qt = base._quantize(centered, axis=-1, limit=127.0, dtype=jnp.int8, components=2)

    def key_block(index, state):
      def update(state):
        row_max, denominator, numerator = state
        if quantized_qk:
          qk = residual._qk_first_order(qt, jax.tree.map(lambda x: x[index], kt))
        else:
          qk = jnp.dot(centered, k[index].T, precision=precision)
        correction = jnp.dot(mean, k[index].T, precision=precision)
        bias_tile = jax.lax.dynamic_slice(
            bias, (start, index * key_tile), (query_tile, key_tile),
        )
        logits = jnp.where(keep[index], (qk + correction) * scale + bias_tile, -jnp.inf)
        next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
        safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
        carry = jnp.exp(row_max - safe_max)
        weights = jnp.exp(logits - safe_max)
        pt = base._quantize(
            weights, axis=None, limit=base._PROBABILITY_RANGE, dtype=p_dtype, components=1,
        )
        return (
            next_max,
            denominator * carry + weights.sum(axis=-1, keepdims=True),
            numerator * carry + _pv(pt, jax.tree.map(lambda x: x[index], vt), config.accumulator),
        )

      return jax.lax.cond(keep[index].any(), update, lambda x: x, state)

    initial = (
        jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, channels), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, len(keep), key_block, initial)
    out = numerator / denominator
    return out + center if config.center else out

  return jax.lax.map(query_block, jnp.arange(length // query_tile)).reshape(q.shape)


def apply(*, query, key, value, bias, mask, scale, config, cast_output=True):
  batch, length = query.shape[:2]
  if batch == 0 or length == 0:
    return jnp.empty_like(query) if cast_output else jnp.empty(query.shape, jnp.float32)
  _, query_pad, key_pad = tiled._sizes(length)
  padded_bias = jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, query_pad), (0, key_pad)))
  keep = jnp.pad(mask[:, 0, 0], ((0, 0), (0, key_pad)))

  def row(inputs):
    q, k, v, valid = inputs

    def attend():
      return jax.vmap(lambda q, k, v, b: _head(q, k, v, b, valid, scale=scale, config=config))(
          q, k, v, padded_bias,
      )

    def all_masked():
      return jnp.broadcast_to(v[:, :length].mean(axis=1, keepdims=True), q.shape)

    return jax.lax.cond(valid.any(), attend, all_masked)

  out = jax.lax.map(row, (
      tiled._head_major(query, query_pad),
      tiled._head_major(key, key_pad),
      tiled._head_major(value, key_pad),
      keep,
  ))[:, :, :length].transpose(0, 2, 1, 3)
  return out.astype(query.dtype) if cast_output else out


def attention(*, query, key, value, bias, mask, scale):
  config = Config(**json.loads(os.environ.get(CONFIG_ENV, '{}')))
  return apply(query=query, key=key, value=value, bias=bias, mask=mask, scale=scale, config=config)
