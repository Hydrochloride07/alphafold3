"""FlashAttention-2-style forward schedule for SageAttention2++ triangle attention."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from mod.triattn import sageattention2pp as base

# Bound the number of simultaneous score tiles on the portable XLA path.
_PROGRAMS_PER_BATCH = 16


def _query_block(
    q_mean, q_terms, read_key_tile, *, key_blocks, scale, quantize_p, pv_dot,
):
  """Owns one query tile and streams the shared K/V tiles in order."""
  query_tile, head_dim = q_terms[0][0].shape

  def key_block(index, state):
    row_max, denominator, numerator = state
    key, k_terms, v_terms, bias, keep = read_key_tile(index)
    correction = (q_mean * key).sum(axis=-1)
    logits = (base._qk_dot(q_terms, k_terms) + correction) * scale
    logits = jnp.where(keep, logits + bias, -jnp.inf)
    next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
    safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
    rescale = jnp.exp(row_max - safe_max)
    weights = jnp.exp(logits - safe_max)
    return (
        next_max,
        denominator * rescale + weights.sum(axis=-1, keepdims=True),
        numerator * rescale + pv_dot(quantize_p(weights), v_terms),
    )

  initial = (
      jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
      jnp.zeros((query_tile, 1), jnp.float32),
      jnp.zeros((query_tile, head_dim), jnp.float32),
  )
  _, denominator, numerator = jax.lax.fori_loop(0, key_blocks, key_block, initial)
  # The running output stays unnormalized until the final K/V tile.
  return numerator / denominator


def _xla_forward(q_mean, q_terms, key, key_terms, value_terms, bias, keep,
                 value_mean, scale, *, pv_components):
  shape = q_terms[0][0].shape
  batch, heads, query_blocks, query_tile, _ = shape
  key_blocks, key_tile = keep.shape[1:]
  run_block = partial(
      _query_block, key_blocks=key_blocks, scale=scale,
      quantize_p=partial(
          base._quantize, axis=None, limit=base._PROBABILITY_RANGE,
          dtype=jnp.float8_e4m3fn, components=pv_components,
      ),
      pv_dot=base._pv_dot,
  )

  def program(index):
    row_head, block = divmod(index, query_blocks)
    row, head = divmod(row_head, heads)

    def read_key_tile(k_block):
      bias_tile = jax.lax.dynamic_slice(
          bias, (head, block * query_tile, k_block * key_tile),
          (1, query_tile, key_tile),
      )[0]
      at = (row, head, k_block)
      return (
          key[at], jax.tree.map(lambda x: x[at], key_terms),
          jax.tree.map(lambda x: x[at], value_terms), bias_tile, keep[row, k_block],
      )

    at = (row, head, block)
    result = run_block(
        q_mean[at], jax.tree.map(lambda x: x[at], q_terms), read_key_tile,
    )
    return jnp.where(jnp.any(keep[row]), result, value_mean[row, head])

  num_programs = batch * heads * query_blocks
  result = jax.lax.map(
      program, jnp.arange(num_programs),
      batch_size=min(num_programs, _PROGRAMS_PER_BATCH),
  )
  return result.reshape(shape)


def _cuda_quantize_p(weights, *, components):
  """Rounds bounded probabilities to E4M3, stored in FP16 for Ampere MMA."""
  terms = []
  for _ in range(components):
    limit = base._PROBABILITY_RANGE
    scale = jnp.abs(weights).max() / limit
    scale = jnp.where(scale > 0, scale, 1.0)
    normalized = jnp.clip(weights / scale, -limit, limit)
    # E4M3 has three fraction bits and a smallest subnormal of 2**-9.
    exponent = jax.lax.bitcast_convert_type(jnp.abs(normalized), jnp.int32) >> 23
    step_bits = jnp.maximum(exponent - 3, 127 - 9) << 23
    step = jax.lax.bitcast_convert_type(step_bits, jnp.float32)
    units = normalized / step
    lower = jnp.floor(units)
    fraction = units - lower
    odd = (lower.astype(jnp.int32) & 1) != 0
    round_up = (fraction > 0.5) | ((fraction == 0.5) & odd)
    quantized = ((lower + round_up) * step).astype(jnp.float16)
    terms.append((quantized, scale))
    weights = weights - quantized.astype(jnp.float32) * scale
  return tuple(terms)


def _cuda_pv_dot(p_terms, v_terms):
  """Uses FP16 tensor-core operands and the baseline's two rounding steps."""
  query_tile = p_terms[0][0].shape[0]
  head_dim = v_terms[0][0].shape[-1]
  output = jnp.zeros((query_tile, head_dim), jnp.float32)
  step = base._PV_STEP
  for p, p_scale in p_terms:
    p_first, p_second = jax.lax.split(p, (step, step), axis=1)
    for v, v_scale in v_terms:
      v_first, v_second = jax.lax.split(v, (step, step), axis=0)
      first = plgpu.dot(p_first, v_first).astype(jnp.float16)
      second = plgpu.dot(p_second, v_second)
      partial_sum = (first.astype(jnp.float32) + second).astype(jnp.float16)
      output += partial_sum.astype(jnp.float32) * p_scale * v_scale
  return output


def _cuda_forward(q_mean, q_terms, key, key_terms, value_terms, bias, keep,
                  value_mean, scale, *, pv_components, interpret=False):
  shape = q_terms[0][0].shape
  batch, heads, query_blocks, query_tile, head_dim = shape
  key_blocks, key_tile = keep.shape[1:]
  # The E4M3 values widen exactly to FP16, which also works on A100.
  value_terms = tuple((v.astype(jnp.float16), s) for v, s in value_terms)
  run_block = partial(
      _query_block, key_blocks=key_blocks,
      quantize_p=partial(_cuda_quantize_p, components=pv_components),
      pv_dot=_cuda_pv_dot,
  )

  def kernel(
      q_mean_ref, q_refs, k_ref, k_refs, v_refs, bias_ref, keep_ref,
      mean_ref, valid_ref, scale_ref, out_ref,
  ):
    def read_key_tile(block):
      columns = pl.dslice(block * key_tile, key_tile)
      return (
          k_ref[block], jax.tree.map(lambda ref: ref[block], k_refs),
          jax.tree.map(lambda ref: ref[block], v_refs),
          bias_ref[:, columns], keep_ref[block],
      )

    out_ref[...] = jax.lax.cond(
        valid_ref[...],
        lambda: run_block(
            q_mean_ref[...], jax.tree.map(lambda ref: ref[...], q_refs),
            read_key_tile, scale=scale_ref[...],
        ),
        lambda: jnp.broadcast_to(mean_ref[...], (query_tile, head_dim)),
    )

  def q_spec(tile_shape):
    return pl.BlockSpec(
        (None, None, None, *tile_shape),
        lambda block, head, row: (row, head, block, 0, 0),
    )

  def kv_spec(x):
    return pl.BlockSpec(
        (None, None, *x.shape[2:]), lambda _, head, row: (row, head, 0, 0, 0),
    )

  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
      grid=(query_blocks, heads, batch),
      in_specs=(
          q_spec(q_mean.shape[-2:]),
          jax.tree.map(lambda x: q_spec(x.shape[-2:]), q_terms),
          kv_spec(key), jax.tree.map(kv_spec, key_terms),
          jax.tree.map(kv_spec, value_terms),
          pl.BlockSpec((None, query_tile, key_blocks * key_tile),
                       lambda block, head, _: (head, block, 0)),
          pl.BlockSpec((None, key_blocks, key_tile), lambda _, __, row: (row, 0, 0)),
          pl.BlockSpec((None, None, 1, head_dim), lambda _, head, row: (row, head, 0, 0)),
          pl.BlockSpec((None,), lambda _, __, row: (row,)),
          pl.BlockSpec((), lambda *_: ()),
      ),
      out_specs=q_spec((query_tile, head_dim)),
      compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
      interpret=interpret,
      name='sageattention2pp_flash2_forward',
  )(
      q_mean, q_terms, key, key_terms, value_terms, bias, keep, value_mean,
      jnp.any(keep, axis=(1, 2)), scale,
  )


def _attention(
    *, query, key, value, bias, mask, scale, qk_components, pv_components,
    qk_limit=127.0, use_cuda=True,
):
  batch, length, heads, head_dim = query.shape
  if query.size == 0:
    return query
  query_tile = min(length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  query_padding = -length % query_tile
  key_padding = -length % key_tile
  query_blocks = (length + query_padding) // query_tile
  key_blocks = (length + key_padding) // key_tile

  q, k, v = (x.astype(jnp.float32).transpose(0, 2, 1, 3) for x in (query, key, value))
  q = jnp.pad(q, ((0, 0), (0, 0), (0, query_padding), (0, 0)))
  q = q.reshape(batch, heads, query_blocks, query_tile, head_dim)
  q_mean = q.mean(axis=-2, keepdims=True)
  q_terms = base._quantize(
      q - q_mean, axis=-1, limit=qk_limit, dtype=jnp.int8, components=qk_components,
  )
  bias = jnp.pad(
      bias[0].astype(jnp.float32), ((0, 0), (0, query_padding), (0, key_padding)),
  )
  keep = mask[:, 0, 0]
  valid = keep[:, None, :, None]
  key_mean = jnp.where(valid, k, 0.0).sum(axis=2, keepdims=True)
  key_mean /= jnp.maximum(keep.sum(axis=1), 1)[:, None, None, None]
  value_mean = v.mean(axis=2, keepdims=True)

  def key_tiles(x):
    x = jnp.pad(jnp.where(valid, x, 0.0), ((0, 0), (0, 0), (0, key_padding), (0, 0)))
    return x.reshape(batch, heads, key_blocks, key_tile, head_dim)

  k = key_tiles(k - key_mean)
  v = key_tiles(v)
  keep = jnp.pad(keep, ((0, 0), (0, key_padding))).reshape(batch, key_blocks, key_tile)
  key_terms = base._quantize(
      k, axis=-1, limit=qk_limit, dtype=jnp.int8, components=qk_components,
  )
  value_terms = base._quantize(
      v, axis=-2, limit=base._VALUE_RANGE, dtype=jnp.float8_e4m3fn,
      components=pv_components,
  )

  args = (q_mean, q_terms, k, key_terms, value_terms, bias, keep, value_mean,
          jnp.asarray(scale, jnp.float32))
  xla_forward = partial(_xla_forward, pv_components=pv_components)
  # Triton MMA requires power-of-two tiles with minimum M=16 and K=32.
  if use_cuda and query_tile in (16, 32, 64, 128) and head_dim in (32, 64, 128):
    result = jax.lax.platform_dependent(
        *args, cuda=partial(_cuda_forward, pv_components=pv_components),
        default=xla_forward,
    )
  else:
    result = xla_forward(*args)
  result = result.reshape(batch, heads, length + query_padding, head_dim)
  return result[:, :, :length].transpose(0, 2, 1, 3).astype(query.dtype)


def attention_uncorrected(*, query, key, value, bias, mask, scale) -> jax.Array:
  """Single-component INT8 Q/K and E4M3 P/V ablation."""
  return _attention(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      qk_components=1, pv_components=1,
  )


def attention_uncorrected_xla(*, query, key, value, bias, mask, scale) -> jax.Array:
  """Runs the single-component schedule on devices without Pallas Triton."""
  return _attention(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      qk_components=1, pv_components=1, use_cuda=False,
  )


def attention_uncorrected_int4(*, query, key, value, bias, mask, scale) -> jax.Array:
  """Uses symmetric INT4 Q/K values in INT8 carriers and single-term E4M3 P/V."""
  return _attention(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      qk_components=1, pv_components=1, qk_limit=7.0,
  )


def attention_uncorrected_int4_xla(*, query, key, value, bias, mask, scale) -> jax.Array:
  """Runs the INT4 Q/K ablation on devices without Pallas Triton."""
  return _attention(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      qk_components=1, pv_components=1, qk_limit=7.0, use_cuda=False,
  )


def attention(*, query, key, value, bias, mask, scale) -> jax.Array:
  """Residual-corrected SageAttention2++ with the same forward schedule."""
  return _attention(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      qk_components=2, pv_components=3,
  )
