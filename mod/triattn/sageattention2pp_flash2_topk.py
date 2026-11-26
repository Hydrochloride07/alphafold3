"""Flash2-style triangle attention with MSE-ranked first-order Q/K residuals."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from mod.triattn import sageattention2pp as base

_LIMIT = {4: 7.0, 8: 127.0}


def _terms(x, valid, *, limit, bad_percent):
  """Ranks valid operand tiles across the current attention call."""
  active = valid.any(axis=-1)
  first, correction = base._quantize(
      x, axis=-1, limit=limit, dtype=jnp.int8, components=2,
  )
  error = x - first[0].astype(jnp.float32) * first[1]
  mse = jnp.where(valid[..., None], jnp.square(error), 0.0).sum(axis=(-1, -2))
  mse /= jnp.maximum(valid.sum(axis=-1), 1) * x.shape[-1]
  scores = jnp.where(active, mse, -jnp.inf).reshape(-1)
  count = (active.sum() * bad_percent + 99) // 100
  # Stable ties follow the packed (i, head, tile) order.
  order = jnp.argsort(-scores, stable=True)
  selected = jnp.zeros(scores.shape, dtype=jnp.bool_).at[order].set(
      jnp.arange(scores.size) < count,
  )
  return first, correction, selected.reshape(active.shape)


def _scan(q0, q1, q_bad, q_mean, load, *, key_blocks, scale, pv_dot, width):
  query_tile, dim = q0[0].shape

  def step(index, state):
    k0, k1, k_bad, centered_k, value, bias, keep = load(index)

    def update(old):
      row_max, denominator, numerator = old
      logits = base._qk_dot((q0,), (k0,))
      logits = jax.lax.cond(q_bad, lambda x: x + base._qk_dot((q1,), (k0,)), lambda x: x, logits)
      logits = jax.lax.cond(k_bad, lambda x: x + base._qk_dot((q0,), (k1,)), lambda x: x, logits)
      logits = (logits + (q_mean * centered_k).sum(axis=-1)) * scale + bias
      logits = jnp.where(keep, logits, -jnp.inf)
      next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
      safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
      rescale = jnp.exp(row_max - safe_max)
      weights = jnp.exp(logits - safe_max)
      return (
          next_max,
          denominator * rescale + weights.sum(axis=-1, keepdims=True),
          numerator * rescale + pv_dot(weights, value),
      )

    return jax.lax.cond(keep.astype(jnp.int32).max() != 0, update, lambda old: old, state)

  initial = (
      jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
      jnp.zeros((query_tile, 1), jnp.float32),
      jnp.zeros((query_tile, dim), jnp.float32),
  )
  _, denominator, numerator = jax.lax.fori_loop(0, key_blocks, step, initial)
  return (numerator / denominator).astype(width)


def _xla_pv(weights, value):
  return jnp.dot(weights, value, precision=jax.lax.Precision.HIGHEST)


def _cuda_pv(weights, value):
  return plgpu.dot(weights.astype(jnp.float16), value)


def _forward_xla(q, k, q_mean, centered_k, value, bias, keep, mean, scale, *, width):
  shape = q[0][0].shape
  batch, heads, blocks, query_tile, _ = shape
  key_blocks, key_tile = keep.shape[1:]

  def program(index):
    row_head, block = divmod(index, blocks)
    row, head = divmod(row_head, heads)

    def load(k_block):
      at = (row, head, k_block)
      tile = jax.lax.dynamic_slice(
          bias, (head, block * query_tile, k_block * key_tile), (1, query_tile, key_tile)
      )[0]
      return (*jax.tree.map(lambda x: x[at], k), centered_k[at], value[at], tile, keep[row, k_block])

    at = (row, head, block)
    output = _scan(*jax.tree.map(lambda x: x[at], q), q_mean[at], load,
                   key_blocks=key_blocks, scale=scale, pv_dot=_xla_pv, width=width)
    return jnp.where(keep[row].any(), output, mean[row, head].astype(width))

  programs = batch * heads * blocks
  return jax.lax.map(program, jnp.arange(programs), batch_size=min(programs, 16)).reshape(shape)


def _forward_cuda(q, k, q_mean, centered_k, value, bias, keep, mean, scale, *, width,
                  interpret=False):
  shape = q[0][0].shape
  batch, heads, blocks, query_tile, dim = shape
  key_blocks, key_tile = keep.shape[1:]

  def kernel(q_refs, k_refs, qm, ck, v, b, mask, vm, valid, sm, output):
    def load(index):
      columns = pl.dslice(index * key_tile, key_tile)
      return (*jax.tree.map(lambda ref: ref[index], k_refs),
              ck[index], v[index], b[:, columns], mask[index])

    output[...] = jax.lax.cond(
        valid[...],
        lambda: _scan(
            *jax.tree.map(lambda ref: ref[...], q_refs), qm[...], load,
            key_blocks=key_blocks, scale=sm[...], pv_dot=_cuda_pv, width=width,
        ),
        lambda: jnp.broadcast_to(vm[...], (query_tile, dim)).astype(width),
    )

  def q_spec(x):
    return pl.BlockSpec((None, None, None, *x.shape[3:]),
                        lambda block, head, row: (row, head, block, *(0,) * (x.ndim - 3)))

  def k_spec(x):
    return pl.BlockSpec((None, None, *x.shape[2:]),
                        lambda _, head, row: (row, head, *(0,) * (x.ndim - 2)))

  return pl.pallas_call(
      kernel, out_shape=jax.ShapeDtypeStruct(shape, width), grid=(blocks, heads, batch),
      in_specs=(
          jax.tree.map(q_spec, q), jax.tree.map(k_spec, k), q_spec(q_mean),
          k_spec(centered_k), k_spec(value),
          pl.BlockSpec((None, query_tile, key_blocks * key_tile),
                       lambda block, head, _: (head, block, 0)),
          pl.BlockSpec((None, key_blocks, key_tile), lambda _, __, row: (row, 0, 0)),
          pl.BlockSpec((None, None, 1, dim), lambda _, head, row: (row, head, 0, 0)),
          pl.BlockSpec((None,), lambda _, __, row: (row,)),
          pl.BlockSpec((), lambda *_: ()),
      ),
      out_specs=q_spec(q[0][0]),
      compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
      interpret=interpret, name='sageattention2pp_flash2_topk',
  )(q, k, q_mean, centered_k, value.astype(jnp.float16), bias, keep, mean,
    keep.any(axis=(1, 2)), scale)


def attention(*, query, key, value, bias, mask, scale, bits, bad_percent):
  if query.size == 0:
    return query
  batch, length, heads, dim = query.shape
  query_tile = min(length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  q_pad, k_pad = -length % query_tile, -length % key_tile
  q_blocks, k_blocks = (length + q_pad) // query_tile, (length + k_pad) // key_tile

  def tile(x, padding, blocks, size):
    return jnp.pad(x, ((0, 0), (0, 0), (0, padding), (0, 0))).reshape(
        batch, heads, blocks, size, dim,
    )

  q, k, v = (x.astype(jnp.float32).transpose(0, 2, 1, 3) for x in (query, key, value))
  valid = mask[:, 0, 0]
  value_mean = v.mean(axis=2, keepdims=True)
  key_valid = valid[:, None, :, None]
  key_mean = jnp.where(key_valid, k, 0.0).sum(axis=2, keepdims=True)
  key_mean /= jnp.maximum(valid.sum(axis=1), 1)[:, None, None, None]
  q = tile(q, q_pad, q_blocks, query_tile)
  q_mean = q.mean(axis=-2, keepdims=True)
  k = tile(jnp.where(key_valid, k - key_mean, 0.0), k_pad, k_blocks, key_tile)
  v = tile(jnp.where(key_valid, v, 0.0), k_pad, k_blocks, key_tile)
  keep = jnp.pad(valid, ((0, 0), (0, k_pad))).reshape(batch, k_blocks, key_tile)
  q_valid = (jnp.arange(length + q_pad) < length).reshape(q_blocks, query_tile)
  q_valid = jnp.broadcast_to(q_valid & valid.any(axis=1)[:, None, None], (batch, q_blocks, query_tile))
  q_terms = _terms(q - q_mean, jnp.broadcast_to(q_valid[:, None], q.shape[:-1]),
                   limit=_LIMIT[bits], bad_percent=bad_percent)
  k_terms = _terms(k, jnp.broadcast_to(keep[:, None], k.shape[:-1]),
                   limit=_LIMIT[bits], bad_percent=bad_percent)
  bias = jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, q_pad), (0, k_pad)))
  args = (q_terms, k_terms, q_mean, k, v, bias, keep, value_mean, jnp.asarray(scale, jnp.float32))
  xla = partial(_forward_xla, width=query.dtype)
  if query_tile in (16, 32, 64, 128) and dim in (32, 64, 128):
    result = jax.lax.platform_dependent(
        *args, cuda=partial(_forward_cuda, width=query.dtype), default=xla,
    )
  else:
    result = xla(*args)
  return result.reshape(batch, heads, length + q_pad, dim)[:, :, :length].transpose(0, 2, 1, 3)


int8_top10 = partial(attention, bits=8, bad_percent=10)
int8_top20 = partial(attention, bits=8, bad_percent=20)
int4_top10 = partial(attention, bits=4, bad_percent=10)
int4_top20 = partial(attention, bits=4, bad_percent=20)
