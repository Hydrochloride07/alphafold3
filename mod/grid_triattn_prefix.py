"""BF16 attention specialized for a host-validated rectangular token prefix."""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from opt_core.kernels.fpf_pallas import triattn_pallas as flash


# Each tuple lists the Pallas program-id roles from fastest (axis 0, blockIdx.x)
# to slowest (axis 2, blockIdx.z).
_GRID_AXES = {
    "legacy": ("query", "head", "row"),
    "row-local": ("query", "row", "head"),
    "row-fast": ("row", "query", "head"),
    "head-fast": ("head", "query", "row"),
}


def grid_axes(grid_order="legacy"):
    """Return the program-id axis roles, fastest first, for a grid order."""
    try:
        return _GRID_AXES[grid_order]
    except KeyError:
        raise ValueError(f"grid_order must be one of {tuple(_GRID_AXES)}, got {grid_order!r}") from None


def _block_specs(axes, *, bq, tokens, depth, head_major_kv):
    def named(*program):
        return dict(zip(axes, program, strict=True))

    def query_index(*program):
        ids = named(*program)
        return ids["row"], ids["query"], ids["head"], 0

    def bias_index(*program):
        ids = named(*program)
        return ids["head"], ids["query"], 0

    query = pl.BlockSpec((None, bq, None, depth), query_index)
    bias = pl.BlockSpec((None, bq, tokens), bias_index)
    if head_major_kv:
        def key_index(*program):
            ids = named(*program)
            return ids["row"], ids["head"], 0, 0

        key = pl.BlockSpec((None, None, tokens, depth), key_index)
    else:
        def key_index(*program):
            ids = named(*program)
            return ids["row"], 0, ids["head"], 0

        key = pl.BlockSpec((None, tokens, None, depth), key_index)
    return query, key, bias


def _query_tile(q_ref, k_ref, v_ref, bias, *, width, bk, length, scale, short_tail):
    queries = slice(None) if width == q_ref.shape[0] else pl.ds(0, width)
    q = q_ref[queries, :]
    bq, depth = q.shape
    full, tail = divmod(length, bk)
    state = (jnp.zeros((bq, depth), flash.F32), jnp.full((bq,), flash.NEG, flash.F32),
             jnp.zeros((bq,), flash.F32))

    def update(start, width, state, live=None):
        acc, maximum, total = state
        keys = pl.ds(start, width)
        v = v_ref[keys, :]
        logits = flash._dot(q, k_ref[keys, :].T) * scale + bias[queries, keys].astype(flash.F32) * flash.LOG2E
        if live is not None:
            logits = jnp.where(jnp.arange(width)[None, :] < live, logits, flash.NEG)
        next_max = jnp.maximum(maximum, jnp.max(logits, axis=1))
        alpha = jnp.exp2(maximum - next_max)
        p = jnp.exp2(logits - next_max[:, None])
        return (acc * alpha[:, None] + flash._dot(p.astype(v.dtype), v),
                next_max, total * alpha + p.sum(axis=1))

    state = jax.lax.fori_loop(0, full, lambda index, carry: update(index * bk, bk, carry), state)
    if tail:
        key_width = max(16, 1 << (tail - 1).bit_length()) if short_tail else bk
        state = update(full * bk, key_width, state, live=tail)
    acc, _, total = state
    return (acc / total[:, None]).astype(q.dtype)


def _attention(q_ref, k_ref, v_ref, bias, out, *, bk, length, scale, short_tail,
               query_axis, query_tiles, last_query_width):
    bq = q_ref.shape[0]
    tile = functools.partial(_query_tile, q_ref, k_ref, v_ref, bias, bk=bk, length=length,
                             scale=scale, short_tail=short_tail)

    def write_full():
        out[...] = tile(width=bq)

    if last_query_width < bq:
        def write_tail():
            out[pl.ds(0, last_query_width), :] = tile(width=last_query_width)
            zeros = jnp.zeros((last_query_width, out.shape[1]), out.dtype)
            for start in range(last_query_width, bq, last_query_width):
                out[pl.ds(start, last_query_width), :] = zeros

        jax.lax.cond(pl.program_id(query_axis) == query_tiles - 1, write_tail, write_full)
    else:
        write_full()


def attention(q, k, v, bias, *, rows, length, bq, bk, num_warps, num_stages,
              grid_order="legacy", head_major_kv=False, short_tail=True, clip_queries=False,
              interpret=False):
    """Attend from every query in the retained rows to exactly `length` keys.

    ``grid_order`` only permutes independent CTA axes; it does not change any
    tile's math or output. ``legacy`` is the original ``(query, head, row)``
    order. ``row-local`` keeps query tiles fastest within each pair row/head
    while making the pair row the middle launch axis. ``row-fast`` scans pair
    rows fastest so the shared bias tile can stay hot, and ``head-fast`` scans
    heads fastest. ``head_major_kv`` accepts K/V as ``[rows, heads, tokens,
    depth]``; Q, bias, and output stay ``[rows, tokens, heads, depth]``.
    With ``clip_queries``, output storage is rounded up from ``length`` to
    a query tile. The last tile may use a smaller matrix product.
    """
    batch, tokens, heads, depth = q.shape
    if not (0 < rows <= batch and 0 < length <= tokens and bk in (16, 32, 64, 128)):
        raise ValueError("invalid rows, prefix length or key tile")
    if tokens % bq or tokens % bk:
        raise ValueError("the query and key tiles must divide the storage length")
    if head_major_kv:
        expected = (batch, heads, tokens, depth)
        if k.shape != expected or v.shape != expected:
            raise ValueError(f"head-major K/V must have shape {expected}, got {k.shape} and {v.shape}")

    queries = length if clip_queries else tokens
    query_tiles = (queries + bq - 1) // bq
    query_tail = queries % bq
    last_query_width = max(16, 1 << (query_tail - 1).bit_length()) if query_tail else bq
    axes = grid_axes(grid_order)
    kernel = functools.partial(_attention, bk=bk, length=length, scale=flash.LOG2E / math.sqrt(depth),
                               short_tail=short_tail, query_axis=axes.index("query"),
                               query_tiles=query_tiles, last_query_width=last_query_width)
    if grid_order == "legacy" and not head_major_kv:
        query = pl.BlockSpec((None, bq, None, depth), lambda i, h, b: (b, i, h, 0))
        key = pl.BlockSpec((None, tokens, None, depth), lambda i, h, b: (b, 0, h, 0))
        pair_bias = pl.BlockSpec((None, bq, tokens), lambda i, h, b: (h, i, 0))
        grid = (query_tiles, heads, rows)
        in_specs = [query, key, key, pair_bias]
    else:
        sizes = dict(query=query_tiles, head=heads, row=rows)
        query, key, pair_bias = _block_specs(axes, bq=bq, tokens=tokens, depth=depth,
                                             head_major_kv=head_major_kv)
        grid = tuple(sizes[axis] for axis in axes)
        in_specs = [query, key, key, pair_bias]

    return pl.pallas_call(
        kernel, grid=grid, in_specs=in_specs,
        out_specs=query, out_shape=jax.ShapeDtypeStruct((rows, query_tiles * bq, heads, depth), q.dtype),
        compiler_params=triton.CompilerParams(num_warps=num_warps, num_stages=num_stages),
        name="triattn_fwd_prefix", interpret=interpret,
    )(q, k, v, bias)
