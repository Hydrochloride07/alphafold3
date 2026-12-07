"""BF16 prefix attention with interleaved query-tile groups and pair rows."""

import functools
import math

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from mod import grid_triattn_prefix as prefix


def _forward(q, k, v, bias, out, *, bk, length, scale):
    out[...] = prefix._query_tile(q, k, v, bias, width=q.shape[0], bk=bk,
                                 length=length, scale=scale, short_tail=True)


def attention(q, k, v, bias, *, rows, length, bq, bk, num_warps, num_stages,
              query_group, interpret=False):
    """Traverse a group of adjacent query tiles before moving to the next row."""
    batch, tokens, heads, depth = q.shape
    num_queries, query_remainder = divmod(tokens, bq)
    if query_remainder or tokens % bk or not 0 < length <= tokens or not 0 < rows <= batch:
        raise ValueError("invalid prefix geometry")
    if not 0 < query_group <= num_queries or num_queries % query_group:
        raise ValueError("query_group must divide the number of query tiles")

    def indices(block, head):
        group, offset = divmod(block, rows * query_group)
        return offset // query_group, group * query_group + offset % query_group, head

    def query_index(block, head):
        row, query, head = indices(block, head)
        return row, query, head, 0

    def key_index(block, head):
        row, _, head = indices(block, head)
        return row, 0, head, 0

    def bias_index(block, head):
        _, query, head = indices(block, head)
        return head, query, 0

    query = pl.BlockSpec((None, bq, None, depth), query_index)
    key = pl.BlockSpec((None, tokens, None, depth), key_index)
    bias_spec = pl.BlockSpec((None, bq, tokens), bias_index)
    kernel = functools.partial(_forward, bk=bk, length=length,
                               scale=prefix.flash.LOG2E / math.sqrt(depth))
    return pl.pallas_call(
        kernel, grid=(rows * num_queries, heads), in_specs=[query, key, key, bias_spec],
        out_specs=query, out_shape=jax.ShapeDtypeStruct((rows, tokens, heads, depth), q.dtype),
        compiler_params=triton.CompilerParams(num_warps=num_warps, num_stages=num_stages),
        name="triattn_fwd_grouped", interpret=interpret,
    )(q, k, v, bias)
