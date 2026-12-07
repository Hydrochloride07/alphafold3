"""Skip Grid attention on padded pair rows without copying the Q/K/V tensors."""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from mod import grid_triattn_a100_runtime as runtime

flash = runtime.flash


def attention(q, k, v, bias, mask, *, rows, bq, bk, warps, stages, interpret=False):
    _, tokens, heads, depth = q.shape
    query = pl.BlockSpec((None, bq, None, depth), lambda i, h, b: (b, i, h, 0))
    key = pl.BlockSpec((None, tokens, None, depth), lambda i, h, b: (b, 0, h, 0))
    pair_bias = pl.BlockSpec((None, bq, tokens), lambda i, h, b: (h, i, 0))
    keep = pl.BlockSpec((None, tokens), lambda i, h, b: (b, 0))
    kernel = functools.partial(flash._fa_kernel, bk=bk, nk=tokens // bk, qk_scale=flash.LOG2E / math.sqrt(depth))
    return pl.pallas_call(
        kernel, grid=(tokens // bq, heads, rows), in_specs=[query, key, key, pair_bias, keep],
        out_specs=query, out_shape=jax.ShapeDtypeStruct((rows, tokens, heads, depth), q.dtype),
        compiler_params=triton.CompilerParams(num_warps=warps, num_stages=stages),
        name="triattn_fwd_rowclip", interpret=interpret,
    )(q, k, v, bias, mask)


def _epilogue(attention_ref, activation, scale, offset, gate, weights, out, *, rows, query_tiles):
    def live():
        flash._pa2_kernel(attention_ref, activation, scale, offset, gate, weights, out)

    def dead():
        out[...] = jnp.zeros(out.shape, out.dtype)

    active = pl.program_id(0) < rows
    if query_tiles is not None:
        active &= pl.program_id(1) < query_tiles
    jax.lax.cond(active, live, dead)


def epilogue(result, act, params, *, rows, transpose, tile, warps, interpret=False):
    n, _, channels = act.shape
    _, queries, hd = result.shape
    if queries < n:
        query_tiles = queries // tile
        core = pl.BlockSpec((None, tile, hd),
                            lambda i, j: (jnp.minimum(i, rows - 1), jnp.minimum(j, query_tiles - 1), 0))
    else:
        query_tiles = None
        core = pl.BlockSpec((None, tile, hd), lambda i, j: (jnp.minimum(i, rows - 1), j, 0))
    if transpose:
        original = pl.BlockSpec((tile, None, channels), lambda i, j: (j, i, 0))
    else:
        original = pl.BlockSpec((None, tile, channels), lambda i, j: (i, j, 0))
    vector = pl.BlockSpec((channels,), lambda *_: (0,))
    gate = pl.BlockSpec((channels, hd), lambda *_: (0, 0))
    weights = pl.BlockSpec((hd, channels), lambda *_: (0, 0))
    return pl.pallas_call(
        functools.partial(_epilogue, rows=rows, query_tiles=query_tiles), grid=(n, n // tile),
        in_specs=[core, original, vector, vector, gate, weights], out_specs=original,
        out_shape=jax.ShapeDtypeStruct(act.shape, act.dtype),
        compiler_params=triton.CompilerParams(num_warps=warps, num_stages=2),
        name="triattn_epilogue_rowclip", interpret=interpret,
    )(result, act, params["ln_scale"], params["ln_offset"], params["wg_t"], params["wo"])


def grid(act, mask, params, *, rows, transpose, ending_bias_transposed, cfg, static_prefix=False,
         short_tail=True, grid_order="legacy", clip_queries=False, query_group=None,
         interpret=False):
    if query_group is not None and (not static_prefix or not short_tail or clip_queries):
        raise ValueError("grouped launches require the short key tail and full query storage")
    n = act.shape[0]
    heads, depth = params["H"], params["D"]
    q, k, v, raw_bias = flash.attn_prologue(
        act, params["ln_scale"], params["ln_offset"], params["wq_t"], params["wk_t"], params["wv2"],
        params["wb16"], transpose=transpose, t=cfg["t1"], num_warps=cfg["w1"],
        interpret=interpret,
    )
    bias = raw_bias[:, :, :heads].transpose(2, 0, 1)
    if transpose and ending_bias_transposed:
        bias = bias.swapaxes(-1, -2)
    shape = (n, n, heads, depth)
    operands = (q.reshape(shape), k.reshape(shape), v.reshape(shape), bias)
    if static_prefix:
        geometry = dict(rows=rows, length=rows, bq=cfg["bq"], bk=cfg["bk"],
                        num_warps=cfg["wa"], num_stages=cfg["sa"])
        if query_group is None:
            from mod import grid_triattn_prefix

            result = grid_triattn_prefix.attention(*operands, **geometry, short_tail=short_tail,
                                                   grid_order=grid_order,
                                                   clip_queries=clip_queries and cfg["bq"] % cfg["t2"] == 0,
                                                   interpret=interpret)
        else:
            from mod import grid_triattn_grouped

            result = grid_triattn_grouped.attention(
                *operands, **geometry, query_group=query_group, interpret=interpret
            )
    else:
        result = attention(*operands, mask.T > 0, rows=rows, bq=cfg["bq"], bk=cfg["bk"],
                           warps=cfg["wa"], stages=cfg["sa"], interpret=interpret)
    if rows == n:
        return flash.attn_epilogue(result.reshape(n, n, heads * depth), act, params["ln_scale"],
                                  params["ln_offset"], params["wg_t"], params["wo"], transpose=transpose,
                                  t=cfg["t2"], num_warps=cfg["w2"], interpret=interpret)
    return epilogue(result.reshape(rows, result.shape[1], heads * depth), act, params, rows=rows,
                    transpose=transpose, tile=cfg["t2"], warps=cfg["w2"], interpret=interpret)
