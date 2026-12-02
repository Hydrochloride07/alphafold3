"""Fused A100 Pallas path for INT8 Q/K triangle attention.

The public entry points mirror the floating triangle-attention adapter:

``grid_self_attention_int8``
    ``act [N, N, C]`` BF16 -> module output ``[N, N, C]`` BF16.  LayerNorm,
    the INT8 Q/K projections (INT32 accumulation and requantization), V, and
    the shared pair-bias projection are computed by one Pallas prologue.  The
    attention itself is the INT8 Pallas kernel below and the gate/output
    projection comes from the stock BF16 Pallas epilogue.

``attention_int8``
    ``QuantizedQK`` Q/K + BF16 V -> BF16 attention output.  QK accumulates in
    INT32, is reduced over one channel group (D=32) or two 16-channel groups,
    and is converted to log2 logits by multiplying the two Q/K scales and the
    caller's softmax scale.  The online softmax and split-BF16 P x V path use
    the floating Flash helpers, including the exact all-masked mean(V) rule.

Quantized weights are ``base.PackedProjection`` values (or an equivalent
``(values, scales)`` pair), with values ``[C, H, D]`` int8 and scales
``[H, G]`` f32.  The row-major ``[H * D, C]`` and ``[C, H * D]`` packed layouts
are accepted as conveniences and normalized to ``[C, H, D]``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mod.flash_pairformer.kernels import triattn_pallas as flash

from . import base


BF16 = jnp.bfloat16
F32 = jnp.float32
LOG2E = math.log2(math.e)
NEG = -1e30


def _as_packed(packed, *, heads, depth, channels, name):
    """Normalize a PackedProjection/``(values, scales)`` pair to canonical arrays."""
    if isinstance(packed, base.PackedProjection):
        values, scales = packed.values, packed.scales
    elif isinstance(packed, (tuple, list)) and len(packed) == 2:
        values, scales = packed
    elif isinstance(packed, dict) and "values" in packed and "scales" in packed:
        values, scales = packed["values"], packed["scales"]
    else:
        raise TypeError(f"{name} must be a PackedProjection or a (values, scales) pair")

    values = jnp.asarray(values)
    scales = jnp.asarray(scales, dtype=F32)
    if values.dtype != jnp.int8:
        raise ValueError(f"{name} values must be int8, got {values.dtype}")

    if values.shape == (channels, heads, depth):
        pass
    elif values.shape == (heads * depth, channels):
        values = jnp.swapaxes(values, 0, 1).reshape(channels, heads, depth)
    elif values.shape == (channels, heads * depth):
        values = values.reshape(channels, heads, depth)
    else:
        raise ValueError(
            f"{name} values must be [C,H,D]={(channels, heads, depth)}, "
            f"[H*D,C] or [C,H*D]; got {values.shape}"
        )

    if scales.ndim >= 2 and scales.shape[-2:] == (heads, scales.shape[-1]):
        scales = scales.reshape(-1, heads, scales.shape[-1])
        if scales.shape[0] != 1:
            raise ValueError(f"{name} has extra leading scale axes: {scales.shape}")
        scales = scales[0]
    elif scales.ndim != 2:
        raise ValueError(f"{name} scales must be [H,G], got {scales.shape}")
    if scales.shape[0] != heads or depth % scales.shape[1]:
        raise ValueError(f"{name} scales must be [H,G] with G dividing D={depth}; got {scales.shape}")
    group_size = depth // int(scales.shape[1])
    if group_size not in (depth, 16):
        raise ValueError(f"{name} supports one {depth}-channel group or 16-channel groups, got {group_size}")
    return values, scales


def _int_dot(left, right):
    """2-D INT8 dot with an explicit INT32 accumulator."""
    return jnp.dot(left, right, preferred_element_type=jnp.int32)


def _prologue_kernel(
    x_ref,
    ln_scale_ref,
    ln_offset_ref,
    qw_ref,
    qs_ref,
    kw_ref,
    ks_ref,
    vw_ref,
    bw_ref,
    q_ref,
    qscale_ref,
    k_ref,
    kscale_ref,
    v_ref,
    bias_ref,
    *,
    heads,
    depth,
    shared,
):
    """One [t, C] pair tile -> INT8 Q/K, BF16 V and BF16 untransposed bias."""
    channels = x_ref.shape[-1]
    hidden = heads * depth
    x = x_ref[...]
    scale = ln_scale_ref[...]
    offset = ln_offset_ref[...]
    xn = flash._ln(x.astype(F32), scale, offset).astype(BF16)

    integers, input_scale = base.quantize_inputs(xn)
    q_acc = _int_dot(integers, qw_ref[...].reshape(channels, hidden)).reshape(-1, heads, depth)
    q = base.requantize_projection(q_acc, input_scale, qs_ref[...], shared=shared)
    k_acc = _int_dot(integers, kw_ref[...].reshape(channels, hidden)).reshape(-1, heads, depth)
    k = base.requantize_projection(k_acc, input_scale, ks_ref[...], shared=shared)
    q_ref[...] = q.values
    qscale_ref[...] = q.scales
    k_ref[...] = k.values
    kscale_ref[...] = k.scales

    value = flash._dot(xn, vw_ref[...]).reshape(-1, heads, depth)
    v_ref[...] = value.astype(v_ref.dtype)
    bias_ref[...] = flash._dot(xn, bw_ref[...]).astype(bias_ref.dtype)


def _prologue_int8(act, kp, query_weights, key_weights, *, transpose, shared, cfg, interpret):
    """Run the fused LayerNorm + INT8 projection prologue for one module call."""
    n, _, channels = act.shape
    heads, depth = int(kp["H"]), int(kp["D"])
    q_values, q_scales = _as_packed(
        query_weights, heads=heads, depth=depth, channels=channels, name="query_weights"
    )
    k_values, k_scales = _as_packed(
        key_weights, heads=heads, depth=depth, channels=channels, name="key_weights"
    )
    if shared and (q_scales.shape[-1] != 1 or k_scales.shape[-1] != 1):
        raise ValueError("shared scale requires one channel group per head")

    hidden = heads * depth
    bias_columns = int(kp["wb16"].shape[1])
    tile = int(cfg["t1"])
    if n % tile:
        raise ValueError(f"padded pair length {n} must be divisible by prologue tile {tile}")

    if transpose:
        x_spec = pl.BlockSpec((tile, None, channels), lambda i, jb: (jb, i, 0))
        bias_spec = pl.BlockSpec((tile, None, bias_columns), lambda i, jb: (jb, i, 0))
    else:
        x_spec = pl.BlockSpec((None, tile, channels), lambda i, jb: (i, jb, 0))
        bias_spec = pl.BlockSpec((None, tile, bias_columns), lambda i, jb: (i, jb, 0))

    qkv_spec = pl.BlockSpec((None, tile, heads, depth), lambda i, jb: (i, jb, 0, 0))
    scale_spec = pl.BlockSpec((None, tile, heads, q_scales.shape[-1]), lambda i, jb: (i, jb, 0, 0))
    vec_spec = pl.BlockSpec((channels,), lambda i, jb: (0,))
    qw_spec = pl.BlockSpec((channels, heads, depth), lambda i, jb: (0, 0, 0))
    qs_spec = pl.BlockSpec((heads, q_scales.shape[-1]), lambda i, jb: (0, 0))
    kw_spec = pl.BlockSpec((channels, heads, depth), lambda i, jb: (0, 0, 0))
    ks_spec = pl.BlockSpec((heads, k_scales.shape[-1]), lambda i, jb: (0, 0))
    vw_spec = pl.BlockSpec((channels, hidden), lambda i, jb: (0, 0))
    bw_spec = pl.BlockSpec((channels, bias_columns), lambda i, jb: (0, 0))

    shape = jax.ShapeDtypeStruct
    return pl.pallas_call(
        lambda *refs: _prologue_kernel(
            *refs, heads=heads, depth=depth, shared=bool(shared)
        ),
        grid=(n, n // tile),
        in_specs=[
            x_spec,
            vec_spec,
            vec_spec,
            qw_spec,
            qs_spec,
            kw_spec,
            ks_spec,
            vw_spec,
            bw_spec,
        ],
        out_specs=[qkv_spec, scale_spec, qkv_spec, scale_spec, qkv_spec, bias_spec],
        out_shape=[
            shape((n, n, heads, depth), jnp.int8),
            shape((n, n, heads, q_scales.shape[-1]), F32),
            shape((n, n, heads, depth), jnp.int8),
            shape((n, n, heads, k_scales.shape[-1]), F32),
            shape((n, n, heads, depth), BF16),
            shape((n, n, bias_columns), BF16),
        ],
        compiler_params=flash._CP(
            num_warps=int(cfg["w1"]), num_stages=int(cfg.get("s1", 2))
        ),
        interpret=interpret,
        name="triattn_int8_prologue",
    )(
        act,
        kp["ln_scale"],
        kp["ln_offset"],
        q_values,
        q_scales,
        k_values,
        k_scales,
        kp["wv2"],
        kp["wb16"],
    )


def _attention_kernel(
    q_ref,
    qscale_ref,
    k_ref,
    kscale_ref,
    v_ref,
    bias_ref,
    mask_ref,
    out_ref,
    *,
    bk,
    nk,
    qk_scale,
    pv_precision,
):
    """INT32 QK + log2 online softmax + split-BF16 P x V for one query tile."""
    bq, depth = q_ref.shape
    groups = qscale_ref.shape[-1]
    group_size = depth // groups
    channel_groups = tuple(pl.ds(group * group_size, group_size) for group in range(groups))
    queries = tuple(q_ref[:, channels] for channels in channel_groups)
    query_scales = tuple(qscale_ref[:, group] for group in range(groups))
    m_i = jnp.full((bq,), NEG, F32)
    l_i = jnp.zeros((bq,), F32)
    acc = jnp.zeros((bq, depth), F32)

    def body(j, carry):
        acc, m_i, l_i = carry
        ks = pl.ds(j * bk, bk)
        scores = jnp.zeros((bq, bk), F32)
        for group, channels in enumerate(channel_groups):
            key = k_ref[ks, channels]
            key_scale = kscale_ref[ks, group]
            integer = _int_dot(queries[group], key.T).astype(F32)
            scores += integer * query_scales[group][:, None] * key_scale[None, :]
        scores = scores * qk_scale + bias_ref[:, ks].astype(F32) * LOG2E
        keep = mask_ref[ks]
        scores = jnp.where(keep[None, :], scores, NEG)
        m_new = jnp.maximum(m_i, jnp.max(scores, axis=1))
        alpha = jnp.exp2(m_i - m_new)
        probability = jnp.exp2(scores - m_new[:, None])
        l_new = alpha * l_i + probability.sum(axis=1)
        acc = acc * alpha[:, None] + flash._pv_accumulate(
            probability, v_ref[ks, :], pv_precision
        )
        return acc, m_new, l_new

    acc, _, l_i = jax.lax.fori_loop(0, nk, body, (acc, m_i, l_i))
    out_ref[...] = (acc / l_i[:, None]).astype(out_ref.dtype)


def _round_up(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


def attention_int8(
    query,
    key,
    value,
    bias,
    mask,
    scale,
    *,
    config=None,
    interpret=False,
    real_key_len=None,
):
    """Flash triangle attention with INT8 Q/K and BF16 V.

    Args:
      query, key: ``base.QuantizedQK`` with values ``[B,S,H,D]`` int8 and scales
        ``[B,S,H,G]`` f32.  ``G`` is one (32-channel head group) or two (16).
      value: BF16 ``[B,S,H,D]``.
      bias: BF16/FP32 ``[H,S,S]`` or ``[1,H,S,S]``, already in the caller's
        attention frame (the official ending variant keeps it untransposed).
      mask: key mask broadcastable to ``[B,S]``, e.g. ``[B,1,1,S]``.
      scale: softmax scale (typically ``1/sqrt(D)``); the kernel converts the
        QK product and bias to the log2 domain.
      real_key_len: model key length before module padding; all-masked rows
        take ``mean(V)`` over this axis only.
    """
    if not isinstance(query, base.QuantizedQK) or not isinstance(key, base.QuantizedQK):
        raise TypeError("query and key must be base.QuantizedQK instances")
    q_values, q_scales = query.values, query.scales
    k_values, k_scales = key.values, key.scales
    bsz, length, heads, depth = q_values.shape
    if k_values.shape != (bsz, length, heads, depth) or value.shape != (bsz, length, heads, depth):
        raise ValueError("Q, K and V must share [B,S,H,D]")
    if q_values.dtype != jnp.int8 or k_values.dtype != jnp.int8:
        raise ValueError("Q and K values must be int8")
    if q_scales.shape != (bsz, length, heads, q_scales.shape[-1]):
        raise ValueError("Q scales must be [B,S,H,G]")
    if k_scales.shape != (bsz, length, heads, q_scales.shape[-1]):
        raise ValueError("Q and K must use the same number of channel groups")
    groups = int(q_scales.shape[-1])
    if depth % groups or depth // groups not in (depth, 16):
        raise ValueError(f"G={groups} groups of {depth // groups} are not a supported head grouping")

    cfg = {**flash.DEFAULT_ATTN_CFG, **(config or {})}
    bq, bk = int(cfg["bq"]), int(cfg["bk"])
    num_warps = int(cfg.get("wa", cfg.get("num_warps", 4)))
    num_stages = int(cfg.get("sa", cfg.get("num_stages", 3)))

    if bias.ndim == 4:
        if bias.shape[0] != 1:
            raise ValueError(f"bias batch must be 1, got {bias.shape}")
        bias = bias[0]
    if bias.shape != (heads, length, length):
        raise ValueError(f"bias must be [H,S,S]={(heads, length, length)}, got {bias.shape}")
    mask2 = flash._key_mask_2d(mask, bsz, length)
    rkl = length if real_key_len is None else int(real_key_len)
    if not 0 < rkl <= length:
        raise ValueError(f"real_key_len must be in 1..{length}, got {real_key_len!r}")

    qk_scale = (LOG2E / math.sqrt(depth)) if scale is None else float(scale) * LOG2E
    multiple = (bq * bk) // math.gcd(bq, bk)
    padded = _round_up(length, multiple)
    pad = padded - length
    if pad:
        q_values = jnp.pad(q_values, ((0, 0), (0, pad), (0, 0), (0, 0)))
        q_scales = jnp.pad(q_scales, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k_values = jnp.pad(k_values, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k_scales = jnp.pad(k_scales, ((0, 0), (0, pad), (0, 0), (0, 0)))
        value_padded = jnp.pad(value, ((0, 0), (0, pad), (0, 0), (0, 0)))
        bias_padded = jnp.pad(bias, ((0, 0), (0, pad), (0, pad)))
        mask_padded = jnp.pad(mask2, ((0, 0), (0, pad)))
    else:
        value_padded, bias_padded, mask_padded = value, bias, mask2

    out = pl.pallas_call(
        lambda *refs: _attention_kernel(
            *refs,
            bk=bk,
            nk=padded // bk,
            qk_scale=qk_scale,
            pv_precision="bf16_split",
        ),
        grid=(padded // bq, heads, bsz),
        in_specs=[
            pl.BlockSpec((None, bq, None, depth), lambda i, h, b: (b, i, h, 0)),
            pl.BlockSpec((None, bq, None, groups), lambda i, h, b: (b, i, h, 0)),
            pl.BlockSpec((None, padded, None, depth), lambda i, h, b: (b, 0, h, 0)),
            pl.BlockSpec((None, padded, None, groups), lambda i, h, b: (b, 0, h, 0)),
            pl.BlockSpec((None, padded, None, depth), lambda i, h, b: (b, 0, h, 0)),
            pl.BlockSpec((None, bq, padded), lambda i, h, b: (h, i, 0)),
            pl.BlockSpec((None, padded), lambda i, h, b: (b, 0)),
        ],
        out_specs=pl.BlockSpec((None, bq, None, depth), lambda i, h, b: (b, i, h, 0)),
        out_shape=jax.ShapeDtypeStruct((bsz, padded, heads, depth), BF16),
        compiler_params=flash._CP(num_warps=num_warps, num_stages=num_stages),
        interpret=interpret,
        name="triattn_int8_fwd",
    )(
        q_values,
        q_scales,
        k_values,
        k_scales,
        value_padded,
        bias_padded,
        mask_padded,
    )
    if pad:
        out = out[:, :length]

    all_masked = ~jnp.any(mask2[:, :rkl], axis=-1)
    mean_v = jnp.mean(value[:, :rkl].astype(F32), axis=1)
    mean_v = jnp.broadcast_to(mean_v[:, None, :, :], (bsz, length, heads, depth))
    return jnp.where(all_masked[:, None, None, None], mean_v, out).astype(BF16)


def grid_self_attention_int8(
    act,
    pair_mask,
    kp,
    query_weights,
    key_weights,
    *,
    transpose,
    shared,
    cfg,
    interpret=False,
):
    """Drop-in AF3 GridSelfAttention inference path with fused INT8 Q/K.

    ``act`` is ``[N,N,C]`` BF16.  ``kp`` is the ``attn_params_from_haiku``
    dictionary; ``query_weights``/``key_weights`` are packed INT8 projections
    in the layout documented at module level.  The pair bias is produced from
    the original, untransposed normalized activation and stays shared over the
    attention batch, matching the official AF3 ending-node convention.
    """
    if act.ndim != 3:
        raise ValueError(f"act must be [N,N,C], got {act.shape}")
    n0, n1, _ = act.shape
    if n0 != n1:
        raise ValueError(f"act must be square, got {act.shape}")
    if act.dtype != BF16:
        raise ValueError(f"act must be bf16, got {act.dtype}")

    heads, depth = int(kp["H"]), int(kp["D"])
    c = {**flash.DEFAULT_ATTN_CFG, **(cfg or {})}
    act, pair_mask, n, nreal = flash._module_tail(act, pair_mask, c)

    q_values, q_scales, k_values, k_scales, value, bias_raw = _prologue_int8(
        act,
        kp,
        query_weights,
        key_weights,
        transpose=transpose,
        shared=shared,
        cfg=c,
        interpret=interpret,
    )
    query = base.QuantizedQK(q_values, q_scales)
    key = base.QuantizedQK(k_values, k_scales)

    bias = jnp.transpose(bias_raw[:, :, :heads], (2, 0, 1))
    if transpose and c.get("ending_bias_transposed", False):
        bias = jnp.swapaxes(bias, -1, -2)
    mask = jnp.swapaxes(pair_mask, -1, -2) > 0
    scale = c.get("scale", 1.0 / math.sqrt(depth))
    out = attention_int8(
        query,
        key,
        value,
        bias,
        mask,
        scale,
        config=c,
        interpret=interpret,
        real_key_len=nreal,
    ).reshape(n, n, heads * depth)
    out = flash.attn_epilogue(
        out,
        act,
        kp["ln_scale"],
        kp["ln_offset"],
        kp["wg_t"],
        kp["wo"],
        transpose=transpose,
        t=int(c["t2"]),
        num_warps=int(c["w2"]),
        num_stages=int(c.get("s2", 2)),
        interpret=interpret,
    )
    return out[:nreal, :nreal] if n != nreal else out


__all__ = ["grid_self_attention_int8", "attention_int8"]
