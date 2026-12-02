"""Isolate INT8 QK on the preprojected frozen attention fixtures."""

from . import base


def _attention(*, query, key, value, bias, mask, scale, group_size):
    return base.attention_int8(
        base.quantize_qk(query, group_size=group_size),
        base.quantize_qk(key, group_size=group_size),
        value, bias, mask, scale,
    )


def attention(*, query, key, value, bias, mask, scale):
    return _attention(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
        group_size=query.shape[-1],
    )


def attention_group16(*, query, key, value, bias, mask, scale):
    return _attention(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale, group_size=16,
    )


def _fused_group16(*, query, key, value, bias, mask, scale, interpret):
    from mod.flash_pairformer.kernels import fpf_pallas_serve
    from . import fused

    return fused.attention_int8(
        base.quantize_qk(query, group_size=16),
        base.quantize_qk(key, group_size=16),
        value, bias, mask, scale,
        config=fpf_pallas_serve.attn_cfg(query.shape[1], cc="8.0"),
        interpret=interpret,
    )


def attention_group16_fused(*, query, key, value, bias, mask, scale):
    return _fused_group16(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale, interpret=False,
    )


def attention_group16_interpret(*, query, key, value, bias, mask, scale):
    return _fused_group16(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale, interpret=True,
    )
