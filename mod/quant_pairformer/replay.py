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
