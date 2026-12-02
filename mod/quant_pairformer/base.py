"""JAX reference for the single-component INT8 Q/K path."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class PackedProjection(NamedTuple):
    values: jax.Array
    scales: jax.Array


class QuantizedQK(NamedTuple):
    values: jax.Array
    scales: jax.Array


def _groups(depth, group_size):
    if group_size <= 0 or depth % group_size:
        raise ValueError(f"group_size={group_size} must divide head_dim={depth}")
    return depth // group_size


def _step(peak):
    return jnp.where(peak > 0, peak / 127.0, 1.0)


def _round_int8(values):
    # JAX 0.10.2 Pallas/Triton has no lowering for lax.round.
    clipped = jnp.clip(values, -127, 127)
    lower = jnp.floor(clipped)
    integer = lower.astype(jnp.int32)
    fraction = clipped - lower
    up = (fraction > 0.5) | ((fraction == 0.5) & ((integer & 1) != 0))
    return (integer + up.astype(jnp.int32)).astype(jnp.int8)


def pack_weights(weights, *, group_size, scales=None):
    """Pack [C,H,D] weights, optionally prefixed by physical Haiku layer axes."""
    weights = jnp.asarray(weights, dtype=jnp.float32)
    channels, heads, depth = weights.shape[-3:]
    groups = _groups(depth, group_size)
    grouped = weights.reshape(*weights.shape[:-3], channels, heads, groups, group_size)
    expected = (*weights.shape[:-3], heads, groups)
    if scales is None:
        scales = _step(jnp.max(jnp.abs(grouped), axis=(-4, -1)))
    else:
        scales = jnp.asarray(scales, dtype=jnp.float32)
        if scales.shape != expected:
            raise ValueError(f"expected weight scales {expected}, got {scales.shape}")
    values = _round_int8(grouped / scales[..., None, :, :, None]).reshape(weights.shape)
    return PackedProjection(values, scales)


def quantize_inputs(activation):
    """Quantize each transposed or untransposed pair vector using a scalar scale."""
    activation = activation.astype(jnp.float32)
    step = _step(jnp.max(jnp.abs(activation), axis=-1, keepdims=True))
    return _round_int8(activation / step), step[..., 0]


def requantize_projection(accumulator, input_scale, weight_scale, *, shared):
    """Requantize an integer projection using s_x*s_w/s_output as the multiplier."""
    heads, depth = accumulator.shape[-2:]
    groups = weight_scale.shape[-1]
    group_size = depth // groups
    grouped = accumulator.reshape(*accumulator.shape[:-2], heads, groups, group_size)
    input_scale = input_scale[..., None, None]
    if shared:
        if groups != 1:
            raise ValueError("shared scale requires one scale per head")
        multiplier = input_scale
        output_scale = jnp.broadcast_to(weight_scale, grouped.shape[:-1])
    else:
        step = _step(jnp.max(jnp.abs(grouped), axis=-1).astype(jnp.float32))
        multiplier = jnp.reciprocal(step)
        output_scale = input_scale * weight_scale * step
    values = _round_int8(grouped * multiplier[..., None]).reshape(accumulator.shape)
    return QuantizedQK(values, output_scale)


def project_integer(activation, packed, *, shared=False):
    integers, scales = quantize_inputs(activation)
    accumulator = jnp.einsum(
        "...c,chd->...hd", integers, packed.values, preferred_element_type=jnp.int32,
    )
    return requantize_projection(accumulator, scales, packed.scales, shared=shared)


def quantize_qk(values, *, group_size, scales=None):
    """Quantize a frozen preprojected tensor for an isolated QK ablation."""
    depth = values.shape[-1]
    groups = _groups(depth, group_size)
    grouped = values.astype(jnp.float32).reshape(*values.shape[:-1], groups, group_size)
    if scales is None:
        scales = _step(jnp.max(jnp.abs(grouped), axis=-1))
    else:
        scales = jnp.broadcast_to(jnp.asarray(scales, jnp.float32), grouped.shape[:-1])
    return QuantizedQK(_round_int8(grouped / scales[..., None]).reshape(values.shape), scales)


def attention_int8(query, key, value, bias, mask, scale):
    """Apply the scaled INT32 QK result, shared bias, key mask and FP32 PV."""
    count, length, heads, depth = query.values.shape
    if query.values.shape != key.values.shape or query.values.shape != value.shape:
        raise ValueError("Q, K and V must share the [I,N,H,D] shape")
    if query.scales.shape != key.scales.shape or query.scales.shape[:3] != (count, length, heads):
        raise ValueError("Q/K scales must share the [I,N,H,G] shape")
    groups = query.scales.shape[-1]
    group_size = depth // groups
    mask = jnp.broadcast_to(mask.reshape(mask.shape[0], length), (count, length))
    bias = bias.reshape(heads, length, length)
    query_tile = min(length, 128)
    tiles = (length + query_tile - 1) // query_tile
    padding = tiles * query_tile - length
    padded_bias = jnp.pad(bias, ((0, 0), (0, padding), (0, 0)))

    def attend_row(arguments):
        q, sq, k, sk, v, keep = arguments
        q = jnp.pad(q, ((0, padding), (0, 0), (0, 0)))
        sq = jnp.pad(sq, ((0, padding), (0, 0), (0, 0)))
        v = v.astype(jnp.float32)

        def evaluate_tile(tile):
            start = tile * query_tile
            q_tile = jax.lax.dynamic_slice_in_dim(q, start, query_tile, axis=0)
            sq_tile = jax.lax.dynamic_slice_in_dim(sq, start, query_tile, axis=0)
            scores = jnp.zeros((heads, query_tile, length), dtype=jnp.float32)
            for index in range(groups):
                channels = slice(index * group_size, (index + 1) * group_size)
                integer_scores = jnp.einsum(
                    "qhd,khd->hqk", q_tile[..., channels], k[..., channels],
                    preferred_element_type=jnp.int32,
                )
                scores += integer_scores.astype(jnp.float32) * (
                    sq_tile[:, :, index].T[:, :, None] * sk[:, :, index].T[:, None, :]
                )
            bias_tile = jax.lax.dynamic_slice_in_dim(padded_bias, start, query_tile, axis=1)
            scores = jnp.where(keep[None, None, :], scores * scale + bias_tile, -jnp.inf)
            probability = jax.nn.softmax(scores, axis=-1)
            return jnp.einsum("hqk,khd->qhd", probability, v)

        return jax.lax.cond(
            jnp.any(keep),
            lambda: jax.lax.map(evaluate_tile, jnp.arange(tiles)).reshape(-1, heads, depth)[:length],
            lambda: jnp.broadcast_to(jnp.mean(v, axis=0), (length, heads, depth)),
        )

    out = jax.lax.map(attend_row, (query.values, query.scales, key.values, key.scales, value, mask))
    return out.astype(value.dtype)


def calibrate_shared(weights, projected):
    """Choose one weight/output step per head from calibration tensors only."""
    weights = np.asarray(weights, dtype=np.float32)
    projected = np.asarray(projected, dtype=np.float32)
    if weights.shape[-2:] != projected.shape[-2:]:
        raise ValueError("weights and calibration outputs must have the same H and D")
    if not np.isfinite(weights).all() or not np.isfinite(projected).all():
        raise ValueError("nonfinite values in shared-scale calibration")

    def quantify(samples, step):
        integer = np.rint(samples / step)
        restored = np.clip(integer, -127, 127) * step
        signal = np.linalg.norm(samples)
        error = np.linalg.norm(restored - samples) / signal if signal else 0.0
        return float(error), float(np.mean(np.abs(integer) > 127))

    scales, diagnostics = [], []
    for head in range(weights.shape[-2]):
        w, output = weights[..., head, :], projected[..., head, :]
        peak_w, peak_output = np.max(np.abs(w)), np.max(np.abs(output))
        peaks = [peak for peak in (peak_w, peak_output) if peak > 0]
        options = np.geomspace(min(peaks) / 254.0, max(peaks) / 127.0, 33) if peaks else [1.0]
        samples = [(step, quantify(w, step), quantify(output, step)) for step in options]
        step, (w_error, w_clip), (q_error, q_clip) = min(
            samples, key=lambda item: item[1][0] ** 2 + item[2][0] ** 2,
        )
        scales.append(step)
        diagnostics.append({"head": head, "scale": float(step), "weight_relative_l2": w_error,
                            "output_relative_l2": q_error, "weight_clip": w_clip, "output_clip": q_clip})
    return np.asarray(scales, dtype=np.float32)[:, None], diagnostics
