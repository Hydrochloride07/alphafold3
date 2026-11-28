"""Contact-directed triangle attention with tiled online softmax."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from mod.triattn import sageattention2pp as base

MODES = ("baseline", "int8", "contact-fp16", "contact-residual", "contact-mixed")
KERNEL = "mod.triattn.contact_precision:attention"
_routing = ContextVar("contact_precision_routing", default=None)


@contextmanager
def route(fixed, tokens, *, use_triton=True, qk_bits=8):
    """Bind the fixed-node FP16 and sequence-token residual masks for tracing."""
    handle = _routing.set((fixed, tokens, use_triton, qk_bits))
    try:
        yield
    finally:
        _routing.reset(handle)


def attention(*, query, key, value, bias, mask, scale):
    routing = _routing.get()
    if routing is None:
        raise RuntimeError("Contact precision kernel requires explicit routing masks")
    fixed, tokens, use_triton, qk_bits = routing
    return mixed_attention(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
        fixed_fp16=fixed, residual_tokens=tokens, use_triton=use_triton, qk_bits=qk_bits,
    )


def triton_supported(device):
    """Pallas Triton requires an Ampere-or-newer CUDA device."""
    if device.platform != "gpu":
        return True
    try:
        return float(device.compute_capability) >= 8
    except (AttributeError, TypeError, ValueError):
        return False


def _half_dot(left, right):
    return jnp.dot(
        left.astype(jnp.float16), right.astype(jnp.float16),
        preferred_element_type=jnp.float32,
    )


def _triton_half_dot(left, right):
    return plgpu.dot(left.astype(jnp.float16), right.astype(jnp.float16))


def _any_on_tile(bits):
    # Pallas Triton lowers integer max, while boolean reduce_or is unsupported.
    return bits.astype(jnp.int32).max() != 0


def _scan(q, q_terms, q_mean, q_contacts, fixed_fp16, load, *,
          key_blocks, scale, half_dot):
    q_main, q_residual = q_terms
    query_tile, dim = q.shape
    correct_query = _any_on_tile(q_contacts)

    def step(index, state):
        k, centered_k, (k_main, k_residual), k_contacts, value, bias, keep = load(index)

        def update(state):
            row_max, denominator, numerator = state

            def quantized_logits():
                logits = base._qk_dot((q_main,), (k_main,))
                logits = jax.lax.cond(
                    correct_query,
                    lambda x: x + jnp.where(
                        q_contacts[:, None], base._qk_dot((q_residual,), (k_main,)), 0.0
                    ),
                    lambda x: x,
                    logits,
                )
                logits = jax.lax.cond(
                    _any_on_tile(k_contacts & keep),
                    lambda x: x + jnp.where(
                        k_contacts[None, :], base._qk_dot((q_main,), (k_residual,)), 0.0
                    ),
                    lambda x: x,
                    logits,
                )
                return logits + (q_mean * centered_k).sum(axis=-1)

            logits = jax.lax.cond(
                fixed_fp16, lambda: half_dot(q, k.T), quantized_logits,
            )
            logits = jnp.where(keep, logits * scale + bias, -jnp.inf)
            next_max = jnp.maximum(row_max, logits.max(axis=-1, keepdims=True))
            safe_max = jnp.where(jnp.isneginf(next_max), 0.0, next_max)
            rescale = jnp.exp(row_max - safe_max)
            weights = jnp.exp(logits - safe_max)
            return (
                next_max,
                denominator * rescale + weights.sum(axis=-1, keepdims=True),
                numerator * rescale + half_dot(weights, value),
            )

        return jax.lax.cond(_any_on_tile(keep), update, lambda state: state, state)

    initial = (
        jnp.full((query_tile, 1), -jnp.inf, jnp.float32),
        jnp.zeros((query_tile, 1), jnp.float32),
        jnp.zeros((query_tile, dim), jnp.float32),
    )
    _, denominator, numerator = jax.lax.fori_loop(0, key_blocks, step, initial)
    return numerator / denominator


def _forward_xla(q, q_terms, q_mean, q_contacts, k, centered_k, k_terms,
                 k_contacts, value, bias, keep, mean, fixed, scale, *,
                 dtype, vectorized=False):
    batch, heads, q_blocks, q_tile, _ = q.shape
    k_blocks, k_tile = keep.shape[1:]

    def program(index):
        row_head, block = divmod(index, q_blocks)
        row, head = divmod(row_head, heads)
        at = (row, head, block)

        def load(key_block):
            kt = (row, head, key_block)
            bias_tile = jax.lax.dynamic_slice(
                bias, (head, block * q_tile, key_block * k_tile), (1, q_tile, k_tile),
            )[0]
            return (
                k[kt], centered_k[kt], jax.tree.map(lambda x: x[kt], k_terms),
                k_contacts[key_block], value[kt], bias_tile, keep[row, key_block],
            )

        return jax.lax.cond(
            jnp.any(keep[row]),
            lambda: _scan(
                q[at], jax.tree.map(lambda x: x[at], q_terms), q_mean[at],
                q_contacts[block], fixed[row], load, key_blocks=k_blocks,
                scale=scale, half_dot=_half_dot,
            ),
            lambda: jnp.broadcast_to(mean[row, head], q.shape[-2:]),
        ).astype(dtype)

    count = batch * heads * q_blocks
    # Bound intermediate memory from vectorized gathers on pre-Ampere GPUs.
    batch_size = min(count, 64, max(1, 8192 // (k_blocks * k_tile)))
    return jax.lax.map(
        program, jnp.arange(count), batch_size=batch_size if vectorized else None,
    ).reshape(q.shape)


def _forward_cuda(q, q_terms, q_mean, q_contacts, k, centered_k, k_terms,
                  k_contacts, value, bias, keep, mean, fixed, scale, *,
                  dtype, interpret=False):
    batch, heads, q_blocks, q_tile, dim = q.shape
    k_blocks, k_tile = keep.shape[1:]
    half_dot = _half_dot if interpret else _triton_half_dot

    def kernel(q_ref, qt, qm, qc, k_ref, ck, kt, kc, v, b, m, vm, f, active, sm, out):
        def load(index):
            cols = pl.dslice(index * k_tile, k_tile)
            return (
                k_ref[index], ck[index], jax.tree.map(lambda ref: ref[index], kt),
                kc[index], v[index], b[:, cols], m[index],
            )

        result = jax.lax.cond(
            active[...],
            lambda: _scan(
                q_ref[...], jax.tree.map(lambda ref: ref[...], qt), qm[...], qc[...],
                f[...], load, key_blocks=k_blocks, scale=sm[...], half_dot=half_dot,
            ),
            lambda: jnp.broadcast_to(vm[...], (q_tile, dim)),
        )
        out[...] = result.astype(dtype)

    def q_spec(x):
        return pl.BlockSpec((None, None, None, *x.shape[3:]),
                            lambda block, head, row: (row, head, block, 0, 0))

    def k_spec(x):
        return pl.BlockSpec((None, None, *x.shape[2:]),
                            lambda _, head, row: (row, head, 0, 0, 0))

    row_spec = pl.BlockSpec((None,), lambda _, __, row: (row,))
    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(q.shape, dtype),
        grid=(q_blocks, heads, batch),
        in_specs=(
            q_spec(q), jax.tree.map(q_spec, q_terms), q_spec(q_mean),
            pl.BlockSpec((None, q_tile), lambda block, *_: (block, 0)),
            k_spec(k), k_spec(centered_k), jax.tree.map(k_spec, k_terms),
            pl.BlockSpec((k_blocks, k_tile), lambda *_: (0, 0)),
            k_spec(value),
            pl.BlockSpec((None, q_tile, k_blocks * k_tile),
                         lambda block, head, _: (head, block, 0)),
            pl.BlockSpec((None, k_blocks, k_tile), lambda _, __, row: (row, 0, 0)),
            pl.BlockSpec((None, None, 1, dim), lambda _, head, row: (row, head, 0, 0)),
            row_spec, row_spec, pl.BlockSpec((), lambda *_: ()),
        ),
        out_specs=q_spec(q),
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
        interpret=interpret, name="contact_precision_attention",
    )(q, q_terms, q_mean, q_contacts, k, centered_k, k_terms, k_contacts,
      value, bias, keep, mean, fixed, keep.any(axis=(1, 2)), scale)


def mixed_attention(*, query, key, value, bias, mask, scale, fixed_fp16,
                    residual_tokens, interpret=False, use_triton=True, qk_bits=8):
    """Apply one fixed-node routing decision per row and one residual mask per token."""
    batch, length, heads, dim = query.shape
    if fixed_fp16.shape != (batch,) or residual_tokens.shape != (length,):
        raise ValueError("Routing masks must match the fixed-node and token axes")
    if not query.size:
        return query
    q_tile = min(length, base._QUERY_TILE)
    k_tile = base._KEY_TILE
    q_pad, k_pad = -length % q_tile, -length % k_tile

    def tile(x, padding, width):
        return jnp.pad(x, ((0, 0), (0, 0), (0, padding), (0, 0))).reshape(
            batch, heads, -1, width, dim,
        )

    q, k, v = (x.astype(jnp.float32).transpose(0, 2, 1, 3) for x in (query, key, value))
    valid = mask[:, 0, 0]
    value_mean = v.mean(axis=2, keepdims=True)
    key_valid = valid[:, None, :, None]
    safe_k = jnp.where(key_valid, k, 0.0)
    key_mean = safe_k.sum(axis=2, keepdims=True)
    key_mean /= jnp.maximum(valid.sum(axis=1), 1)[:, None, None, None]
    centered_k = tile(jnp.where(key_valid, k - key_mean, 0.0), k_pad, k_tile)
    q = tile(q, q_pad, q_tile)
    q_mean = q.mean(axis=-2, keepdims=True)
    limit = {4: 7.0, 8: 127.0}[qk_bits]
    q_terms, k_terms = (
        base._quantize(x, axis=-1, limit=limit, dtype=jnp.int8, components=2)
        for x in (q - q_mean, centered_k)
    )
    q_contacts = jnp.pad(residual_tokens, (0, q_pad)).reshape(-1, q_tile)
    k_contacts = jnp.pad(residual_tokens, (0, k_pad)).reshape(-1, k_tile)
    args = (
        q.astype(jnp.float16), q_terms, q_mean, q_contacts,
        tile(safe_k.astype(jnp.float16), k_pad, k_tile), centered_k, k_terms, k_contacts,
        tile(jnp.where(key_valid, v, 0.0).astype(jnp.float16), k_pad, k_tile),
        jnp.pad(bias[0].astype(jnp.float32), ((0, 0), (0, q_pad), (0, k_pad))),
        jnp.pad(valid, ((0, 0), (0, k_pad))).reshape(batch, -1, k_tile),
        value_mean, fixed_fp16, jnp.asarray(scale, jnp.float32),
    )
    xla = partial(_forward_xla, dtype=query.dtype)
    cuda = partial(_forward_cuda, dtype=query.dtype)
    if interpret:
        result = cuda(*args, interpret=True)
    elif use_triton and q_tile in (16, 32, 64, 128) and dim in (32, 64, 128):
        result = jax.lax.platform_dependent(*args, cuda=cuda, default=xla)
    else:
        result = xla(*args, vectorized=not use_triton)
    return result.reshape(batch, heads, length + q_pad, dim)[:, :, :length].transpose(0, 2, 1, 3)
