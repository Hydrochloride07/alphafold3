"""Bind prepacked INT8 projections to the AF3 FlashPairformer add-on."""

from contextlib import contextmanager
from functools import cached_property
import json
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from mod.flash_pairformer import af3 as flash
from mod.flash_pairformer.kernels import triattn_pallas as kernels

from . import base


STACK_NAMES = {
    "trunk_pairformer": "trunk",
    "msa_stack": "msa",
    "template_embedding_iteration": "template",
}


def selected_stack(scope):
    for part in scope.split("/"):
        if part in STACK_NAMES:
            return STACK_NAMES[part]
    return None


def _groups(depth, group_size):
    return min(depth, group_size) if group_size else depth


def prepare_params(parameters, *, mode, group_size=0, calibration=None):
    """Add packed parameters alongside stock leaves, preserving layer-stack axes."""
    result = hk.data_structures.to_mutable_dict(parameters)
    prepared = set()
    for scope, leaves in parameters.items():
        owner, _, name = scope.rpartition("/")
        if name not in ("q_projection", "k_projection") or selected_stack(owner) is None:
            continue
        # The native checkpoint's Q and K parameters are [..., H, D, C].
        weights = jnp.asarray(leaves["weights"], dtype=jnp.bfloat16).transpose(
            *range(leaves["weights"].ndim - 3), -1, -3, -2,
        )
        depth = weights.shape[-1]
        shared = mode == "shared"
        step = None
        if shared:
            try:
                step = np.asarray(calibration[scope], dtype=np.float32)
            except (KeyError, TypeError) as error:
                raise ValueError(f"shared calibration missing for {scope}") from error
            if not np.isfinite(step).all() or (step <= 0).any():
                raise ValueError(f"invalid shared calibration for {scope}")
        packed = base.pack_weights(weights, group_size=depth if shared else _groups(depth, group_size), scales=step)
        destination = result.setdefault(owner, {})
        prefix = "int8_" + name[0]
        destination[prefix + "_values"] = np.asarray(packed.values)
        destination[prefix + "_scales"] = np.asarray(packed.scales)
        prepared.add((selected_stack(owner), name[0]))

    expected = {(stack, projection) for stack in STACK_NAMES.values() for projection in ("q", "k")}
    if prepared != expected:
        raise ValueError(f"checkpoint is missing quantized projection stacks: {sorted(expected - prepared)}")
    return result


def _get_packed(prefix, channels, heads, depth, groups):
    return base.PackedProjection(
        hk.get_parameter(prefix + "_values", (channels, heads, depth), jnp.int8),
        hk.get_parameter(prefix + "_scales", (heads, groups), jnp.float32),
    )


def grid_self_attention_base(act, pair_mask, params, query_weights, key_weights, *, transpose, shared):
    """End-to-end JAX reference using the Flash BF16 prologue/epilogue rounding."""
    length, _, channels = act.shape
    heads, depth = params["H"], params["D"]
    normalized = kernels._ln(
        act.reshape(-1, channels).astype(jnp.float32), params["ln_scale"], params["ln_offset"],
    ).reshape(act.shape).astype(jnp.bfloat16)
    oriented = normalized.swapaxes(0, 1) if transpose else normalized
    query = base.project_integer(oriented, query_weights, shared=shared)
    key = base.project_integer(oriented, key_weights, shared=shared)

    def dot(x, weights):
        return jnp.matmul(x, weights, preferred_element_type=jnp.float32)

    value = dot(oriented, params["wv2"]).astype(act.dtype).reshape(length, length, heads, depth)
    bias = dot(normalized, params["wb16"]).astype(act.dtype)[..., :heads].transpose(2, 0, 1)
    output = base.attention_int8(query, key, value, bias[None], pair_mask.T > 0, depth ** -0.5)
    output = output.reshape(length, length, heads * depth)
    gate = jax.nn.sigmoid(dot(oriented, params["wg_t"]))
    activated = (output.astype(jnp.float32) * gate).astype(jnp.bfloat16)
    output = dot(activated, params["wo"]).astype(act.dtype)
    return output.swapaxes(0, 1) if transpose else output


def _block_hook(mode, stage, group_size):
    shared = mode == "shared"

    def hook(module, act, pair_mask, params, cfg, context):
        if selected_stack(module.module_name) is None or hk.running_init():
            return None
        heads, depth = params["H"], params["D"]
        groups = 1 if shared else depth // _groups(depth, group_size)
        query = _get_packed("int8_q", act.shape[-1], heads, depth, groups)
        key = _get_packed("int8_k", act.shape[-1], heads, depth, groups)
        transpose = bool(module.transpose)
        if stage == "base":
            output = grid_self_attention_base(
                act, pair_mask, params, query, key, transpose=transpose, shared=shared,
            )
        else:
            from . import fused

            if context["cc"] != "8.0":
                raise ValueError("the fused INT8 implementation requires A100 compute capability 8.0")
            output = fused.grid_self_attention_int8(
                act, pair_mask, params, query, key, transpose=transpose, shared=shared,
                cfg=cfg, interpret=context["interpret"],
            )
        return output, f"quant:{mode}:{stage}"

    return hook


@contextmanager
def installed(runner, *, mode, stage, group_size=0, calibration_path=None,
              interpret=False, runtime_records=False):
    """Install the inference adapter and prepare weights once per model runner."""
    if mode not in ("shared", "independent") or stage not in ("base", "fused"):
        raise ValueError(f"invalid quant mode or stage: {mode}/{stage}")
    if mode == "shared" and calibration_path is None:
        raise ValueError("shared INT8 requires a frozen calibration JSON")
    calibration = None
    if calibration_path is not None:
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))["scales"]
    stock_runner = runner.ModelRunner

    class QuantizedModelRunner(stock_runner):
        @cached_property
        def model_params(self):
            return prepare_params(super().model_params, mode=mode, group_size=group_size,
                                  calibration=calibration)

    flash.install("both", block_hook=_block_hook(mode, stage, group_size),
                  interpret=interpret, runtime_records=runtime_records)
    runner.ModelRunner = QuantizedModelRunner
    try:
        yield
    finally:
        runner.ModelRunner = stock_runner
        flash.uninstall()
