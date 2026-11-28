"""Benchmark AF3 Pairformer INT8 operators against their BF16 paths.

Replay NPZ keys are described by --help. Save BF16 arrays as FP32 in NPZ
because NumPy archives do not preserve the BF16 dtype across processes.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tokamax
from absl import flags

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mod.pairformer_int8 import kernels

EQUATIONS = {
    "triangle-outgoing": "cik,cjk->cij",
    "triangle-incoming": "ckj,cki->cij",
}
OPERATORS = ("transition", *EQUATIONS)
REPLAY_FIELDS = """Replay NPZ schema for each requested operator
  transition_{act,norm_scale,norm_offset,glu_weights,output_weights}
  triangle_outgoing_{act,mask,norm_scale,norm_offset,glu_weights,center_scale,
                     center_offset,output_weights,gating_weights}
  triangle_incoming_{...} (same fields as outgoing)

  act is [N,N,C], mask is [N,N], and scale and offset are [C].
  The gate and up branch are stacked at axis 1 of glu_weights [C,2,H].
  For transition, H is the actual expansion width and output_weights is [H,C].
  For triangle, H is 2*C, with interleaved left and right projection
  channels. Both output_weights and gating_weights are [C,C].
  Each operator uses its own frozen input, normalization parameters and weights.
"""


def _positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=REPLAY_FIELDS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--synthetic", action="store_true")
    inputs.add_argument("--replay-npz", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--operator", action="append", choices=OPERATORS)
    parser.add_argument("--tokens", type=_positive_int, default=128)
    parser.add_argument("--channels", type=_positive_int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=_positive_int, default=3)
    parser.add_argument("--repeats", type=_positive_int, default=10)
    return parser.parse_args()


def _field_shapes(tokens, channels, hidden, *, triangle):
    shapes = {
        "act": (tokens, tokens, channels),
        "norm_scale": (channels,),
        "norm_offset": (channels,),
        "glu_weights": (channels, 2, hidden),
        "output_weights": (channels if triangle else hidden, channels),
    }
    if triangle:
        shapes.update(
            mask=(tokens, tokens),
            center_scale=(channels,),
            center_offset=(channels,),
            gating_weights=(channels, channels),
        )
    return shapes


def _make_synthetic(args, operator):
    triangle = operator in EQUATIONS
    tokens, channels = args.tokens, args.channels
    hidden = (2 if triangle else 4) * channels
    rng = np.random.default_rng([args.seed, OPERATORS.index(operator)])
    values = {}
    for key, shape in _field_shapes(
        tokens, channels, hidden, triangle=triangle
    ).items():
        if key.endswith("_scale"):
            values[key] = np.ones(shape, dtype=np.float32)
        elif key.endswith("_offset"):
            values[key] = np.zeros(shape, dtype=np.float32)
        elif key == "mask":
            valid = np.arange(tokens) < max(1, int(tokens * 0.9))
            values[key] = np.outer(valid, valid)
        else:
            value = rng.standard_normal(shape, dtype=np.float32)
            if key.endswith("_weights"):
                value *= shape[0] ** -0.5
            values[key] = value
    return values


def _load_replay(npz, operator):
    triangle = operator in EQUATIONS
    prefix = operator.replace("-", "_") + "_"
    act = npz[prefix + "act"]
    if act.ndim != 3 or act.shape[0] != act.shape[1] or min(act.shape) == 0:
        raise ValueError(
            f"{prefix}act must have nonempty shape [N,N,C], got {act.shape}"
        )
    tokens, _, channels = act.shape
    weights = npz[prefix + "glu_weights"]
    if weights.ndim != 3 or weights.shape[-1] == 0:
        raise ValueError(f"{prefix}glu_weights must have nonempty shape [C,2,H]")
    hidden = 2 * channels if triangle else weights.shape[-1]
    values = {}
    for key, shape in _field_shapes(
        tokens, channels, hidden, triangle=triangle
    ).items():
        if key == "act":
            value = act
        elif key == "glu_weights":
            value = weights
        else:
            value = npz[prefix + key]
        if value.shape != shape:
            raise ValueError(f"{prefix}{key} has shape {value.shape}, expected {shape}")
        if value.dtype.kind not in "bifu" or not np.all(np.isfinite(value)):
            raise ValueError(f"{prefix}{key} must be a finite real array")
        values[key] = value
    return values


def _device_inputs(values):
    return {
        key: jnp.asarray(
            value,
            dtype=jnp.float32 if key.endswith(("_scale", "_offset")) else jnp.bfloat16,
        )
        for key, value in values.items()
    }


def _layer_norm(x, scale, offset, axis=-1):
    # Match AF3's FP32 Haiku fast variance and BF16 return.
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=axis, keepdims=True)
    variance = jnp.mean(jnp.square(x32), axis=axis, keepdims=True) - jnp.square(mean)
    if axis == 0:
        scale, offset = scale[:, None, None], offset[:, None, None]
    return ((x32 - mean) * (scale * jax.lax.rsqrt(variance + 1e-5)) + offset).astype(
        x.dtype
    )


def _linear(x, weights):
    return jnp.einsum("...a,ah->...h", x, weights)


def _glu(x, weights, *, activation, mode):
    if mode == "bf16":
        implementation = "xla" if jax.default_backend() == "cpu" else None
        return tokamax.gated_linear_unit(
            x, weights, activation=activation, implementation=implementation
        )
    return kernels.glu(x, weights, activation=activation, mode=mode)


def _transition(data, weights, *, mode):
    normalized = _layer_norm(data["act"], data["norm_scale"], data["norm_offset"])
    glu = _glu(normalized, weights, activation=jax.nn.swish, mode=mode)
    return {
        "normalized_input": normalized,
        "glu": glu,
        "output": _linear(glu, data["output_weights"]),
    }


def _triangle_tail(data, normalized, projection, *, equation, mode):
    tokens, _, channels2 = projection.shape
    # AF3 groups projection channels in (left,right) pairs per channel.
    operands = (projection.transpose(2, 0, 1) * data["mask"][None]).reshape(
        channels2 // 2, 2, tokens, tokens
    )
    left, right = operands[:, 0], operands[:, 1]
    if mode == "a8a8":
        contracted = kernels.triangle_contract(left, right, equation)
    else:
        contracted = jnp.einsum(equation, left, right)
    center = _layer_norm(
        contracted, data["center_scale"], data["center_offset"], axis=0
    ).transpose(1, 2, 0)
    projected = _linear(center, data["output_weights"])
    output_gate = jax.nn.sigmoid(_linear(normalized, data["gating_weights"]))
    return {
        "masked_left": left.transpose(1, 2, 0),
        "masked_right": right.transpose(1, 2, 0),
        "contraction": contracted.transpose(1, 2, 0),
        "center_normalized": center,
        "output_projection": projected,
        "output_gate": output_gate,
        "output": projected * output_gate,
    }


def _triangle(data, weights, *, equation, mode):
    normalized = _layer_norm(data["act"], data["norm_scale"], data["norm_offset"])
    glu = _glu(normalized, weights, activation=jax.nn.sigmoid, mode=mode)
    return {
        "normalized_input": normalized,
        "glu": glu,
        **_triangle_tail(data, normalized, glu, equation=equation, mode="bf16"),
    }


def _errors(reference, candidate):
    # Pair rows are vectors across channels. Transposed contraction stages
    # also arrive here in [N,N,C] layout.
    if candidate.shape != reference.shape or candidate.dtype != reference.dtype:
        raise ValueError(
            f"Candidate {candidate.shape} {candidate.dtype} differs from "
            f"reference {reference.shape} {reference.dtype}"
        )
    reference = reference.astype(jnp.float32)
    candidate = candidate.astype(jnp.float32)
    diff = candidate - reference
    reference_rows, diff_rows = jax.device_get(
        (jnp.sum(jnp.square(reference), axis=-1), jnp.sum(jnp.square(diff), axis=-1))
    )
    reference_l2 = np.sqrt(reference_rows.sum(dtype=np.float64))
    diff_l2 = np.sqrt(diff_rows.sum(dtype=np.float64))
    if not np.isfinite(reference_l2) or not np.isfinite(diff_l2):
        raise ValueError("Nonfinite output in accuracy comparison")
    nonzero_ref = reference_rows > 0
    row_relative = np.sqrt(diff_rows[nonzero_ref] / reference_rows[nonzero_ref])
    row_absolute = np.sqrt(diff_rows)

    def tail(rows):
        if not rows.size:
            return None
        return {
            "p95": float(np.percentile(rows, 95)),
            "p99": float(np.percentile(rows, 99)),
            "p99_9": float(np.percentile(rows, 99.9)),
            "max": float(rows.max()),
        }

    return {
        "shape": list(reference.shape),
        "relative_l2": float(diff_l2 / reference_l2) if reference_l2 else None,
        "absolute_l2": float(diff_l2),
        "row_relative_l2": tail(row_relative),
        "row_absolute_l2": tail(row_absolute),
        "zero_reference_rows": int((~nonzero_ref).sum()),
    }


def _timing(operator, inputs, args):
    def output_only(*values):
        return operator(*values)["output"]

    run = jax.jit(output_only).lower(*inputs).compile()
    for _ in range(args.warmup):
        jax.block_until_ready(run(*inputs))
    samples_ms = []
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        jax.block_until_ready(run(*inputs))
        samples_ms.append((time.perf_counter_ns() - start) / 1e6)
    timing = {
        "samples_ms": samples_ms,
        "median_ms": float(np.median(samples_ms)),
        "p95_ms": float(np.percentile(samples_ms, 95)),
    }
    if jax.default_backend() == "gpu":
        hlo = run.as_text()
        timing["xla_custom_call_targets"] = sorted(set(re.findall(
            r'custom_call_target="([^"]+)"', hlo,
        ))) if hlo is not None else None
    return timing


def _compare(operator, modes, args):
    results = {}
    reference = None
    for mode, inputs in modes.items():
        run = partial(operator, mode=mode)
        timing = _timing(run, inputs, args)
        stages = jax.block_until_ready(jax.jit(run)(*inputs))
        if reference is None:
            reference = stages
        errors = {key: _errors(value, stages[key]) for key, value in reference.items()}
        results[mode] = {"timing": timing, "error_vs_bf16": errors}
    baseline_ms = results["bf16"]["timing"]["median_ms"]
    for result in results.values():
        result["speedup_vs_bf16"] = baseline_ms / result["timing"]["median_ms"]
    return results, reference


def _run_operator(name, values, args):
    source_weights = jnp.asarray(values["glu_weights"], dtype=jnp.float32)
    weights = source_weights.astype(jnp.bfloat16)
    data = _device_inputs(
        {key: value for key, value in values.items() if key != "glu_weights"}
    )
    packed = jax.block_until_ready(jax.jit(kernels.prepare_glu_weights)(source_weights))
    jax.block_until_ready((data, weights))
    modes = {
        "bf16": (data, weights),
        "w8a16": (data, packed),
        "w8a8": (data, packed),
    }
    operator = _transition
    if name in EQUATIONS:
        operator = partial(_triangle, equation=EQUATIONS[name])
    full, reference = _compare(operator, modes, args)
    result = {
        "input_shape": list(data["act"].shape),
        "glu_weight_shape": list(weights.shape),
        "normalized_glu_operator": full,
    }
    if name in EQUATIONS:
        # Freeze the BF16 normalized input and pre-mask projection for both
        # contraction runs. Mask/layout work and the full tail are timed.
        contraction_inputs = (data, reference["normalized_input"], reference["glu"])
        tail, _ = _compare(
            partial(_triangle_tail, equation=EQUATIONS[name]),
            {"bf16": contraction_inputs, "a8a8": contraction_inputs},
            args,
        )
        result["equation"] = EQUATIONS[name]
        result["contraction_and_postprocessing"] = tail
    return result


def _benchmark(args, npz=None):
    results = {}
    for name in dict.fromkeys(args.operator or OPERATORS):
        values = _make_synthetic(args, name) if npz is None else _load_replay(npz, name)
        results[name] = _run_operator(name, values, args)
    return results


def main():
    args = _parse_args()
    # Tokamax reads its Abseil flags lazily. The benchmark's options already
    # belong to argparse, so initialize Abseil with no CLI options.
    if not flags.FLAGS.is_parsed():
        flags.FLAGS([sys.argv[0]])
    if args.backend != "auto":
        jax.config.update("jax_platforms", "cpu" if args.backend == "cpu" else "cuda")
    if args.synthetic:
        source = {"type": "synthetic", "seed": args.seed}
        results = _benchmark(args)
    else:
        path = args.replay_npz.resolve()
        if args.output_json.resolve() == path:
            raise SystemExit("The replay NPZ and output JSON must be different paths")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as replay:
                results = _benchmark(args, replay)
        source = {"type": "frozen_replay", "path": str(path), "sha256": digest}
    artifact = {
        "schema_version": 1,
        "source": source,
        "backend": jax.default_backend(),
        "bf16_glu_implementation": (
            "tokamax_xla" if jax.default_backend() == "cpu" else "tokamax_auto"
        ),
        "weight_preparation": (
            "INT8 prepacking from source weights; BF16 reference casts source weights to BF16"
        ),
        "devices": [str(device.device_kind) for device in jax.local_devices()],
        "jax_version": jax.__version__,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "timing_scope": "JIT-compiled output only; synchronized; excludes weight packing",
        "operators": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
