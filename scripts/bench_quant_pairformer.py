"""Time a matched full AF3 triangle-attention module on one JAX device."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=(128, 512, 2560), required=True)
    parser.add_argument("--variant", choices=("native", "flash", "shared-base", "shared-fused",
                                             "independent-base", "independent-fused"), required=True)
    parser.add_argument("--direction", choices=("starting", "ending"), default="starting")
    parser.add_argument("--group-size", type=int, choices=(0, 16), default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--cpu-interpret", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from absl import flags
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from alphafold3.model import model_config
    from alphafold3.model.network import modules
    from mod.flash_pairformer.kernels import fpf_pallas_serve as tables
    from mod.flash_pairformer.kernels import triattn_pallas as flash
    from mod.quant_pairformer import af3, base, fused

    flags.FLAGS([sys.argv[0]])
    device = jax.devices()[0]
    if not args.cpu_interpret and tables.compute_capability() != "8.0":
        parser.error("GPU benchmark requires an A100")
    transpose = args.direction == "ending"
    config = model_config.GlobalConfig(
        final_init="linear", flash_attention_implementation="xla" if args.cpu_interpret else "triton",
    )

    def native(act, mask):
        return modules.GridSelfAttention(modules.GridSelfAttention.Config(), config,
                                         transpose, name="bench")(act, mask)

    stock = hk.without_apply_rng(hk.transform(native))
    initial = jnp.zeros((64, 64, 128), dtype=jnp.bfloat16)
    weights = stock.init(jax.random.key(0), initial, jnp.ones((64, 64), bool))
    layout = {scope.split("/")[-1]: values for scope, values in weights.items()}
    table = tables.attn_cfg(args.tokens, cc="8.0")
    params = flash.attn_params_from_haiku(layout)
    act = jax.random.normal(jax.random.key(1), (args.tokens, args.tokens, 128), dtype=jnp.bfloat16)
    keep = jnp.arange(args.tokens) < int(0.9 * args.tokens)
    mask = keep[:, None] & keep[None, :]
    offline_ms = None
    if args.variant == "native":
        operation, operands = stock.apply, (weights, act, mask)
    elif args.variant == "flash":
        def operation(p, x, m):
            return flash.grid_self_attention_fused(x, m, p, transpose=transpose,
                                                   ending_bias_transposed=False, cfg=table,
                                                   interpret=args.cpu_interpret)
        operands = (params, act, mask)
    else:
        mode, stage = args.variant.split("-")
        shared = mode == "shared"
        heads, depth = params["H"], params["D"]
        start = time.perf_counter()
        sample = flash._ln(act[0].astype(jnp.float32), params["ln_scale"], params["ln_offset"])
        packed = []
        for name in ("wq_t", "wk_t"):
            weight = params[name].reshape(-1, heads, depth)
            step = None
            if shared:
                projected = (sample @ params[name]).reshape(-1, heads, depth)
                step, _ = base.calibrate_shared(weight, projected)
            packed.append(base.pack_weights(weight, group_size=depth if shared else args.group_size or depth,
                                            scales=step))
        jax.block_until_ready(packed)
        offline_ms = (time.perf_counter() - start) * 1000

        def operation(p, wq, wk, x, m):
            if stage == "base":
                return af3.grid_self_attention_base(x, m, p, wq, wk, transpose=transpose, shared=shared)
            return fused.grid_self_attention_int8(x, m, p, wq, wk, transpose=transpose,
                                                  shared=shared, cfg=table, interpret=args.cpu_interpret)
        operands = (params, *packed, act, mask)

    # H and D describe the shape and are static inside the compiled kernel.
    if args.variant != "native":
        dynamic_params = {name: value for name, value in operands[0].items() if name not in ("H", "D")}
        static_shape = {name: params[name] for name in ("H", "D")}
        original = operation

        def operation(p, *arguments):
            return original(p | static_shape, *arguments)
        operands = (dynamic_params, *operands[1:])

    jax.block_until_ready(operands)
    start = time.perf_counter()
    compiled = jax.jit(operation).lower(*operands).compile()
    compile_ms = (time.perf_counter() - start) * 1000

    def time_once():
        start = time.perf_counter()
        compiled(*operands).block_until_ready()
        return (time.perf_counter() - start) * 1000

    first_ms = time_once()
    for _ in range(args.warmup):
        time_once()
    durations = [time_once() for _ in range(args.repeats)]
    memory = compiled.memory_analysis()
    stats = device.memory_stats() or {}
    payload = {
        "device": device.device_kind, "jax": jax.__version__, "tokens": args.tokens,
        "direction": args.direction, "variant": args.variant, "group_size": args.group_size,
        "synthetic": True, "compile_ms": compile_ms, "first_ms": first_ms,
        "offline_ms": offline_ms, "median_ms": statistics.median(durations),
        "samples_ms": durations, "peak_device_bytes_in_use": stats.get("peak_bytes_in_use"),
        "compiled_memory": {name: getattr(memory, name, None) for name in (
            "temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes",
        )},
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
