"""Replay projected INT8 Q/K and the complete module output on held-out AF3 captures."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


RELATIVE_L2 = 0.04


def fp64_attention(x, weights, event):
    def project(name):
        return np.einsum("inc,chd->inhd", x, weights[name].astype(np.float64), optimize=True)

    query, key = project("q_projection"), project("k_projection")
    val = event["value"].astype(np.float64)
    keep = event["mask"][0, 0, 0]
    if not np.any(keep):
        return np.broadcast_to(val.mean(axis=1, keepdims=True), val.shape)
    scores = np.einsum("bqhd,bkhd->bhqk", query, key[:, keep], optimize=True)
    scores *= float(event["scale"].item())
    scores += event["bias"][..., keep].astype(np.float64)
    scores -= scores.max(axis=-1, keepdims=True)
    probability = np.exp(scores)
    probability /= probability.sum(axis=-1, keepdims=True)
    return np.einsum("bhqk,bkhd->bqhd", probability, val[:, keep], optimize=True)


def error(reference, candidate):
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite replay error")
    l2 = np.linalg.norm(delta)
    denominator = np.linalg.norm(reference.astype(np.float64))
    return {"relative_l2": float(l2 / denominator) if denominator else None,
            "max_abs": float(np.max(np.abs(delta))),
            "passed": bool(l2 <= RELATIVE_L2 * denominator)}


def replay(args, case_ids, calibration):
    import jax.numpy as jnp
    from mod.quant_pairformer import base, capture

    if args.stage == "fused":
        from mod.flash_pairformer.kernels import fpf_pallas_serve
        from mod.quant_pairformer import fused

        if not args.cpu_interpret and fpf_pallas_serve.compute_capability() != "8.0":
            raise ValueError("fused replay requires A100 or explicit CPU interpretation")

    shared = args.mode == "shared"
    seen, outcomes = set(), []
    for source in args.captures:
        report = json.loads((source / capture.MANIFEST).read_text())
        case = report["case"]
        if report["mode"] != "holdout" or case not in case_ids or case in seen:
            raise ValueError(f"unexpected holdout capture: {source}")
        seen.add(case)
        covered = set()
        for entry in report["records"]:
            site = entry["stack"], entry["direction"]
            if site in covered:
                raise ValueError(f"duplicate site {site} in {source}")
            covered.add(site)
            weights = capture._read(source, entry["weights"])
            event = capture._read(source, entry["event"])
            x = jnp.asarray(event["projection_input"])
            group_size = event["query"].shape[-1]
            if not shared and args.group_size:
                group_size = min(group_size, args.group_size)
            quantized = []
            for name in ("q_projection", "k_projection"):
                step = None
                if shared:
                    raw = calibration[f"{entry['checkpoint_scope']}/{name}"]
                    step = np.asarray(raw, dtype=np.float32)[tuple(entry["layer"])]
                    if not np.isfinite(step).all() or (step <= 0).any():
                        raise ValueError(f"invalid shared calibration at {site}/{name}")
                packed = base.pack_weights(weights[name], group_size=group_size, scales=step)
                quantized.append(base.project_integer(x, packed, shared=shared))
            value, bias, mask = (jnp.asarray(event[name]) for name in ("value", "bias", "mask"))
            arguments = (*quantized, value, bias, mask, float(event["scale"].item()))
            if args.stage == "fused":
                table = fpf_pallas_serve.attn_cfg(value.shape[1], cc="8.0")
                output = fused.attention_int8(*arguments, config=table, interpret=args.cpu_interpret)
            else:
                output = base.attention_int8(*arguments)
            pre_gate = np.asarray(output, dtype=np.float32)
            reference = fp64_attention(event["projection_input"].astype(np.float64), weights, event)
            heads = [error(reference[0, :, head], pre_gate[0, :, head]) for head in range(output.shape[2])]
            baseline = [error(reference[0, :, head], event["pre_gate"][0, :, head])
                        for head in range(output.shape[2])]
            gated = output.reshape(event["gate_values"].shape) * jnp.asarray(event["gate_values"])
            module = (gated @ jnp.asarray(weights["output_projection"])).astype(value.dtype)
            module_error = error(event["module_output"], np.asarray(module, dtype=np.float32))
            outcomes.append({"case": case, "stack": site[0], "direction": site[1],
                             "scope": entry["checkpoint_scope"], "layer": entry["layer"],
                             "heads": heads, "module": module_error, "native_heads": baseline,
                             "passed": module_error["passed"] and all(row["passed"] for row in heads)})
        expected = {(stack, direction) for stack in ("trunk", "msa", "template")
                    for direction in ("starting", "ending")}
        if covered != expected:
            raise ValueError(f"incomplete stack/direction coverage for {case}: {covered}")
    if seen != case_ids:
        raise ValueError(f"missing holdout cases: {sorted(case_ids - seen)}")
    return outcomes


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", nargs="+", required=True, type=Path)
    parser.add_argument("--mode", choices=("shared", "independent"), required=True)
    parser.add_argument("--stage", choices=("base", "fused"), default="base")
    parser.add_argument("--group-size", type=int, choices=(0, 16), default=0)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--cohort-manifest", type=Path, default=root / "scripts/cohort_manifest.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu-interpret", action="store_true")
    args = parser.parse_args()
    if args.mode == "shared" and (not args.calibration or args.group_size):
        parser.error("shared mode requires calibration and one scale per head")
    sys.path.insert(0, str(root))
    try:
        manifest = json.loads(args.cohort_manifest.read_text())["cases"]
        cases = {item["pdb_id"] for item in manifest if item["split"] == "holdout"}
        calibration = json.loads(args.calibration.read_text())["scales"] if args.calibration else None
        rows = replay(args, cases, calibration)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"Invalid joint replay: {exc}\n")
    passed = bool(rows) and all(row["passed"] for row in rows)
    payload = {"passed": passed, "cases": sorted(cases), "relative_l2_limit": RELATIVE_L2,
               "mode": args.mode, "stage": args.stage, "groups": rows}
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"Joint gate passed={passed} with {len(rows)} stack/direction comparisons")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
