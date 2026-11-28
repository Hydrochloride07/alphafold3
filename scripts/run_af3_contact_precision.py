"""Run a native AF3 baseline and contact-routed triangle attention ablations."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mod.triattn import contact_mask  # noqa: E402

_MODES = ("baseline", "int8", "contact-fp16", "contact-residual", "contact-mixed")


def _run_stage(stage, args, config, mode, mask=None):
    stage.mkdir()
    job_path = stage / "job.json"
    report = stage / "worker.json"
    prediction_root = stage / "predictions"
    contact_mask.write_json(job_path, dict(
        mode=mode, input=str(args.json_path), model_dir=str(args.model_dir),
        prediction_root=str(prediction_root), config=config,
        report=str(report), mask=str(mask) if mask is not None else None,
    ))
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu" if args.jax_backend == "cpu" else "cuda",
        "PYTHONUNBUFFERED": "1",
    }
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    started = time.monotonic()
    with (stage / "af3.log").open("xb") as log:
        process = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "_worker", str(job_path)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    if process.returncode:
        raise RuntimeError(f"{mode} exited with {process.returncode}. See {log.name}")
    return prediction_root, json.loads(report.read_text()), time.monotonic() - started


def _expected_samples(fold_input, count):
    return {(seed, sample) for seed in fold_input.rng_seeds for sample in range(count)}


def _baseline(args, config, identity, fold_input):
    started = time.monotonic()
    name = fold_input.sanitised_name()
    reuse = args.baseline_dir is not None
    stage = args.baseline_dir if reuse else args.output_dir / "baseline"
    manifest_path = stage / "manifest.json"
    if reuse:
        manifest = json.loads(manifest_path.read_text())
        if manifest["identity"] != identity:
            raise ValueError("Reused baseline differs in input, model weights, or inference configuration")
        layout, wall = manifest["layout"], manifest["baseline_wall_seconds"]
        predictions = stage / "predictions"
    else:
        predictions, layout, wall = _run_stage(stage, args, config, "baseline")
    prediction = predictions / name
    document = contact_mask.from_prediction(
        prediction, name, input_digest=identity["input_sha256"], delta=args.delta,
        bucket=layout["bucket"],
        expected_samples=_expected_samples(fold_input, args.num_diffusion_samples),
    )
    if [list(residue) for residue in document["token_residues"]] != layout["token_residues"]:
        raise ValueError("Baseline confidence token order differs from baseline AF3 features")
    artifacts = {
        field: document[field] for field in ("baseline", "structure_sha256", "confidence_sha256")
    }
    artifacts["ranking_sha256"] = contact_mask.sha256(prediction / f"{name}_ranking_scores.csv")
    if reuse:
        if artifacts != manifest["artifacts"]:
            raise ValueError("Reused baseline output files differ from their manifest")
    else:
        contact_mask.write_json(manifest_path, dict(
            identity=identity, layout=layout, artifacts=artifacts, baseline_wall_seconds=wall,
        ))
    path = args.output_dir / "contact_mask.json"
    contact_mask.write_json(path, document)
    return path, document, prediction, layout, wall, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=_MODES, required=True)
    parser.add_argument("--json-path", type=Path, required=True, help="Single prepared AF3 input")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--delta", type=int, default=0)
    parser.add_argument("--baseline-dir", type=Path, help="Reuse a verified baseline stage directory")
    parser.add_argument("--jax-backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--flash-attention-implementation", choices=("xla", "triton", "cudnn"))
    parser.add_argument("--buckets", help="AF3 bucket sizes, as a comma-separated list")
    parser.add_argument("--num-recycles", type=int, default=10)
    parser.add_argument("--num-diffusion-samples", type=int, default=5)
    args = parser.parse_args()
    if args.delta < 0 or args.num_recycles < 0 or args.num_diffusion_samples < 1:
        parser.error("delta and recycles must be nonnegative and samples must be positive")
    if args.baseline_dir is not None and not args.mode.startswith("contact-"):
        parser.error("--baseline-dir is only used by contact modes")
    implementation = args.flash_attention_implementation or (
        "xla" if args.jax_backend == "cpu" else "triton"
    )
    if args.jax_backend == "cpu" and implementation != "xla":
        parser.error("CPU baseline requires the xla attention implementation")

    from alphafold3.common import folding_input
    from alphafold3.model import params

    args.json_path = args.json_path.resolve(strict=True)
    args.model_dir = args.model_dir.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    if args.baseline_dir is not None:
        args.baseline_dir = args.baseline_dir.resolve(strict=True)
    inputs = tuple(folding_input.load_fold_inputs_from_path(args.json_path))
    if len(inputs) != 1:
        parser.error("Expected exactly one AF3 input")
    fold_input = inputs[0]
    name = fold_input.sanitised_name()
    if name in ("", ".", ".."):
        parser.error("The AF3 input needs a valid filesystem name")
    config = dict(
        jax_backend=args.jax_backend, flash_attention_implementation=implementation,
        buckets=args.buckets, num_recycles=args.num_recycles,
        num_diffusion_samples=args.num_diffusion_samples,
    )
    weight_files, _ = params.select_model_files(args.model_dir)
    identity = dict(
        input_sha256=contact_mask.sha256(args.json_path),
        model_sha256=[contact_mask.sha256(path) for path in weight_files],
        config=config,
    )
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error("--output-dir must be empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mask = document = baseline_scores = None
    summary = dict(mode=args.mode, input=name, identity=identity)
    if args.mode != "int8":
        mask, document, prediction, layout, wall, probe = _baseline(args, config, identity, fold_input)
        baseline_scores = contact_mask.ranked_samples(prediction, name)
        summary.update(
            delta=args.delta, baseline_reused=args.baseline_dir is not None,
            baseline_wall_seconds=wall, baseline_probe_wall_seconds=probe,
            baseline_inference_seconds=layout["inference_seconds"],
            baseline_samples=baseline_scores,
            **{key: document[key] for key in (
                "polymer_residue_count", "p_residue_count", "q_residue_count",
                "p_token_count", "q_token_count", "p_token_fraction", "q_token_fraction",
            )},
        )
    if args.mode == "baseline":
        summary.update(bucket=layout["bucket"], samples=baseline_scores)
    else:
        prediction_root, layout, wall = _run_stage(
            args.output_dir / "candidate", args, config, args.mode, mask,
        )
        scores = contact_mask.ranked_samples(prediction_root / name, name)
        if {(row["seed"], row["sample"]) for row in scores} != _expected_samples(
            fold_input, args.num_diffusion_samples,
        ):
            raise ValueError("Candidate ranking does not cover all seeds and samples")
        q_fraction = 0.0 if document is None else document["q_token_fraction"]
        fixed_fp16 = q_fraction if args.mode in ("contact-fp16", "contact-mixed") else 0.0
        residual = q_fraction if args.mode in ("contact-residual", "contact-mixed") else 0.0
        summary.update(
            bucket=layout["bucket"], samples=scores, candidate_wall_seconds=wall,
            candidate_inference_seconds=layout["inference_seconds"],
            candidate_kernel_backend=layout["kernel_backend"],
            fixed_fp16_fraction=fixed_fp16,
            fixed_int8_fraction=1.0 - fixed_fp16,
            fixed_int8_with_residual_fraction=1.0 - fixed_fp16 if residual else 0.0,
            residual_token_fraction=residual,
        )
    contact_mask.write_json(args.output_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_worker":
        from mod.triattn.contact_precision_af3 import run_worker

        run_worker(json.loads(Path(sys.argv[2]).read_text()))
    else:
        main()
