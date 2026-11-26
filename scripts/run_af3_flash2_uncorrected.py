"""Measure full AF3 inference with the single-component Flash2 triangle kernel."""

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import tarfile
import time
from pathlib import Path

from full_af3_theta_ablation import prediction_files

_ROOT = Path(__file__).resolve().parents[1]
_KERNEL = "mod.triattn.sageattention2pp_flash2:attention_uncorrected"
_BUCKETS = {"theta": 128, "beta": 512, "demo": 2560}
_TIMINGS = {
    "featurisation_seconds": r"Featurising data with 1 seed\(s\) took",
    "model_inference_seconds": r"Running model inference with seed 1 took",
    "structure_extraction_seconds": r"Extracting 5 inference samples with seed 1 took",
}


def _timings(log):
    results = {}
    for label, prefix in _TIMINGS.items():
        matches = re.findall(rf"^{prefix} (\d+(?:\.\d+)?) seconds\.$", log, re.MULTILINE)
        if len(matches) != 1:
            raise RuntimeError(f"Expected one AF3 timing for {label}, found {matches}")
        results[label] = float(matches[0])
    return results


def _sample_scores(prediction, name, ranking):
    scores = []
    for row in sorted(ranking, key=lambda row: int(row["sample"])):
        index = int(row["sample"])
        sample = f"seed-1_sample-{index}"
        prefix = prediction / sample / f"{name}_{sample}"
        summary = json.loads(prefix.with_name(f"{prefix.name}_summary_confidences.json").read_text())
        confidence = json.loads(prefix.with_name(f"{prefix.name}_confidences.json").read_text())
        scores.append({
            "sample": index,
            "ranking_score": float(row["ranking_score"]),
            "ptm": summary["ptm"],
            "mean_atom_plddt": round(statistics.fmean(confidence["atom_plddts"]), 4),
        })
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=_BUCKETS)
    parser.add_argument("--prepared-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--jax-backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--triangle-backend", choices=("auto", "xla"), default="auto")
    parser.add_argument("--qk-bits", choices=(4, 8), default=8, type=int)
    parser.add_argument("--flash-attention-implementation", choices=("xla", "triton"))
    args = parser.parse_args()

    name = args.case
    bucket = _BUCKETS[name]
    implementation = args.flash_attention_implementation or (
        "xla" if args.jax_backend == "cpu" else "triton"
    )
    kernel = _KERNEL
    if args.qk_bits == 4:
        kernel += "_int4"
    if args.triangle_backend == "xla":
        kernel += "_xla"
    input_path = args.prepared_dir.resolve() / f"{name}.json"
    input_data = input_path.read_bytes()
    fold_input = json.loads(input_data)
    if fold_input.get("name") != name or fold_input.get("modelSeeds") != [1]:
        raise ValueError(f"Expected prepared input {name} with seed 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = args.output_dir.resolve() / "predictions"
    log_path = args.output_dir / "af3.log"
    python = _ROOT / ".venv/bin/python"
    command = [
        str(python), "-B", str(_ROOT / "run_alphafold.py"),
        f"--json_path={input_path}",
        f"--model_dir={args.model_dir.resolve()}",
        f"--output_dir={prediction_dir}",
        "--run_data_pipeline=false",
        "--run_inference=true",
        "--num_recycles=10",
        "--num_diffusion_samples=5",
        f"--jax_backend={args.jax_backend}",
        f"--flash_attention_implementation={implementation}",
        f"--buckets={bucket}",
        f"--triangle_attention_kernel={kernel}",
    ]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu" if args.jax_backend == "cpu" else "cuda",
        "PYTHONUNBUFFERED": "1",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    started = time.monotonic()
    with log_path.open("x", encoding="utf-8") as log, subprocess.Popen(
        command, cwd=_ROOT, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    ) as process:
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        if (exit_code := process.wait()) != 0:
            raise subprocess.CalledProcessError(exit_code, command)
    wall_seconds = time.monotonic() - started

    prediction = prediction_dir / name
    files, ranking = prediction_files(prediction, name)
    terms = prediction / "TERMS_OF_USE.md"
    if terms.is_file():
        files.append(terms)
    archive = args.output_dir / "predictions.tar.gz"
    temporary = archive.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz", compresslevel=1) as output:
        for path in files:
            output.add(path, arcname=str(path.relative_to(prediction_dir)))
    temporary.replace(archive)

    samples = _sample_scores(prediction, name, ranking)
    summary = {
        "input": name,
        "input_sha256": hashlib.sha256(input_data).hexdigest(),
        "kernel": kernel,
        "qk_bits": args.qk_bits,
        "jax_backend": args.jax_backend,
        "flash_attention_implementation": implementation,
        "node": socket.gethostname(),
        "bucket": bucket,
        "recycles": 10,
        "seed": 1,
        "samples": samples,
        "best_sample": max(samples, key=lambda sample: sample["ranking_score"])["sample"],
        "wall_seconds": round(wall_seconds, 3),
        "cuda_managed_memory_requested": env.get("TF_FORCE_UNIFIED_MEMORY", "").lower() == "true",
        **_timings(log_path.read_text(encoding="utf-8")),
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
