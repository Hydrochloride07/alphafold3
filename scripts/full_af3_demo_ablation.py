"""Run the full AF3 demo and publish all five structure predictions."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

_OUTPUT_SUFFIXES = ("model.cif", "confidences.json", "summary_confidences.json")


def prediction_files(demo_dir):
    """Validate the seed and collect the native AF3 prediction outputs."""
    ranking_file = demo_dir / "demo_ranking_scores.csv"
    with ranking_file.open() as stream:
        ranking = list(csv.DictReader(stream))
    samples = {(int(row["seed"]), int(row["sample"])) for row in ranking}
    if len(ranking) != 5 or samples != {(1, index) for index in range(5)}:
        raise RuntimeError(f"Expected five distinct predictions for seed 1: {ranking}")
    if any(not math.isfinite(float(row["ranking_score"])) for row in ranking):
        raise RuntimeError(f"Non-finite ranking score: {ranking}")

    paths = [
        ranking_file,
        *(demo_dir / f"demo_{suffix}" for suffix in _OUTPUT_SUFFIXES),
    ]
    for _, index in sorted(samples):
        sample = f"seed-1_sample-{index}"
        for suffix in _OUTPUT_SUFFIXES:
            paths.append(demo_dir / sample / f"demo_{sample}_{suffix}")
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty AlphaFold 3 output: {path}")
    return paths, ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=("baseline", "sage-all", "sage-first4")
    )
    parser.add_argument("--json-path", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    wrapper = Path(__file__).with_name("run_af3_demo_ablation.py")
    prediction_dir = args.output_dir / "predictions"
    started = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(wrapper),
            f"--mode={args.mode}",
            f"--json-path={args.json_path}",
            f"--model-dir={args.model_dir}",
            f"--output-dir={prediction_dir}",
        ],
        check=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "JAX_PLATFORMS": "cuda"},
    )

    files, ranking = prediction_files(prediction_dir / "demo")
    terms = prediction_dir / "demo" / "TERMS_OF_USE.md"
    if terms.is_file():
        files.append(terms)
    archive = args.output_dir / "predictions.tar.gz"
    with tarfile.open(archive.with_suffix(".tmp"), "w:gz", compresslevel=1) as output:
        for path in files:
            output.add(path, arcname=str(path.relative_to(prediction_dir)))
    archive.with_suffix(".tmp").replace(archive)

    summary = {
        "mode": args.mode,
        "input": "demo",
        "bucket": 2560,
        "recycles": 10,
        "seed": 1,
        "samples": 5,
        "ranking_scores": [float(row["ranking_score"]) for row in ranking],
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
