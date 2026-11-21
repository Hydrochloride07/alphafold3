"""Run a short AF3 prediction and publish the structure and confidence files."""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=("baseline", "sage-all", "sage-first4")
    )
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True)
    job_name = "af3_smoke"
    input_path = args.output_dir / "smoke_input.json"
    input_path.write_text(
        json.dumps(
            {
                "name": job_name,
                "modelSeeds": [1],
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": "ACDEFGHIKLMNPQRSTVWY",
                            "pairedMsa": "",
                            "unpairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
                "dialect": "alphafold3",
                "version": 1,
            }
        ),
        encoding="utf-8",
    )
    prediction_dir = args.output_dir / "predictions"
    wrapper = Path(__file__).with_name("run_af3_demo_ablation.py")
    started = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(wrapper),
            "--smoke",
            f"--mode={args.mode}",
            f"--json-path={input_path}",
            f"--model-dir={args.model_dir}",
            f"--output-dir={prediction_dir}",
        ],
        check=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "JAX_PLATFORMS": "cuda"},
    )

    prediction = prediction_dir / job_name
    outputs = (
        "model.cif",
        "confidences.json",
        "summary_confidences.json",
        "ranking_scores.csv",
    )
    for name in outputs:
        if not (prediction / f"{job_name}_{name}").stat().st_size:
            raise RuntimeError(f"Empty AF3 output: {name}")
    if not (
        prediction / "seed-1_sample-0" / f"{job_name}_seed-1_sample-0_model.cif"
    ).is_file():
        raise RuntimeError("The seed-1 sample structure was not written")
    with (prediction / f"{job_name}_ranking_scores.csv").open() as stream:
        (ranking,) = csv.DictReader(stream)
    ranking_score = float(ranking["ranking_score"])
    if (
        ranking["seed"] != "1"
        or ranking["sample"] != "0"
        or not math.isfinite(ranking_score)
    ):
        raise RuntimeError(f"Unexpected AF3 ranking row: {ranking}")
    for name in outputs:
        shutil.copyfile(prediction / f"{job_name}_{name}", args.output_dir / name)

    summary = {
        "mode": args.mode,
        "input": job_name,
        "bucket": 128,
        "recycles": 1,
        "seed": 1,
        "samples": 1,
        "ranking_score": ranking_score,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
