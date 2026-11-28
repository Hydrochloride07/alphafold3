"""Re-run the native AF3 control for the historical 1AIE contact-ablation batch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / ".local/pdb-quant-batch-20261126"
RELEASE = ROOT / ".local/demo-ablation/release-32946d9-v1"
HISTORICAL_RUN = ROOT / ".cluster-mcp/runs/5fe77d57-8b00-4e18-ae47-6f3458b6cca4/output/1aie"
SEED = 1459006080


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    case = HISTORY / "data/1aie/input.json"
    mask = json.loads((HISTORICAL_RUN / "contact_mask.json").read_text())
    if hashlib.sha256(case.read_bytes()).hexdigest() != mask["input_sha256"]:
        raise ValueError("Current prepared input differs from the historical quantization input")
    weights = RELEASE / "model"
    predictions = output / "predictions"
    report = output / "worker.json"
    job = {
        "mode": "baseline", "input": str(case), "model_dir": str(weights),
        "prediction_root": str(predictions), "report": str(report), "mask": None,
        "config": {"jax_backend": "gpu", "flash_attention_implementation": "triton",
                   "buckets": str(mask["bucket"]), "num_recycles": 10, "num_diffusion_samples": 5},
    }
    job_path = output / "job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    subprocess.run(
        [str(RELEASE / ".venv/bin/python"), "-B", str(HISTORY / "scripts/run_af3_contact_precision.py"),
         "_worker", str(job_path)],
        cwd=HISTORY,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (HISTORY, RELEASE))),
             "JAX_PLATFORMS": "cuda", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
             "PYTHONUNBUFFERED": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        check=True,
    )
    result = json.loads(report.read_text())
    for key in ("token_residues", "bucket"):
        if result[key] != mask[key]:
            raise ValueError(f"BF16 {key} differs from the historical quantization input")
    samples = []
    with tarfile.open(output / "predictions.tar.gz", "w:gz", compresslevel=1) as archive:
        for sample in range(5):
            stem = f"seed-{SEED}_sample-{sample}"
            dirs = list(predictions.glob(f"*/{stem}"))
            if len(dirs) != 1:
                raise ValueError(f"Expected exactly one {stem} prediction directory")
            for suffix in ("_model.cif", "_summary_confidences.json"):
                path, = dirs[0].glob(f"*{suffix}")
                archive.add(path, arcname=f"{stem}/{path.name}")
            samples.append({"seed": SEED, "sample": sample})
    summary = {"config": job["config"], "historical_run": HISTORICAL_RUN.parents[1].name,
               "input_sha256": mask["input_sha256"], "samples": samples, **result}
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
