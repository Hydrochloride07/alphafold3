"""Run a full demo with a fixed Q/K residual width and bad-tile budget."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import tarfile
import time
from pathlib import Path

from full_af3_theta_ablation import prediction_files
from run_af3_flash2_uncorrected import _sample_scores, _timings

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    f"flash2-int{bits}-int{bits}-top{percent}": (bits, percent)
    for bits in (8, 4)
    for percent in (10, 20)
}
GIB = 1024**3


def check_space(output):
    available = os.statvfs(output)
    if available.f_bavail * available.f_frsize < 3 * GIB:
        raise RuntimeError("Remote quota headroom fell below 3 GiB")
    size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    if size > GIB:
        raise RuntimeError("Demo data exceeded its 1 GiB budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--json-path", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    bits, percent = MODES[args.mode]
    kernel = f"mod.triattn.sageattention2pp_flash2_topk:int{bits}_top{percent}"
    input_path = args.json_path.resolve()
    input_digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
    if input_digest != "afeaa91b310bd9decb17061c6b8505d76290eadd9fe5b178017f36a44b53f09b":
        raise ValueError("Demo input differs from the previous runs")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "tmp"
    temp.mkdir()
    check_space(output)
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    limit = 256 * 1024**2
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit if hard < 0 else min(limit, hard), hard))
    predictions = output / "predictions"
    log_path = output / "af3.log"
    command = [
        str(ROOT / ".venv/bin/python"), "-B", str(ROOT / "run_alphafold.py"),
        f"--json_path={input_path}", f"--model_dir={args.model_dir.resolve()}",
        f"--output_dir={predictions}", "--run_data_pipeline=false",
        "--run_inference=true", "--num_recycles=10", "--num_diffusion_samples=5",
        "--jax_backend=gpu", "--flash_attention_implementation=triton",
        "--buckets=2560", f"--triangle_attention_kernel={kernel}",
    ]
    env = {
        **os.environ,
        "TMPDIR": str(temp),
        "JAX_PLATFORMS": "cuda",
        "JAX_ENABLE_COMPILATION_CACHE": "false",
        "CUDA_CACHE_DISABLE": "1",
        "PYTHONUNBUFFERED": "1",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    print(f"Starting {args.mode} with {kernel}. Live log: {log_path}", flush=True)
    started = time.monotonic()
    with log_path.open("xb") as log, subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    ) as process:
        try:
            while True:
                try:
                    code = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    check_space(output)
                    continue
                if code:
                    raise subprocess.CalledProcessError(code, command)
                break
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
    elapsed = time.monotonic() - started
    check_space(output)

    prediction = predictions / "demo"
    files, ranking = prediction_files(prediction, "demo")
    terms = prediction / "TERMS_OF_USE.md"
    if terms.is_file():
        files.append(terms)
    archive = output / "predictions.tar.gz"
    pending = output / "predictions.tar.gz.tmp"
    with tarfile.open(pending, "w:gz", compresslevel=1) as bundle:
        for path in files:
            bundle.add(path, arcname=str(path.relative_to(predictions)))
    pending.replace(archive)
    check_space(output)
    samples = _sample_scores(prediction, "demo", ranking)
    summary = dict(
        input="demo", input_sha256=input_digest, mode=args.mode, kernel=kernel,
        main_bits=bits, residual_bits=bits, bad_percent=percent, seed=1, recycles=10,
        bucket=2560, wall_seconds=round(elapsed, 3), samples=samples,
        best_sample=max(samples, key=lambda row: row["ranking_score"])["sample"],
        **_timings(log_path.read_text()),
    )
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
