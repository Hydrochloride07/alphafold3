#!/usr/bin/env python3
"""Run a local CPU AF3 prediction with uncorrected INT8 or INT4 Q/K attention."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys


AF3_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = AF3_ROOT.parent
DEFAULT_MODEL_DIR = WORKSPACE_ROOT / "data" / "af3_w_official"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--qk-bits", choices=(4, 8), type=int, required=True)
    parser.add_argument("--jax-backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--num-recycles", type=int, default=10)
    parser.add_argument("--num-diffusion-samples", type=int, default=5)
    args = parser.parse_args()

    input_path = args.input_json.resolve()
    model_dir = args.model_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_path.is_file():
        parser.error(f"Input JSON does not exist: {input_path}")
    if not (model_dir / "af3.bin").is_file():
        parser.error(f"Model weights not found in {model_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    input_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    suffix = "" if args.qk_bits == 8 else "_int4"
    kernel = f"mod.triattn.sageattention2pp_flash2:attention_uncorrected{suffix}"
    if args.jax_backend == "cpu":
        kernel += "_xla"
    flash_impl = "triton" if args.jax_backend == "gpu" else "xla"
    command = [
        str(AF3_ROOT / ".venv" / "bin" / "python"), "-B",
        str(AF3_ROOT / "run_alphafold.py"),
        f"--json_path={input_path}", f"--model_dir={model_dir}",
        f"--output_dir={output_dir}", "--run_data_pipeline=false",
        "--run_inference=true", f"--num_recycles={args.num_recycles}",
        f"--num_diffusion_samples={args.num_diffusion_samples}",
        f"--jax_backend={args.jax_backend}",
        f"--flash_attention_implementation={flash_impl}",
        f"--triangle_attention_kernel={kernel}",
    ]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cuda" if args.jax_backend == "gpu" else "cpu",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    log_path = output_dir / "af3.log"
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=AF3_ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return_code = process.wait()

    if hashlib.sha256(input_path.read_bytes()).hexdigest() != input_hash:
        raise RuntimeError(f"Input changed during execution: {input_path}")
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


if __name__ == "__main__":
    main()
