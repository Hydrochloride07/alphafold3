"""Run the frozen triangle-attention gate on the project A100."""

import argparse
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--harness", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parents[2]
    python = (args.runtime / ".venv/bin/python").absolute()
    harness = args.harness.resolve(strict=True)
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cuda",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": os.pathsep.join(map(str, (bundle, harness, harness / "src"))),
    }
    return subprocess.run(
        [
            str(python), "-B", str(harness / "tests/triattn/verify.py"), "--all",
            "--triangle_attention_kernel=mod.flash_pairformer.replay:attention",
            f"--output-dir={args.output_dir.absolute()}",
        ],
        cwd=harness,
        env=env,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
