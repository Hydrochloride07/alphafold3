"""Run end-to-end AF3 theta inference with a selected triangle kernel."""

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SAGE_KERNEL = "mod.triattn.sageattention2pp:attention_uncorrected"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=("baseline", "sage-all", "sage-first4")
    )
    parser.add_argument(
        "--json-path",
        required=True,
        type=Path,
        help="Prepared AF3 JSON with MSA, templates, and seed 1.",
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Directory containing the AF3 model weights.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Empty directory for the AF3 outputs.",
    )
    parser.add_argument("--jax-backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--flash-attention-implementation", choices=("triton", "xla"))
    args = parser.parse_args()

    venv = _ROOT / ".venv"
    if Path(sys.prefix).resolve() != venv.resolve():
        python = venv / "bin" / "python"
        if not python.is_file():
            parser.error(f"AF3 Python environment is missing: {python}")
        os.execv(
            python, [str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
        )

    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error(f"Output directory must be empty: {args.output_dir}")

    os.environ.setdefault(
        "JAX_PLATFORMS", "cpu" if args.jax_backend == "cpu" else "cuda"
    )
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    implementation = args.flash_attention_implementation or (
        "xla" if args.jax_backend == "cpu" else "triton"
    )
    af3_argv = [
        str(_ROOT / "run_alphafold.py"),
        f"--json_path={args.json_path}",
        f"--model_dir={args.model_dir}",
        f"--output_dir={args.output_dir}",
        "--run_data_pipeline=false",
        "--run_inference=true",
        "--buckets=128",
        "--num_recycles=10",
        "--num_diffusion_samples=5",
        f"--jax_backend={args.jax_backend}",
        f"--flash_attention_implementation={implementation}",
    ]
    if args.mode == "sage-all":
        af3_argv.append(f"--triangle_attention_kernel={_SAGE_KERNEL}")
    if args.mode != "sage-first4":
        os.execv(sys.executable, [sys.executable, "-B", *af3_argv])

    sys.path.insert(0, str(_ROOT))
    from absl import app

    import run_alphafold
    from mod.triattn import first_four_blocks

    def run_mixed(argv):
        with first_four_blocks.use_sage_first_four(_SAGE_KERNEL):
            run_alphafold.main(argv)

    app.run(run_mixed, argv=af3_argv)


if __name__ == "__main__":
    main()
