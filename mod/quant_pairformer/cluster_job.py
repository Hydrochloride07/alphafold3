"""Run one bounded AF3 experiment from a cluster MCP job template."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile


_RUN_IN_RELEASE = """\
import runpy
import sys
from pathlib import Path

sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
sys.meta_path[:] = [finder for finder in sys.meta_path
                    if type(finder).__module__ != '_editable_skbc_alphafold3']
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def _run(python, root, env, program, arguments, *, prefix=()):
    # Keep the deployed environment's .pth dependencies and drop its AF3 source redirector.
    command = [*prefix, str(python), "-B", "-c", _RUN_IN_RELEASE, str(root / program), *map(str, arguments)]
    subprocess.run(command, cwd=root, env=env, check=True)


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "capture", "inference", "bench"))
    parser.add_argument("--runtime", required=True, type=Path, help="existing AF3 JAX environment")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, help="case JSONs named by PDB ID")
    parser.add_argument("--db-dir", type=Path, help="AF3 databases for the prepare job")
    parser.add_argument("--model-dir", type=Path, help="stock checkpoint directory")
    parser.add_argument("--libcifpp-data-dir", type=Path)
    parser.add_argument("--shared-calibration", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--seed", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--tokens", type=int, choices=(128, 512, 2560), default=128)
    parser.add_argument("--group-size", type=int, choices=(0, 16), default=0)
    parser.add_argument("--variant", default="native")
    parser.add_argument("--direction", choices=("starting", "ending"), default="starting")
    parser.add_argument("--profiler", choices=("none", "ncu", "nsys"), default="none")
    args = parser.parse_args()
    runtime = args.runtime.resolve(strict=True)
    output = args.output_dir.absolute()
    output.mkdir(parents=True, exist_ok=False)
    package_path = [str(root / "src"), str(root)]
    if os.environ.get("PYTHONPATH"):
        package_path.append(os.environ["PYTHONPATH"])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(package_path),
        "JAX_PLATFORMS": "cpu" if args.task == "prepare" else "cuda",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "PYTHONUNBUFFERED": "1",
    }
    if args.libcifpp_data_dir:
        env["LIBCIFPP_DATA_DIR"] = str(args.libcifpp_data_dir.resolve(strict=True))
    python = runtime / ".venv/bin/python"

    if args.task == "bench":
        prefix = []
        if args.profiler != "none":
            binary = shutil.which(args.profiler)
            if binary is None:
                parser.error(f"{args.profiler} is unavailable on this host")
            if args.profiler == "nsys":
                prefix = [binary, "profile", "--trace=cuda,nvtx", "--output", str(output / "trace")]
            else:
                prefix = [binary, "--target-processes", "all", "--set", "basic",
                          "--kernel-name", "regex:(int8|triattn)", "--launch-count", "6",
                          "--export", str(output / "kernels")]
        _run(python, root, env, "scripts/bench_quant_pairformer.py", [
            f"--tokens={args.tokens}", f"--variant={args.variant}", f"--direction={args.direction}",
            f"--group-size={args.group_size}",
            f"--output-json={output / 'run_summary.json'}",
        ], prefix=prefix)
        return

    cases = json.loads((root / "scripts/cohort_manifest.json").read_text())["cases"]
    selected = {item["pdb_id"]: item for item in cases}
    if args.case not in selected or args.inputs is None:
        parser.error("a cohort case and input directory are required")
    case = selected[args.case]
    path = args.inputs.resolve(strict=True) / f"{args.case}.json"
    source = path.read_bytes()
    content = json.loads(source)
    content["modelSeeds"] = [args.seed]
    one_seed = output / "input.json"
    _write_json(one_seed, content)
    predictions = output / "predictions"
    af3 = [f"--json_path={one_seed}", f"--output_dir={predictions}"]

    if args.task == "prepare":
        if args.db_dir is None:
            parser.error("a database directory is required to prepare model features")
        _run(python, root, env, "run_alphafold.py", [*af3,
            f"--db_dir={args.db_dir.resolve(strict=True)}", "--run_inference=false",
            "--run_data_pipeline=true", "--max_template_date=2021-09-30",
        ])
        prepared, = predictions.glob("*/*_data.json")
        shutil.copyfile(prepared, output / "prepared.json")
        _write_json(output / "run_summary.json", {"task": args.task, "case": args.case,
                    "prepared_input_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest()})
        return

    if args.model_dir is None:
        parser.error("a model directory is required for capture and inference")
    bucket = (case["expected_tokens"] + 127) // 128 * 128
    af3 += [f"--model_dir={args.model_dir.resolve(strict=True)}", "--run_data_pipeline=false",
            "--jax_backend=gpu", f"--buckets={bucket}", "--num_recycles=10",
            f"--num_diffusion_samples={1 if args.task == 'capture' else 5}",
            f"--jax_compilation_cache_dir={root / '.jax-cache'}"]

    if args.task == "capture":
        _run(python, root, env, "scripts/capture_quant_pairformer.py", [
            f"--mode={case['split']}", f"--case={args.case}",
            f"--output-dir={output / 'capture'}", "--", *af3,
        ])
    elif case["split"] != "holdout" or (args.variant != "native" and args.seed > 3):
        parser.error("inference requires a holdout and a seed from the variant's schedule")
    elif args.variant == "native":
        _run(python, root, env, "run_alphafold.py", af3)
    elif args.variant == "flash":
        _run(python, root, env, "scripts/run_af3_flash_pairformer.py", [
            "--mode=both", f"--dispatch-report={output / 'dispatch.json'}", "--runtime-records", "--", *af3,
        ])
    else:
        variant = [f"--mode={args.variant}", "--stage=fused", "--runtime-records",
                   f"--dispatch-report={output / 'dispatch.json'}"]
        if args.variant == "shared":
            if args.shared_calibration is None:
                parser.error("shared inference requires the frozen calibration artifact")
            variant.append(f"--calibration={args.shared_calibration.resolve(strict=True)}")
        else:
            variant.append(f"--group-size={args.group_size}")
        _run(python, root, env, "scripts/run_af3_quant_pairformer.py", [*variant, "--", *af3])

    artifacts = output / ("capture" if args.task == "capture" else "predictions")
    with tarfile.open(output / "results.tar.gz", "w:gz") as archive:
        archive.add(artifacts, arcname=artifacts.name)
        if (output / "dispatch.json").is_file():
            archive.add(output / "dispatch.json", arcname="dispatch.json")
    _write_json(output / "run_summary.json", {"task": args.task, "case": args.case,
                "variant": args.variant, "seed": args.seed, "bucket": bucket, "group_size": args.group_size,
                "num_recycles": 10, "num_diffusion_samples": 1 if args.task == "capture" else 5,
                "prepared_input_sha256": hashlib.sha256(source).hexdigest()})


if __name__ == "__main__":
    main()
