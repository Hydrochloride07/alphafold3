"""Run flash_pairformer PDB harness with Flash or measured Grid autotune."""

import argparse
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import date
from pathlib import Path
import time
from unittest.mock import patch as override

import numpy as np
import run_pdb_triattn_e2e as benchmark


def run(args):
  import jax
  from absl import flags
  from etils import epath
  from alphafold3.common import folding_input
  from alphafold3.model.network import modules
  import flash_pairformer as fp
  import run_alphafold as af3
  from mod import grid_triattn_a100_runtime as autotune_runtime

  if not flags.FLAGS.is_parsed():
    flags.FLAGS(["pdb-grid-autotune-e2e"])
  devices = jax.local_devices(backend="gpu")
  if len(devices) != 1:
    raise ValueError("PDB benchmark requires exactly one visible GPU")
  args.output_dir.mkdir(parents=True, exist_ok=True)
  if args.cache_dir:
    jax.config.update("jax_compilation_cache_dir", str(args.cache_dir))

  table_entries = autotune_runtime.configure(args.autotune_table) if args.mode == "autotuned" else 0
  active_tokens = [None]
  model_rebuilds = [0]

  class Runner(af3.ModelRunner):
    def run_inference(self, example, key):
      mask = np.asarray(example["seq_mask"], dtype=bool)
      live = autotune_runtime.set_active_tokens(mask) if args.mode == "autotuned" else None
      if args.mode == "autotuned" and live != active_tokens[0]:
        self.__dict__.pop("_model", None)
        active_tokens[0] = live
        model_rebuilds[0] += 1
      self.last_inputs = (example, key)
      started = time.perf_counter()
      result = super().run_inference(example, key)
      self.inference_seconds = time.perf_counter() - started
      self.sampled_diffusion = result.get("diffusion_samples")
      return result

  def load_input():
    fold, = folding_input.load_fold_inputs_from_path(args.input)
    if len(fold.rng_seeds) != 1:
      raise ValueError("PDB case must have one prepared seed")
    return fold

  fp.install(
      "triattn",
      modules=modules,
      block_hook=autotune_runtime.block_hook if args.mode == "autotuned" else None,
      pv_precision=args.pv_precision,
      interpret=False,
      runtime_records=False,
      reset_report=True,
  )
  config = af3.make_model_config(num_recycles=args.recycles, num_diffusion_samples=args.samples)
  runner = Runner(config, devices[0], args.model_dir)
  settings = dict(buckets=(args.bucket,), ref_max_modified_date=date.fromisoformat(args.template_date))
  fold = load_input()
  report = dict(
      mode=args.mode,
      case=args.case,
      bucket=args.bucket,
      seed=fold.rng_seeds[0],
      recycles=args.recycles,
      samples=args.samples,
      device=devices[0].device_kind,
      prepared_sha256=benchmark.sha256(args.input),
      jax=jax.__version__,
      table_entries=table_entries,
  )
  if args.large_stage:
    prepare_large_run(args, af3, runner, fold, settings, report)
    if args.large_stage == "prepare":
      fp.uninstall()
      benchmark.write_json(args.output_dir / "run_summary.json", report)
      return
  else:
    warm_start = time.perf_counter()
    af3.predict_structure(fold, runner, **settings)
    report.update(warmup_seconds=time.perf_counter() - warm_start,
                  first_inference_seconds=runner.inference_seconds)
  started = time.perf_counter()
  fold = load_input()
  af3.process_fold_input(
      fold,
      None,
      model_runner=runner,
      output_dir=epath.Path(args.output_dir / "predictions"),
      **settings,
  )
  report.update(e2e_seconds=time.perf_counter() - started,
                model_seconds=runner.inference_seconds,
                model_rebuilds=model_rebuilds[0],
                autotune=autotune_runtime.snapshot() if args.mode == "autotuned" else None,
                flash_pairformer=fp.dispatch_report())
  if args.large_stage == "predict":
    benchmark.write_arrays(args.scratch / "diffusion.npz",
                           runner.sampled_diffusion if isinstance(runner.sampled_diffusion, dict) else {})
  fp.uninstall()
  benchmark.write_json(args.output_dir / "run_summary.json", report)
  if args.trace:
    profile = args.output_dir / "profile"
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    with jax.profiler.trace(profile, profiler_options=options):
      with jax.profiler.TraceAnnotation("pdb_grid_autotune_inference"):
        runner.run_inference(*runner.last_inputs)
    raw, = profile.glob("plugins/profile/*/*.trace.json.gz")
    path = args.output_dir / "device_trace.json.gz"
    path.write_bytes(raw.read_bytes())
    report["triattn"] = benchmark.summarize_trace(path)
    benchmark.write_json(args.output_dir / "run_summary.json", report)


def prepare_large_run(args, af3, runner, fold, settings, report):
  """Compile and warm the original model at the full token bucket."""
  import jax
  from mod import grid_triattn_a100_runtime as autotune_runtime

  key = jax.random.PRNGKey(fold.rng_seeds[0])
  scratch = args.scratch
  scratch.mkdir(parents=True, exist_ok=True)
  features_file = scratch / "features.npz"
  preview_config = af3.make_model_config(num_recycles=0, num_diffusion_samples=args.samples)
  preview_config.heads.diffusion.eval.steps = 2
  preview = type(runner)(preview_config, runner._device, args.model_dir)
  preview.model_params = runner.model_params
  started = time.perf_counter()
  if args.large_stage == "prepare":
    ccd = af3.chemical_components.Ccd(user_ccd=fold.user_ccd)
    features, = af3.featurisation.featurise_input(fold_input=fold, ccd=ccd, verbose=True, **settings)
    example = af3.utils.remove_invalidly_typed_feats(features)
    if args.mode == "autotuned":
      autotune_runtime.set_active_tokens(np.asarray(example["seq_mask"], dtype=bool))
    benchmark.write_arrays(features_file, example)
    print("Compiling the full model for the persistent XLA cache.", flush=True)
    benchmark.prime_runner(runner, example, key)
    print("Compiling the full-bucket warm-up model.", flush=True)
    benchmark.prime_runner(preview, example, key)
    report.update(prepared_features_sha256=benchmark.sha256(features_file),
                  preparation_seconds=time.perf_counter() - started)
  else:
    with np.load(features_file, allow_pickle=False) as stored:
      example = dict(stored)
    if args.mode == "autotuned":
      autotune_runtime.set_active_tokens(np.asarray(example["seq_mask"], dtype=bool))
    if args.large_stage == "predict":
      print("Loading compiled full model.", flush=True)
      benchmark.prime_runner(runner, example, key)
    print("Warming one full-bucket recycle and two denoising steps.", flush=True)
    preview.run_inference(example, key)
    report.update(warmup_seconds=time.perf_counter() - started,
                  warmup_recycles=0, warmup_diffusion_steps=2)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--case", required=True)
  parser.add_argument("--mode", choices=("flash", "autotuned"), required=True)
  for name in ("input", "model-dir", "output-dir"):
    parser.add_argument(f"--{name}", required=True, type=Path)
  parser.add_argument("--bucket", required=True, type=int)
  parser.add_argument("--recycles", default=10, type=int)
  parser.add_argument("--samples", default=5, type=int)
  parser.add_argument("--template-date", default="2021-09-30")
  parser.add_argument("--cache-dir", type=Path)
  parser.add_argument("--autotune-table", type=Path)
  parser.add_argument("--pv-precision", choices=("bf16", "fp16", "bf16_split"), default="bf16")
  parser.add_argument("--large-stage", choices=("prepare", "predict"))
  parser.add_argument("--scratch", type=Path)
  parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=False)
  args = parser.parse_args()
  if args.large_stage and (args.case != "6p1h" or args.scratch is None):
    parser.error("--large-stage requires --case 6p1h and --scratch")
  run(args)


if __name__ == "__main__":
  main()
