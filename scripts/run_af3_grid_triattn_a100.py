#!/usr/bin/env python
"""Run AlphaFold 3 with the measured SM80 Grid attention table.

Own options must precede ``--``.  Every argument after ``--`` is passed to the
baseline ``run_alphafold.py`` unchanged.  ``--mode flash`` keeps the same
FlashPairformer wrapper without table dispatch, and ``--mode off`` leaves the
stock AF3 attention path installed.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path


WORKTREE = Path(__file__).resolve().parents[1]
MOD_DIR = WORKTREE / "mod"
SRC_DIR = WORKTREE / "src"
DEFAULT_RUN_ALPHAFOLD = WORKTREE / "run_alphafold.py"


def _split_dashdash(argv: list[str]) -> tuple[list[str], list[str]]:
  if "--" not in argv:
    return argv, []
  index = argv.index("--")
  return argv[:index], argv[index + 1:]


def _prepend(path: Path) -> None:
  value = str(path)
  if value in sys.path:
    sys.path.remove(value)
  sys.path.insert(0, value)


def _prepare_paths() -> None:
  _prepend(WORKTREE)
  _prepend(SRC_DIR)
  _prepend(MOD_DIR)


def _import_af3_module(path: Path):
  spec = importlib.util.spec_from_file_location("_af3_grid_autotune_run_alphafold", path)
  if spec is None or spec.loader is None:
    raise SystemExit(f"Could not load baseline run_alphafold.py: {path}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _import_network_modules(require_worktree: bool):
  modules = importlib.import_module("alphafold3.model.network.modules")
  module_file = Path(modules.__file__).resolve()
  expected = (SRC_DIR / "alphafold3").resolve()
  current = module_file == expected or expected in module_file.parents
  if current:
    return modules
  message = (
      "error: alphafold3 resolved to "
      f"{module_file}, not {expected}. Install this worktree in an isolated "
      "environment, or pass --no-require-worktree-imports for inspection."
  )
  if require_worktree:
    raise SystemExit(message)
  print("WARNING: " + message, file=sys.stderr)
  return modules


def _write_json(path: str | None, payload: dict) -> None:
  if not path:
    return
  text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
  if path == "-":
    sys.stdout.write(text)
  else:
    Path(path).write_text(text)


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog="run_af3_grid_triattn_a100.py",
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument("--mode", choices=("autotuned", "flash", "off"), default="autotuned")
  parser.add_argument("--autotune-table", type=Path, default=None,
                      help="override mod/grid_triattn_a100_autotune.json")
  parser.add_argument("--run-alphafold", default=str(DEFAULT_RUN_ALPHAFOLD))
  parser.add_argument("--dispatch-report", default=None, metavar="PATH",
                      help="write adapter and table-route JSON to PATH ('-' = stdout)")
  parser.add_argument("--print-dispatch", action="store_true")
  parser.add_argument("--runtime-records", action="store_true")
  parser.add_argument("--pv-precision", choices=("bf16", "fp16", "bf16_split"), default="bf16",
                      help="Flash fallback PV precision; default: BF16")
  parser.add_argument("--cc", default=None,
                      help="explicit compute capability, for example 8.0")
  parser.add_argument("--cpu-interpret", action="store_true",
                      help="run Pallas in interpreter mode (cc defaults to 8.0)")
  parser.add_argument("--require-worktree-imports", dest="require_worktree",
                      action="store_true", default=True)
  parser.add_argument("--no-require-worktree-imports", dest="require_worktree",
                      action="store_false")
  return parser


def main(argv: list[str] | None = None) -> int:
  own, baseline = _split_dashdash(list(sys.argv[1:] if argv is None else argv))
  parser = _parser()
  args = parser.parse_args(own)
  if not baseline:
    parser.error("pass baseline AlphaFold 3 flags after --")
  run_alphafold = Path(args.run_alphafold).expanduser().resolve()
  if not run_alphafold.is_file():
    parser.error(f"baseline run_alphafold.py not found: {run_alphafold}")

  _prepare_paths()
  af3 = _import_af3_module(run_alphafold)
  modules = _import_network_modules(args.require_worktree)
  import flash_pairformer as fp  # noqa: E402

  runtime = None
  if args.mode == "autotuned":
    from mod import grid_triattn_a100_runtime as grid_runtime  # noqa: E402

    runtime = grid_runtime

  cc = args.cc
  if args.cpu_interpret and cc is None:
    cc = "8.0"

  table_entries = 0
  if args.mode == "autotuned":
    table_entries = runtime.configure(args.autotune_table)
    original_runner = af3.ModelRunner

    class PrefixModelRunner(original_runner):
      _grid_active_tokens = object()

      def run_inference(self, featurised_example, rng_key):
        active_tokens = runtime.set_active_tokens(featurised_example.get("seq_mask"))
        if active_tokens != self._grid_active_tokens:
          # The Pallas row grid is static.  JAX otherwise reuses a compiled
          # model for equal input shapes even when the live-prefix count changes.
          self.__dict__.pop("_model", None)
          self._grid_active_tokens = active_tokens
        return super().run_inference(featurised_example, rng_key)

    af3.ModelRunner = PrefixModelRunner

  installed = False
  try:
    if args.mode != "off":
      fp.install(
          "triattn",
          modules=modules,
          block_hook=runtime.block_hook if args.mode == "autotuned" else None,
          pv_precision=args.pv_precision,
          cc=cc,
          interpret=bool(args.cpu_interpret),
          runtime_records=bool(args.runtime_records),
          reset_report=True,
      )
      installed = True

    sys.argv = [str(run_alphafold), *baseline]
    help_requested = any(arg in {"--help", "--helpshort", "--helpfull"} for arg in baseline)
    if not help_requested:
      af3.flags.mark_flags_as_required(["output_dir"])
    af3.app.run(af3.main)
  finally:
    payload = {
        "schema": "grid_triattn_a100.cli/v1",
        "mode": args.mode,
        "python": sys.executable,
        "worktree": str(WORKTREE),
        "run_alphafold": str(run_alphafold),
        "argv_after_dashdash": baseline,
        "pv_precision": args.pv_precision,
        "cc": cc,
        "interpret": bool(args.cpu_interpret),
        "table_entries": table_entries,
    }
    if runtime is not None:
      payload["grid_autotune"] = runtime.snapshot()
    if installed:
      try:
        payload["flash_pairformer"] = fp.dispatch_report()
      except Exception as exc:  # noqa: BLE001
        payload["flash_pairformer"] = {
            "error": f"dispatch_report failed: {type(exc).__name__}: {exc}"
        }
      fp.uninstall()
    _write_json(args.dispatch_report, payload)
    if args.print_dispatch and args.dispatch_report != "-":
      print(json.dumps(payload, indent=2, sort_keys=True), file=sys.stderr)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
