#!/usr/bin/env python
"""Run the baseline AlphaFold 3 CLI with the flash_pairformer adapter installed.

Usage:

    python -B scripts/run_af3_flash_pairformer.py {off,triattn,trimul,both} \\
        [adapter flags] -- [baseline run_alphafold.py flags]

Everything after ``--`` is passed verbatim to ``run_alphafold.py``.  ``off``
never imports the kernels and never enumerates GPU devices; the stock classes
are used untouched.  For a CPU module-parity check use the replay-equivalent
qualification path (A100 tile row + explicit interpretation):

    python -B scripts/run_af3_flash_pairformer.py triattn \\
        --cc 8.0 --cpu-interpret --pv-precision bf16_split \\
        --dispatch-report /tmp/af3_fp_dispatch.json \\
        -- --json_path=/path/in.json --output_dir=/tmp/out \\
           --model_dir=/path/af3_params --db_dir=/path/dbs

The worktree must be the ``alphafold3`` that is imported.  This script puts
``<worktree>/src`` and ``<worktree>/mod`` first on ``sys.path`` and refuses by
default if a foreign editable install (for example the experimental
``alphafold3/.venv`` with ``_editable_skbc_alphafold3``) still wins.  Install
this worktree into an isolated environment (``uv venv && uv pip install -e .``)
rather than reusing the experimental checkout's editable install.  Pass
``--no-require-worktree-imports`` only to inspect that situation.

The dispatch report is optional.  It keeps trace-site records (one per traced
call site) separate from runtime-execution records (``--runtime-records``), and
labels every record with the AF3 stack scope, direction, shape/dtype, route,
compute capability, ``pv_precision`` and ``interpret`` flag.
"""
from __future__ import annotations

import argparse
import atexit
import datetime
import importlib
import json
import os
import runpy
import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[1]
MOD_DIR = WORKTREE / "mod"
SRC_DIR = WORKTREE / "src"
DEFAULT_RUN_ALPHAFOLD = WORKTREE / "run_alphafold.py"

SAMPLE = """\
# Python API (CPU module parity; same qualification path as replay.attention_interpret):
import flash_pairformer
flash_pairformer.install("both", cc="8.0", interpret=True,
                         pv_precision="bf16_split")   # pv None = kernel default
# ... run your hk.transform(...).apply(...) ...
print(flash_pairformer.dispatch_report())
flash_pairformer.uninstall()

# CLI (baseline AF3 flags must come after --):
python -B scripts/run_af3_flash_pairformer.py both \\
  --cc 8.0 --cpu-interpret --pv-precision bf16_split \\
  --dispatch-report /tmp/af3_fp_dispatch.json --runtime-records --print-dispatch \\
  -- --json_path=/path/input.json --output_dir=/tmp/af3_out \\
     --model_dir=/path/af3_params --db_dir=/path/af3_dbs
"""


def _split_dashdash(argv):
  if "--" in argv:
    i = argv.index("--")
    return argv[:i], argv[i + 1:]
  return argv, []


def _prepend(path: Path):
  value = str(path)
  if value in sys.path:
    sys.path.remove(value)
  sys.path.insert(0, value)


def _prepare_paths():
  # ``mod`` first so ``import flash_pairformer`` resolves to this worktree;
  # ``src`` next so ``alphafold3`` can resolve here in a clean environment.
  _prepend(SRC_DIR)
  _prepend(MOD_DIR)


def _import_af3_modules(require_worktree: bool):
  import alphafold3.model.network.modules as modules
  module_file = Path(modules.__file__).resolve()
  expected = (SRC_DIR / "alphafold3").resolve()
  ok = module_file == expected or expected in module_file.parents
  info = dict(
      module_file=str(module_file),
      expected_worktree_package=str(expected),
      worktree=str(WORKTREE),
      ok=ok,
      note=("imported from the target worktree" if ok else
            "a foreign alphafold3 (typically the experimental checkout's editable install) wins"),
  )
  if not ok:
    message = (
        "error: alphafold3 resolved to %s, not %s.\n"
        "This interpreter has an editable install of a different checkout (the experimental\n"
        "alphafold3/.venv uses a ScikitBuildRedirectingFinder on sys.meta_path, so PYTHONPATH\n"
        "cannot override it). Install THIS worktree into an isolated environment, e.g.\n"
        "  uv venv .venv && . .venv/bin/activate && uv pip install -e %s\n"
        "and run this script with that interpreter. Pass --no-require-worktree-imports to\n"
        "continue against the foreign checkout for inspection only."
    ) % (module_file, expected, WORKTREE)
    if require_worktree:
      raise SystemExit(message)
    print("WARNING: " + message, file=sys.stderr)
  return modules, info


def _load_hook(spec, flag="--attention-hook"):
  if not spec:
    return None
  if ":" not in spec:
    raise SystemExit(f"{flag} must be module:callable, got {spec!r}")
  module_name, attr = spec.split(":", 1)
  obj = importlib.import_module(module_name)
  for part in attr.split("."):
    obj = getattr(obj, part)
  if not callable(obj):
    raise SystemExit(f"{flag} target {spec!r} is not callable")
  return obj


def _jsonable(obj):
  if isinstance(obj, dict):
    return {str(k): _jsonable(v) for k, v in obj.items()}
  if isinstance(obj, (list, tuple)):
    return [_jsonable(v) for v in obj]
  if isinstance(obj, set):
    return sorted(_jsonable(v) for v in obj)
  if isinstance(obj, (str, int, float, bool)) or obj is None:
    return obj
  try:
    return obj.item()
  except Exception:
    return str(obj)


class _Report:
  def __init__(self, path, print_dispatch, extra):
    self.path = path
    self.print_dispatch = print_dispatch
    self.extra = extra
    self.done = False
    self.adapter = None

  def finish(self):
    if self.done:
      return
    self.done = True
    if self.adapter is not None:
      try:
        payload = self.adapter.dispatch_report()
      except Exception as exc:  # noqa: BLE001
        payload = {"schema": "flash_pairformer.af3.dispatch/v1",
                   "error": f"dispatch_report failed: {type(exc).__name__}: {exc}"}
      try:
        self.adapter.uninstall()
      except Exception:  # noqa: BLE001
        pass
    else:
      payload = {
          "schema": "flash_pairformer.af3.dispatch/v1",
          "mode": "off",
          "trace": [],
          "runtime": [],
          "summary": [],
          "qualification": {"note": "off mode: no kernel import and no device enumeration"},
      }
    payload.update(self.extra)
    payload.setdefault("limitations", [])
    payload["generated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    text = json.dumps(_jsonable(payload), indent=2, sort_keys=True)
    if self.path:
      if self.path == "-":
        print(text)
      else:
        Path(self.path).write_text(text + "\n")
    if self.print_dispatch:
      summary = payload.get("summary") or []
      print("flash_pairformer dispatch summary:", file=sys.stderr)
      for row in summary:
        print(
            "  {stack} {op} {direction} {route} shape={shape} dtype={dtype} "
            "cc={cc} pv={pv} interpret={interpret} trace={trace_count} runtime={runtime_count}".format(
                stack=row.get("stack"), op=row.get("op"), direction=row.get("direction"),
                route=row.get("route"), shape=row.get("shape"), dtype=row.get("dtype"),
                cc=row.get("cc"), pv=row.get("pv_precision"),
                interpret=row.get("interpret"), trace_count=row.get("trace_count"),
                runtime_count=row.get("runtime_count")),
            file=sys.stderr)
      if not summary:
        print("  (no dispatched calls)", file=sys.stderr)


def _build_parser():
  parser = argparse.ArgumentParser(
      prog="run_af3_flash_pairformer.py",
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter,
      epilog="SAMPLE\n" + SAMPLE)
  parser.add_argument("mode", nargs="?", choices=("off", "triattn", "trimul", "both"),
                      default=None, help="adapter mode (or --mode); default both")
  parser.add_argument("--mode", dest="mode_opt", choices=("off", "triattn", "trimul", "both"),
                      default=None, help="adapter mode (same as the positional)")
  parser.add_argument("--run-alphafold", default=str(DEFAULT_RUN_ALPHAFOLD),
                      help="baseline run_alphafold.py (default: this worktree)")
  parser.add_argument("--dispatch-report", default=None, metavar="PATH",
                      help="write the JSON dispatch report to PATH ('-' = stdout)")
  parser.add_argument("--runtime-records", action="store_true",
                      help="also record each runtime execution (jax.debug.callback)")
  parser.add_argument("--print-dispatch", action="store_true",
                      help="print a dispatch summary to stderr")
  parser.add_argument("--pv-precision", choices=("bf16", "fp16", "bf16_split"), default=None,
                      help="attention P x V precision (default: delivered kernel/table default, bf16_split)")
  parser.add_argument("--cc", default=None,
                      help="explicit compute capability for served checks (e.g. 8.0 for the A100 row)")
  parser.add_argument("--cpu-interpret", action="store_true",
                      help="explicitly run Pallas in JAX interpreter mode; cc defaults to 8.0")
  parser.add_argument("--attention-hook", default=None, metavar="MODULE:CALLABLE",
                      help="optional GridSelfAttention interception hook (see af3.ATTENTION_HOOK_DOC)")
  parser.add_argument("--block-hook", default=None, metavar="MODULE:CALLABLE",
                      help="early GridSelfAttention hook; returns None or (output, route) (see af3.BLOCK_HOOK_DOC)")
  parser.add_argument("--require-worktree-imports", dest="require_worktree",
                      action="store_true", default=True,
                      help="refuse a foreign alphafold3 (default)")
  parser.add_argument("--no-require-worktree-imports", dest="require_worktree",
                      action="store_false",
                      help="warn instead of refusing a foreign alphafold3")
  parser.add_argument("--print-sample", action="store_true",
                      help="print the Python and CLI sample calls and exit")
  return parser


def main(argv=None):
  ours, baseline = _split_dashdash(list(sys.argv[1:] if argv is None else argv))
  parser = _build_parser()
  args = parser.parse_args(ours)
  if args.print_sample:
    print(SAMPLE)
    return 0
  mode = args.mode_opt or args.mode or "both"
  run_alphafold = Path(args.run_alphafold).resolve()
  if not run_alphafold.is_file():
    parser.error(f"baseline run_alphafold.py not found: {run_alphafold}")
  if not baseline:
    parser.error("pass the baseline AlphaFold 3 CLI flags after --")

  _prepare_paths()
  modules, import_info = _import_af3_modules(args.require_worktree)
  hook = _load_hook(args.attention_hook, "--attention-hook")
  block_hook = _load_hook(args.block_hook, "--block-hook")

  report = _Report(args.dispatch_report, args.print_dispatch, {
      "python": sys.executable,
      "worktree": str(WORKTREE),
      "run_alphafold": str(run_alphafold),
      "argv_after_dashdash": baseline,
      "alphafold3_import": import_info,
      "mode": mode,
      "flags": {
          "pv_precision": args.pv_precision,
          "cc": args.cc,
          "cpu_interpret": bool(args.cpu_interpret),
          "runtime_records": bool(args.runtime_records),
          "block_hook": args.block_hook,
          "require_worktree_imports": bool(args.require_worktree),
      },
      "limitations": [
          "trace records are one per traced call site; runtime records need --runtime-records",
          "fused routes require bf16 pair activations and a served shape; otherwise stock serves and the reason is recorded",
          "off mode performs no kernel import and no device enumeration",
          "the target worktree must be installed; a foreign editable alphafold3 is refused by default",
          "pv_precision defaults to the delivered kernel/table default (bf16_split)",
          "attention hooks run only when the fused triangle-attention route is served; SKIP delegates to stock",
          "block hooks run immediately before the fused prologue and replace the whole block when they return (output, route)",
      ],
  })
  atexit.register(report.finish)

  if mode != "off":
    import flash_pairformer as fp
    report.adapter = fp
    fp.install(
        mode,
        modules=modules,
        attention_hook=hook,
        block_hook=block_hook,
        pv_precision=args.pv_precision,
        cc=args.cc,
        interpret=bool(args.cpu_interpret),
        runtime_records=bool(args.runtime_records),
        reset_report=True,
    )
  elif hook is not None or block_hook is not None:
    print("WARNING: --attention-hook/--block-hook are ignored in off mode", file=sys.stderr)

  sys.argv = [str(run_alphafold)] + baseline
  try:
    runpy.run_path(str(run_alphafold), run_name="__main__")
  finally:
    report.finish()
  return 0


if __name__ == "__main__":
  sys.exit(main())
