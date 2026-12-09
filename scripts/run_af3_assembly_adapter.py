#!/usr/bin/env python
"""AF3 entry point with additive assembly-template support.

This module exposes the stock ``run_alphafold.py`` flags/app/main contract and
adds one adapter-owned flag, ``--af_unmask_spec``.  All other AlphaFold 3
arguments and stock behaviour remain unchanged.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


WORKTREE = Path(__file__).resolve().parents[1]
BASELINE_RUN_ALPHAFOLD = WORKTREE / "run_alphafold.py"


def _prepend(path: Path) -> None:
  value = str(path)
  if value in sys.path:
    sys.path.remove(value)
  sys.path.insert(0, value)


for _path in (WORKTREE, WORKTREE / "src", WORKTREE / "mod"):
  _prepend(_path)


def _import_baseline():
  spec = importlib.util.spec_from_file_location(
      "_af3_assembly_adapter_baseline", BASELINE_RUN_ALPHAFOLD
  )
  if spec is None or spec.loader is None:
    raise SystemExit(
        f"Could not load baseline run_alphafold.py: {BASELINE_RUN_ALPHAFOLD}"
    )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


baseline = _import_baseline()

import alphafold3.model as _stock_model  # noqa: E402

_adapter_model_path = str(WORKTREE / "src/alphafold3/model")
if _adapter_model_path not in _stock_model.__path__:
  _stock_model.__path__.insert(0, _adapter_model_path)

if not hasattr(baseline.flags.FLAGS, "af_unmask_spec"):
  baseline.flags.DEFINE_string(
      "af_unmask_spec",
      None,
      "Path to an af3.assembly_template_policy/v1 JSON policy.  Omit for stock AF3.",
  )

from alphafold3.model import assembly_templates  # noqa: E402


_ORIGINAL_MAIN = baseline.main


def main(argv):
  spec_path = baseline.flags.FLAGS.af_unmask_spec
  if spec_path:
    policy = assembly_templates.load_policy(spec_path)
    print(
        "AF3 assembly adapter active: "
        f"mode={policy.mode} "
        f"independent_template_copies={policy.independent_template_copies} "
        f"policy_digest={policy.raw['template_digest']} "
        f"policy={spec_path}"
    )
    assembly_templates.install(policy)
  return _ORIGINAL_MAIN(argv)


app = baseline.app
flags = baseline.flags


if __name__ == "__main__":
  flags.mark_flags_as_required(["output_dir"])
  app.run(main)
