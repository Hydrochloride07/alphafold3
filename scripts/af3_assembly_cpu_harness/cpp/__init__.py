"""Adapter-local loader for the stock AF3 compiled extension.

This package is intentionally outside the baseline installation.  It only
bridges the installed native extension and adds the missing indexing surface
required by the source checkout's Python API.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import numpy as np
from pathlib import Path
import sys


_MODULE_NAME = "alphafold3.cpp"
_INDEXING_MODULE = "alphafold3._assembly_cpp_indexing"
_MEMBERSHIP_MODULE = "alphafold3._assembly_cpp_membership"


def _candidate_paths() -> list[Path]:
  configured = os.environ.get("AF3_CPP_EXTENSION")
  candidates = [Path(configured)] if configured else []
  prefix = Path(sys.prefix)
  candidates.extend(prefix.glob("lib/python*/site-packages/alphafold3/cpp*.so"))
  candidates.extend(prefix.glob("Lib/site-packages/alphafold3/cpp*.so"))
  return candidates


def _load_indexing():
  path = Path(__file__).resolve().with_name("indexing.py")
  spec = importlib.util.spec_from_file_location(_INDEXING_MODULE, path)
  if spec is None or spec.loader is None:
    raise ImportError(f"Could not load adapter indexing module: {path}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _load_python_module(name, filename):
  path = Path(__file__).resolve().with_name(filename)
  spec = importlib.util.spec_from_file_location(name, path)
  if spec is None or spec.loader is None:
    raise ImportError(f"Could not load adapter cpp module: {path}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _load_native():
  adapter_module = sys.modules.get(_MODULE_NAME)
  for candidate in _candidate_paths():
    if candidate.is_file():
      loader = importlib.machinery.ExtensionFileLoader(_MODULE_NAME, str(candidate))
      spec = importlib.util.spec_from_loader(_MODULE_NAME, loader)
      module = importlib.util.module_from_spec(spec)
      try:
        loader.exec_module(module)
      finally:
        sys.modules[_MODULE_NAME] = adapter_module
      return module
  raise ImportError(
      "No AF3 compiled extension found; set AF3_CPP_EXTENSION to the "
      "stock alphafold3 cpp*.so."
  )


_native = _load_native()
for _name, _value in vars(_native).items():
  if not _name.startswith("_"):
    globals()[_name] = _value
_indexing = _load_indexing()
_native.indexing = _indexing
globals()["indexing"] = _indexing
_membership = _load_python_module(_MEMBERSHIP_MODULE, "membership.py")
_native.membership.isin = _membership.configure(_native.membership)
sys.modules[f"{_MODULE_NAME}.membership"] = _native.membership
globals()["membership"] = _native.membership
_selected_polymer_residue_mask = _native.mmcif_utils.selected_polymer_residue_mask


def _selected_polymer_residue_mask_array(*args, **kwargs):
  return np.asarray(_selected_polymer_residue_mask(*args, **kwargs), dtype=bool)


_native.mmcif_utils.selected_polymer_residue_mask = (
    _selected_polymer_residue_mask_array
)
_selected_ligand_residue_mask = _native.mmcif_utils.selected_ligand_residue_mask


def _selected_ligand_residue_mask_arrays(*args, **kwargs):
  return tuple(
      np.asarray(mask, dtype=bool)
      for mask in _selected_ligand_residue_mask(*args, **kwargs)
  )


_native.mmcif_utils.selected_ligand_residue_mask = (
    _selected_ligand_residue_mask_arrays
)
sys.modules[f"{_MODULE_NAME}.indexing"] = _native.indexing


def _map_residue_keys(src_arrays, query_arrays):
  source_columns = [np.asarray(column, dtype=object) for column in src_arrays]
  query_columns = [np.asarray(column, dtype=object) for column in query_arrays]
  if len(source_columns) != 4 or len(query_columns) != 4:
    raise ValueError("Residue keys must have exactly four columns.")
  source_keys = list(zip(*source_columns))
  query_keys = list(zip(*query_columns))
  source_lookup = {key: index for index, key in enumerate(source_keys)}
  try:
    return np.asarray(
        [source_lookup[key] for key in query_keys], dtype=np.int64
    )
  except KeyError as error:
    raise KeyError(error.args[0]) from error


_native.mmcif_utils.map_residue_keys = _map_residue_keys
