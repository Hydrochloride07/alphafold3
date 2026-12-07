"""Runtime dispatch for the measured A100 BF16 Grid attention table.

The table is keyed by AF3 bucket, head count, and head depth.  The block hook
uses the host-validated live-token prefix for the Pallas row grid while the
caller retains the bucket-sized pair activation.  Calls that do not match the
measured SM80/BF16 path return ``None`` so the FlashPairformer adapter serves
its normal Flash route.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import types
from collections import Counter
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from mod import grid_triattn_a100_autotune as schema
from mod.flash_pairformer.kernels import fpf_pallas_serve as serve
from mod.flash_pairformer.kernels import triattn_pallas as flash


MOD_DIR = Path(__file__).resolve().parent
_LOCK = threading.RLock()
_STATE: dict[str, Any] = {
    "table_path": None,
    "table": {},
    "bucket": None,
    "active_tokens": None,
}
_ROUTES: Counter[str] = Counter()


def _namespace_module(name: str) -> types.ModuleType:
  module = sys.modules.get(name)
  if module is None:
    module = types.ModuleType(name)
    module.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = module
  return module


def _install_vendored_opt_core() -> None:
  """Make the untouched Grid kernels resolve their historical opt_core import.

  The measured ``grid_triattn_prefix.py`` and ``grid_triattn_grouped.py`` files
  import ``opt_core.kernels.fpf_pallas.triattn_pallas``.  Their bytes are part
  of the autotune provenance, so this adapter aliases that module name to the
  vendored FlashPairformer kernel instead of editing either measured file.
  """
  opt_core = _namespace_module("opt_core")
  kernels = _namespace_module("opt_core.kernels")
  fpf_pallas = _namespace_module("opt_core.kernels.fpf_pallas")
  sys.modules["opt_core.kernels.fpf_pallas.triattn_pallas"] = flash
  opt_core.kernels = kernels  # type: ignore[attr-defined]
  kernels.fpf_pallas = fpf_pallas  # type: ignore[attr-defined]
  kernels.fpf_pallas_serve = serve  # type: ignore[attr-defined]
  fpf_pallas.triattn_pallas = flash  # type: ignore[attr-defined]


_install_vendored_opt_core()


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_provenance(table_path: Path, table: dict[str, Any]) -> None:
  expected = {
      "prefix_kernel_sha256": MOD_DIR / "grid_triattn_prefix.py",
      "grouped_kernel_sha256": MOD_DIR / "grid_triattn_grouped.py",
  }
  for field, path in expected.items():
    if table.get(field) != _sha256(path):
      raise ValueError(
          f"Autotune table provenance mismatch for {field}: "
          f"table={table.get(field)!r}, file={path}"
      )


def _validate_entry(key: tuple[int, int, int], configuration: dict[str, Any]) -> None:
  kind = configuration.get("kind")
  if kind not in {"flash", "prefix", "grouped"}:
    raise ValueError(f"Unsupported Grid autotune kind for {key}: {kind!r}")
  for field in ("bq", "bk", "warps", "stages"):
    value = configuration.get(field)
    if not isinstance(value, int) or value <= 0:
      raise ValueError(f"Invalid {field} for Grid autotune entry {key}: {value!r}")
  if kind == "grouped":
    group = configuration.get("query_group")
    if not isinstance(group, int) or group <= 0:
      raise ValueError(f"Invalid query_group for Grid autotune entry {key}: {group!r}")


def configure(table_path: str | Path | None = None) -> int:
  """Load and validate an autotune table.  Returns the entry count."""
  path = Path(table_path or schema.TABLE_PATH).expanduser().resolve()
  raw = json.loads(path.read_text())
  _validate_provenance(path, raw)
  entries = schema.load_table(path)
  for key, configuration in entries.items():
    _validate_entry(key, configuration)
  with _LOCK:
    _STATE["table_path"] = str(path)
    _STATE["table"] = entries
    _STATE["bucket"] = None
    _STATE["active_tokens"] = None
    _ROUTES.clear()
  return len(entries)


def set_active_tokens(seq_mask: Any) -> int | None:
  """Record the contiguous live-token prefix before the model is traced."""
  if seq_mask is None:
    with _LOCK:
      _STATE["bucket"] = None
      _STATE["active_tokens"] = None
    return None
  mask = np.asarray(seq_mask, dtype=bool)
  bucket = int(mask.shape[0]) if mask.ndim > 0 else None
  if mask.ndim != 1 or not mask.size:
    live = None
  else:
    count = int(mask.sum())
    contiguous = bool(mask[:count].all() and not mask[count:].any())
    live = count if count and contiguous else None
  with _LOCK:
    _STATE["bucket"] = bucket
    _STATE["active_tokens"] = live
  return live


def clear_active_tokens() -> None:
  with _LOCK:
    _STATE["bucket"] = None
    _STATE["active_tokens"] = None


def _fallback(reason: str) -> None:
  with _LOCK:
    _ROUTES[f"fallback:{reason}"] += 1


def _is_sm80(cc: Any) -> bool:
  return str(cc or "").replace(".", "") == "80"


def _divisible(length: int, configuration: dict[str, Any], cfg: dict[str, Any]) -> bool:
  tiles = (
      int(configuration["bq"]),
      int(configuration["bk"]),
      int(cfg["t1"]),
      int(cfg["t2"]),
  )
  return all(length % tile == 0 for tile in tiles)


def block_hook(module, act, pair_mask, params, cfg, ctx):
  """FlashPairformer block hook for the measured Grid table."""
  with _LOCK:
    table = _STATE["table"]
    bucket = _STATE["bucket"]
    active_tokens = _STATE["active_tokens"]
  if not table:
    _fallback("table_not_configured")
    return None
  if not _is_sm80(ctx.get("cc")):
    _fallback("not_sm80")
    return None
  if act.dtype != jnp.bfloat16:
    _fallback("not_bf16")
    return None
  if active_tokens is None or bucket != int(act.shape[0]) or not 0 < active_tokens <= bucket:
    _fallback("no_contiguous_prefix")
    return None
  heads, depth = int(params["H"]), int(params["D"])
  key = (int(act.shape[0]), heads, depth)
  configuration = table.get(key)
  if configuration is None:
    _fallback(f"no_entry:h{heads}d{depth}")
    return None
  if configuration["kind"] == "flash":
    _fallback(f"flash_entry:h{heads}d{depth}")
    return None
  if not _divisible(int(act.shape[0]), configuration, cfg):
    _fallback(f"tile_mismatch:h{heads}d{depth}")
    return None

  from mod import grid_triattn_rowclip

  launch_cfg = dict(cfg)
  launch_cfg.update(
      bq=configuration["bq"],
      bk=configuration["bk"],
      wa=configuration["warps"],
      sa=configuration["stages"],
  )
  transpose = bool(getattr(module, "transpose", False))
  ending_bias_transposed = bool(getattr(module.global_config, "of3_weights", False))
  result = grid_triattn_rowclip.grid(
      act,
      pair_mask,
      params,
      rows=active_tokens,
      transpose=transpose,
      ending_bias_transposed=ending_bias_transposed,
      cfg=launch_cfg,
      static_prefix=True,
      short_tail=True,
      grid_order=configuration.get("grid_order", "legacy"),
      query_group=configuration.get("query_group"),
      interpret=bool(ctx.get("interpret", False)),
  )
  route = f"autotuned:{configuration['kind']}:h{heads}d{depth}"
  with _LOCK:
    _ROUTES[route] += 1
  return result, route


def snapshot() -> dict[str, Any]:
  """Return table provenance, current prefix state, and trace-route counts."""
  with _LOCK:
    return {
        "schema": "grid_triattn_a100_autotune.runtime/v1",
        "table_path": _STATE["table_path"],
        "table_entries": len(_STATE["table"]),
        "bucket": _STATE["bucket"],
        "active_tokens": _STATE["active_tokens"],
        "routes": dict(sorted(_ROUTES.items())),
    }
