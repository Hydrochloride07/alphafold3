"""flash_pairformer - fused Pallas TriangleMultiplication / triangle attention
for AlphaFold 3, as a drop-in Haiku adapter.

This package contains only the adapter (``af3.py``) and the vendored kernels
(``kernels/``).  It is side-effect free at import: importing it does **not**
import JAX, the kernels, or AlphaFold 3, and it does **not** enumerate GPU
devices.  Call ``install`` explicitly before the first ``hk.transform`` trace:

    import flash_pairformer
    flash_pairformer.install("both")                     # off | trimul | triattn | both

For a CPU module-parity check use the same qualification path as
``flash_pairformer.replay`` (A100 row, explicit interpretation):

    flash_pairformer.install("triattn", cc="8.0", interpret=True)

The attention interception hook (used by the later quantization stage) is
documented in ``flash_pairformer.af3.ATTENTION_HOOK_DOC`` and can be installed
with ``install(..., attention_hook=fn)`` or ``set_attention_hook(fn)``.
The earlier block hook (``install(..., block_hook=fn)`` / ``set_block_hook``)
runs immediately before the fused prologue and can return ``(output, route)``
to replace the whole GridSelfAttention block; see ``BLOCK_HOOK_DOC``.

The target worktree must be the ``alphafold3`` that is imported.  An editable
install of a *different* AlphaFold 3 checkout (for example the experimental
``alphafold3/.venv`` with a ``_editable_skbc_alphafold3`` meta-path finder) wins
over ``PYTHONPATH``; install this worktree into an isolated environment
(``uv venv && uv pip install -e .``) instead of reusing that checkout.  The CLI
checks this and refuses by default (``--no-require-worktree-imports`` opts out).
"""
from __future__ import annotations

__version__ = "0.1.0"

_LAZY = frozenset({
    "MODES",
    "SKIP",
    "ATTENTION_HOOK_DOC",
    "BLOCK_HOOK_DOC",
    "KernelsUnavailable",
    "install",
    "uninstall",
    "install_from_env",
    "status",
    "dispatch_report",
    "served_report",
    "reset_report",
    "set_attention_hook",
    "get_attention_hook",
    "set_block_hook",
    "get_block_hook",
    "make_classes",
})


def __getattr__(name):
  if name in _LAZY:
    from . import af3
    return getattr(af3, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
  return sorted(set(globals()) | set(_LAZY))
