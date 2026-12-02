"""fpf_pallas_serve.py - the smallest tile-policy / serving layer for the vendored Pallas kernels.

Vendored and trimmed from Anthropic uplifting-biomolecular-modeling @ f4f62fa
(common/opt_core/opt_core/kernels/fpf_pallas_serve.py); see NOTICE. This module keeps the symbols the AF3
``patch.py`` adapter imports from ``opt_core.kernels.fpf_pallas_serve``:

    TILE_TABLES, TILE_TABLES_SOURCE, FALLBACK_CC, Refusal
    tables_for, tiles_label, trimul_cfg, attn_cfg, required_multiple, kernel_n, head_dim, served_reason

plus ``compute_capability`` / ``generation`` / ``safe_row``. Trimmed away (not needed by the adapter, and kept out to
avoid kit dependencies): the f32 kernel route (``fpf_pallas_f32``), the +bias kernel route (``fpf_pallas_bias``), the
``safe_settings`` reporting helper, the ``pallas_glut`` route, the ``trimul_block`` / ``tri_attn_block`` wrappers (the
Haiku adapter calls the kernel modules directly), and the reference implementations.

The tile tables, the generation-safe rows and the refusal names are copied verbatim from the carried core. One
deliberate difference: a compute capability without its own table but inside a named generation is served the
generation-safe rows directly (no ``safe_settings`` side line). Everything else follows the upstream policy, including
the ``OPT_CORE_PALLAS_ALLOW_FALLBACK_CC`` opt-in and the ``no_tiles`` refusal.

Stdlib at import; ``compute_capability`` imports jax lazily and only when no capability is supplied.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional, Sequence, Tuple

NAME = "fpf_pallas"
TRIMUL_FILE, TRIATTN_FILE = "trimul_pallas", "triattn_pallas"


TILE_TABLES: Dict[str, Dict[str, Any]] = {
    "8.0": dict(   # A100 80GB (sm_80: 163 KB of shared memory per block, mma.sync - no TMA/wgmma), swept on the jax 0.10.2 and jax 0.5.3 images (A100-SXM4 and
                   # A100 PCIe parts); every default-row tile divides 64 (pair sizes pad to the same multiple as on sm_90). The sm_90 rows also compile and hold
                   # the class here; these are 1.1x (bf16 trimul), 1.1-1.4x (bf16 attention) and 2-5x (f32 attention) faster than them on this part.
        trimul=dict(t1=64, w1=4, s1=2, t2=64, w2=4, s2=2, ein="xla"), trimul_by_n={},
        attn_default=dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=32, wa=4, sa=3, pv="bf16_split"),
        attn_by_n={768: dict(bq=128), 1024: dict(t2=128, w2=8, bk=64), 1536: dict(bq=128), 2048: dict(t1=128, bk=64)},
        # f32 rows (fpf_pallas_f32): one attention row serves both jax lines; the triangle multiplication's fastest tiles differ per jax line on
        # sm_80 (each line's row is ~1.25x slower on the other): the base rows are the jax 0.10 line's, f32_by_jax_line["0.5"] the jax 0.5 line's.
        attn_f32_default=dict(t1=64, w1=4, hc1=64, t2=32, w2=4, hc2=32, bq=64, bk=64, wa=4, sa=2, vt=1),
        attn_f32_by_n={},
        trimul_f32=dict(t1=32, w1=4, hc1=64, t2=64, w2=4, hc2=32, ein="xla"),
        trimul_f32_by_n={},
        f32_by_jax_line={"0.5": dict(trimul_f32=dict(t1=64, w1=4, hc1=32, t2=64, w2=4, hc2=16, ein="xla"), trimul_f32_by_n={})}),
    "9.0": dict(   # H100 80GB HBM3
        trimul=dict(t1=64, w1=8, s1=2, t2=64, w2=8, s2=2, ein="xla"), trimul_by_n={},
        attn_default=dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=64, wa=4, sa=3, pv="bf16_split"),
        attn_by_n={1024: dict(bq=128, bk=32, wa=4, sa=3)},
        attn_f32_default=dict(t1=64, w1=4, hc1=128, t2=64, w2=4, hc2=64, bq=64, bk=64, wa=4, sa=2, vt=1),
        attn_f32_by_n={1408: dict(bq=128, bk=32, sa=2)},
        trimul_f32=dict(t1=64, w1=4, hc1=32, t2=64, w2=4, hc2=32, ein="xla"),
        trimul_f32_by_n={}),
    "10.0": dict(  # B200 (sm_100a), swept on jax 0.10.2 / CUDA 12.9 wheels
        trimul=dict(t1=128, w1=8, s1=2, t2=64, w2=4, s2=3, ein="xla"),
        trimul_by_n={256: dict(t2=128, w2=8, s2=2), 768: dict(t2=128, w2=8, s2=2)},
        attn_default=dict(t1=128, w1=4, t2=128, w2=4, bq=128, bk=32, wa=4, sa=2, pv="bf16_split"),
        attn_by_n={256: dict(sa=3)}),
    "10.3": dict(  # B300 SXM6 AC (sm_103a)
        trimul=dict(t1=128, w1=8, s1=2, t2=64, w2=4, s2=3, ein="xla"),
        trimul_by_n={256: dict(t1=64, w1=8, s1=2, t2=64, w2=8, s2=2), 768: dict(t2=128, w2=8, s2=2)},
        attn_default=dict(t1=128, w1=4, t2=128, w2=4, bq=128, bk=32, wa=4, sa=2, pv="bf16_split"),
        attn_by_n={256: dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=64, wa=4, sa=3)}),
}
TILE_TABLES_SOURCE = {"8.0": "A100 sweeps", "9.0": "H100 sweeps", "10.0": "B200 sweeps", "10.3": "B300 sweeps"}
FALLBACK_CC = "9.0"
FALLBACK_ENV = "OPT_CORE_PALLAS_ALLOW_FALLBACK_CC"           # "1" = a capability without a table of its own runs FALLBACK_CC, RECORDED

# Generation SAFE rows: a capability without a table of its own but of a named generation ("8.6" -> "8.x") is served these
# smallest tiles (32-row tiles, one pipeline stage). Copied verbatim from the carried core.
SAFE_TABLE: Dict[str, Any] = dict(
    trimul=dict(t1=32, w1=4, s1=1, t2=32, w2=4, s2=1, ein="xla"), trimul_by_n={},
    attn_default=dict(t1=32, w1=4, t2=32, w2=4, bq=32, bk=32, wa=4, sa=1, pv="bf16_split"), attn_by_n={},
    trimul_f32=dict(t1=32, w1=4, hc1=32, t2=32, w2=4, hc2=16, ein="xla"), trimul_f32_by_n={},
    attn_f32_default=dict(t1=32, w1=4, hc1=32, t2=32, w2=4, hc2=32, bq=32, bk=32, wa=4, sa=1, vt=1), attn_f32_by_n={})
GENERATION_SAFE_TABLES: Dict[str, Dict[str, Any]] = {"8.x": SAFE_TABLE, "9.x": SAFE_TABLE, "10.x": SAFE_TABLE}

EQUATIONS = {"outgoing": "ikc,jkc->ijc", "incoming": "kjc,kic->ijc", "ikc,jkc->ijc": "ikc,jkc->ijc", "kjc,kic->ijc": "kjc,kic->ijc"}
ORIENTATIONS = {"starting": False, "ending": True, "per_row": False, "per_column": True}     # -> the kernels' `transpose` flag
HEAD_DIMS = (16, 32, 64)                              # head dims the attention prologue/epilogue tile (D a power of two >= 16)
MAX_HD = 256                                          # H * D bound (one program holds the [t, HD] q/k/v tiles)
N_MULTIPLE = 64                                       # pair-size granularity of the "9.0" table
C_RANGE = (16, 256)                                   # pair channels: C % 16 == 0 within this range
SERVED_DTYPES = {"trimul": ("bfloat16", "float32"), "triattn": ("bfloat16", "float32")}
SERVED_DTYPE = "bfloat16"
F32_DTYPE = "float32"

# refusal names (served_reason / Refusal.kind)
NO_TILES = "no_tiles"                                       # detail "no-tiles:<cc>"
RANK_NOT_3, NOT_SQUARE = "rank_not_3", "not_square"
DTYPE_NOT_SERVED = "dtype_not_served"
DTYPE_NOT_BF16 = DTYPE_NOT_SERVED
UNKNOWN_PRECISION = "unknown_precision"
PRECISION_REQUIRED = "precision_required"
N_NOT_MULTIPLE, C_NOT_MULTIPLE, C_OUT_OF_RANGE = "n_not_tile_multiple", "c_not_multiple_of_16", "c_out_of_range"
MASK_SHAPE, HEAD_DIM_UNSUPPORTED, HD_TOO_LARGE = "mask_shape", "head_dim_unsupported", "heads_x_dim_gt_256"
BACKEND_NOT_GPU, KERNEL_IMPORT_FAILED = "backend_not_gpu", "kernel_import_failed"
BIAS_KEYS_INCOMPLETE, UNKNOWN_KEY_MASK = "bias_keys_incomplete", "unknown_key_mask"
KEY_MASKS = ("by_column", "by_line")


class Refusal(RuntimeError):
    """A named refusal (``kind``, ``detail``): never a silent fallback."""

    def __init__(self, kind: str, detail: str = ""):
        self.kind = kind
        self.detail = detail
        super().__init__(f"{NAME}: {kind}" + (f" - {detail}" if detail else ""))


# ------------------------------------------------------------------------------------------------------------------ tables
F32_BY_JAX_LINE = "f32_by_jax_line"
_LINE_TABLES: Dict[Tuple[str, str], Dict[str, Any]] = {}


def jax_line(version: Optional[str] = None) -> str:
    """The jax release line 'major.minor' of ``version`` (default: the imported / importable jax's ``__version__``; 'none' without jax)."""
    v = version
    if v is None:
        import sys
        j = sys.modules.get("jax")
        if j is None:
            try:
                import jax as j  # noqa: WPS433
            except Exception:  # noqa: BLE001
                return "none"
        v = getattr(j, "__version__", "") or ""
    parts = re.match(r"^(\d+)\.(\d+)", str(v))
    return f"{int(parts.group(1))}.{int(parts.group(2))}" if parts else "none"


def _line_table(cc: str) -> Dict[str, Any]:
    """``TILE_TABLES[cc]`` as served on this jax line: a table with ``f32_by_jax_line`` rows for ``jax_line()`` answers with those rows."""
    t = TILE_TABLES[cc]
    by_line = t.get(F32_BY_JAX_LINE)
    if not by_line:
        return t
    line = jax_line()
    if line not in by_line:
        return t
    key = (cc, line)
    if key not in _LINE_TABLES:
        merged = {k: v for k, v in t.items() if k != F32_BY_JAX_LINE}
        merged.update(by_line[line])
        _LINE_TABLES[key] = merged
    return _LINE_TABLES[key]


def generation(cc: Optional[str]) -> Optional[str]:
    """The generation key of a capability - "8.6" -> "8.x" - when GENERATION_SAFE_TABLES names it; else None."""
    m = re.match(r"^\s*(\d+)\.(\d+)\s*$", cc or "")
    if not m:
        return None
    gen = f"{int(m.group(1))}.x"
    return gen if gen in GENERATION_SAFE_TABLES else None


def safe_row(cc: Optional[str], family: str, dtype: Any = SERVED_DTYPE) -> Dict[str, Any]:
    """The generation SAFE row for ``family`` ("trimul" | "attn" / "triattn") at ``dtype``. Raises Refusal(no_tiles)."""
    gen = generation(cc)
    if gen is None:
        raise Refusal(NO_TILES, f"no-tiles:{cc or '?'} (no generation safe rows for this compute capability; generations: {sorted(GENERATION_SAFE_TABLES)})")
    base = {"trimul": "trimul", "attn": "attn", "triattn": "attn"}[family]
    row, _ = _rows(GENERATION_SAFE_TABLES[gen], base, dtype, cc)
    return row


def tables_for(cc: Optional[str] = None) -> Tuple[str, Dict[str, Any], bool]:
    """``(cc, table, own)``: (1) the capability's OWN table (own=True); (2) a capability of a named generation but without a
    table is served the generation SAFE rows (own=False); (3) any other is REFUSED with ``no_tiles`` unless
    ``OPT_CORE_PALLAS_ALLOW_FALLBACK_CC=1`` opts in to the ``FALLBACK_CC`` table (own=False). Never silent."""
    cc = cc if cc is not None else compute_capability()
    if cc in TILE_TABLES:
        return cc, _line_table(cc), True
    gen = generation(cc)
    if gen is not None:
        return cc, GENERATION_SAFE_TABLES[gen], False
    if os.environ.get(FALLBACK_ENV, "").strip() == "1":
        return cc, TILE_TABLES[FALLBACK_CC], False
    raise Refusal(NO_TILES, f"no-tiles:{cc or '?'} (tile tables: {sorted(TILE_TABLES)}; generation safe rows: {sorted(GENERATION_SAFE_TABLES)}; "
                            f"set {FALLBACK_ENV}=1 to run the {FALLBACK_CC} table on this part, or run the stock mode)")


def tiles_label(cc: Optional[str] = None, own: Optional[bool] = None) -> str:
    """The SERVED-line word for the tiles in use: "own:<cc>", "safe:<generation>" or "fallback:<cc>-><FALLBACK_CC>"."""
    if own is None:
        cc, _, own = tables_for(cc)
    if own:
        return f"own:{cc}"
    gen = generation(cc)
    return f"safe:{gen}" if gen is not None else f"fallback:{cc or '?'}->{FALLBACK_CC}"


def compute_capability() -> str:
    """``str(jax.devices()[0].compute_capability)`` or "" (no jax / no GPU device)."""
    try:
        import jax  # noqa: WPS433
        return str(getattr(jax.devices()[0], "compute_capability", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def _dtype_name(dtype: Any) -> str:
    """The dtype's name; accepts a dtype instance (array.dtype), a dtype class (jnp.bfloat16) or a numpy dtype."""
    n = getattr(dtype, "name", None)
    if n:
        return str(n)
    n = getattr(getattr(dtype, "dtype", None), "name", None)
    return str(n) if n else str(dtype)


def _rows(t: Dict[str, Any], base: str, dtype: Any, cc_: Optional[str]):
    """(default row, by-N rows) of table ``t`` for ``base`` at ``dtype`` (bf16 rows, or the *_f32 rows for float32)."""
    f32 = _dtype_name(dtype) == F32_DTYPE
    key = {"trimul": ("trimul_f32", "trimul_f32_by_n") if f32 else ("trimul", "trimul_by_n"),
           "attn": ("attn_f32_default", "attn_f32_by_n") if f32 else ("attn_default", "attn_by_n")}[base]
    if key[0] not in t:
        raise Refusal(NO_TILES, f"no-f32-tiles:{cc_ or '?'} ({base})")
    return dict(t[key[0]]), dict(t.get(key[1], {}))


def trimul_cfg(n: int, cc: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None, dtype: Any = SERVED_DTYPE) -> Dict[str, Any]:
    """The triangle-multiplication tile config for pair size ``n``: table row, then its per-N row, then ``overrides``."""
    cc_, t, _ = tables_for(cc)
    out, by_n = _rows(t, "trimul", dtype, cc_)
    out.update({k: v for k, v in by_n.get(int(n), {}).items()})
    out.update(overrides or {})
    return out


def attn_cfg(n: int, cc: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None, dtype: Any = SERVED_DTYPE) -> Dict[str, Any]:
    """The triangle-attention tile config for pair size ``n``: table row, then its per-N row, then ``overrides``."""
    cc_, t, _ = tables_for(cc)
    out, by_n = _rows(t, "attn", dtype, cc_)
    out.update({k: v for k, v in by_n.get(int(n), {}).items()})
    out.update(overrides or {})
    return out


def required_multiple(kind: str, n: Optional[int] = None, cc: Optional[str] = None, dtype: Any = SERVED_DTYPE) -> int:
    """The pair-size multiple the tiles require for ``kind`` ("trimul": lcm(t1, t2 [, tm, tn, tk]); "triattn": lcm(t1, t2, bq, bk))."""
    import math
    if kind == "trimul":
        c = trimul_cfg(int(n) if n is not None else -1, cc, dtype=dtype)
        tiles = [c["t1"], c["t2"]] + ([c["tm"], c["tn"], c["tk"]] if c.get("ein") == "pallas" else [])
    else:
        c = attn_cfg(int(n) if n is not None else -1, cc, dtype=dtype)
        tiles = [c["t1"], c["t2"], c["bq"], c["bk"]]
    out = 1
    for t in tiles:
        out = out * int(t) // math.gcd(out, int(t))
    return out


def kernel_n(kind: str, n: int, cc: Optional[str] = None, dtype: Any = SERVED_DTYPE) -> int:
    """The pair size the kernels run at for a model pair size ``n``: ``n`` rounded UP to required_multiple (the blocks
    zero-pad act/mask to it and slice the result back; padded keys are masked)."""
    m = required_multiple(kind, None, cc, dtype)
    nk = -(-int(n) // m) * m
    m2 = required_multiple(kind, nk, cc, dtype)
    return nk if nk % m2 == 0 else -(-int(n) // m2) * m2


def head_dim(c: int, num_head: int) -> int:
    """The head dim the attention block serves for ``c`` channels over ``num_head`` heads: ``max(c // num_head, 16)``."""
    return max(int(c) // int(num_head), 16)


def served_reason(kind: str, act_shape: Sequence[int], act_dtype: Any, mask_shape: Optional[Sequence[int]],
                  num_head: Optional[int] = None, cc: Optional[str] = None, pad: bool = True) -> Optional[str]:
    """``None`` when a block of ``kind`` ("trimul" | "triattn") serves this call, else the refusal's name. ``act_shape``
    ``[N,N,C]``, ``mask_shape`` ``[N,N]`` (None = refused). ``cc`` None = the ``"9.0"`` table's 64. ``pad`` True: any N is
    served (the wrapper pads to kernel_n); False: N itself must be a tile multiple."""
    shape = tuple(int(s) for s in act_shape)
    if len(shape) != 3:
        return RANK_NOT_3
    if _dtype_name(act_dtype) not in SERVED_DTYPES.get(kind, (SERVED_DTYPE,)):
        return DTYPE_NOT_SERVED
    n, n2, c = shape
    if n != n2:
        return NOT_SQUARE
    if not pad and n % (required_multiple(kind, n, cc, act_dtype) if cc is not None else N_MULTIPLE) != 0:
        return N_NOT_MULTIPLE
    if c % 16 != 0:
        return C_NOT_MULTIPLE
    if not (C_RANGE[0] <= c <= C_RANGE[1]):
        return C_OUT_OF_RANGE
    if mask_shape is None or tuple(int(s) for s in mask_shape) != (n, n):
        return MASK_SHAPE
    if kind == "triattn":
        if num_head is None:
            return HEAD_DIM_UNSUPPORTED
        d = head_dim(c, num_head)
        if d not in HEAD_DIMS:
            return HEAD_DIM_UNSUPPORTED
        if int(num_head) * d > MAX_HD:
            return HD_TOO_LARGE
    return None


def attention_core(q, k, v, bias, key_mask, *, cfg: Optional[Dict[str, Any]] = None, cc: Optional[str] = None,
                   out_dtype=None, interpret: bool = False, pv_precision: Optional[str] = None):
    """The flash core alone: ``q/k/v [B,S,H,D]``, ``bias [H,S,S]`` or ``[1,H,S,S]``, ``key_mask [B,S]`` bool -> ``[B,S,H,D]``.
    ``pv_precision``: ``"bf16_split"`` (serving default: hi+lo P, V stays bf16), ``"fp16"`` (P and V in fp16) or ``"bf16"``
    (upstream-faithful diagnostic); None = ``"bf16_split"``. ``interpret`` runs the Pallas program on the JAX interpreter."""
    from . import triattn_pallas as A  # noqa: WPS433
    S = int(q.shape[1])
    c = attn_cfg(S, cc, cfg)
    b = bias if bias.ndim == 4 else bias[None]
    return A.flash_attention_bshd(q, k, v, b, key_mask, scale=None, bq=c["bq"], bk=c["bk"], num_warps=c["wa"],
                                  num_stages=c["sa"], out_dtype=out_dtype, interpret=interpret, pv_precision=pv_precision)
