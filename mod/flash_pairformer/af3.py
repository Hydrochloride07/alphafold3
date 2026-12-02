"""Haiku adapter: AlphaFold 3 ``TriangleMultiplication`` / ``GridSelfAttention``
over the vendored A100 Pallas kernels.

The adapter is a port of the upstream (Anthropic uplifting-biomolecular-modeling
@ f4f62fa) ``af3_flashpairformer/patch.py``.  It rebinds the two classes on
``alphafold3.model.network.modules`` and each patched ``__call__`` reads the
stock checkpoint parameters under the stock Haiku scopes, so an official AF3
checkpoint loads unchanged.  The fused kernels are the carried ones in
``flash_pairformer.kernels`` (``triattn_pallas as A``, ``trimul_pallas as K``,
``fpf_pallas_serve as S``).

Qualification path (same as ``flash_pairformer.replay``):

    cfg = S.attn_cfg(N, cc=cc)            # cc="8.0" for the A100 qualification
    cfg["pv"] = "bf16_split"              # delivered/default: hi+lo P, V stays bf16
    A.grid_self_attention_fused(..., cfg=cfg, interpret=interpret)

``pv_precision`` defaults to the kernel's delivered default (the table's
``pv`` row, ``"bf16_split"``); it can be overridden explicitly.  ``interpret``
is never implied: it is passed only when the caller asks for it, and the
served checks then use the explicit ``cc`` (the CLI's CPU flag uses ``"8.0"``).

Stock semantics preserved on purpose:

* the official ending-node variant keeps the pair bias **untransposed**
  (``ending_bias_transposed=False``; only a fork's ``global_config.of3_weights``
  switches it);
* the pair mask is passed un-swapped and the kernel performs the stock
  ``swapaxes(pair_mask, -1, -2)`` key mask (``key_mask="by_column"``);
* both ``use_glu_kernel`` branches store the same ``projection`` / ``gate``
  weights under the same scopes and both equal ``projection * sigmoid(gate)``
  split into even/odd output channels, so the fused prologue is branch-agnostic;
* zero and nonzero pair-bias projections (and fully-masked rows) are handled by
  the delivered kernel; the pair-bias weights are only inspected to label the
  dispatch record.

Interception hook (for the later quantization work)
---------------------------------------------------
``set_attention_hook(hook)`` / ``install(..., attention_hook=hook)`` installs a
callback invoked from ``GridSelfAttention`` between the fused prologue and
epilogue.  See ``ATTENTION_HOOK_DOC`` for the exact signature.  It is composed
through ``ctx["default"]`` so a quant hook can call the untouched Pallas core.

No GPU enumeration in ``off`` mode: importing the kernels, ``tables_for`` and
``compute_capability`` are all lazy and are never reached by ``install("off")``
or ``status()``.
"""
from __future__ import annotations

import collections
import inspect
import logging
import math
import os
import sys
import threading

import haiku as hk
import jax
import jax.numpy as jnp

log = logging.getLogger("flash_pairformer.af3")

MODES = ("off", "trimul", "triattn", "both")
_MODE_ALIASES = {"triatt": "triattn", "attention": "triattn", "triangle_attention": "triattn",
                 "triangle_multiplication": "trimul"}
_EQUATIONS = {"ikc,jkc->ijc": "outgoing", "kjc,kic->ijc": "incoming"}
_PV_KNOWN = ("bf16", "fp16", "bf16_split")
_STACK_NAMES = ("trunk_pairformer", "msa_stack", "template_embedding_iteration",
                "confidence_pairformer")

SKIP = object()
"""Returned by an attention hook to abort the fused path and let stock serve the call."""

ATTENTION_HOOK_DOC = """\
attention_hook(q, k, v, bias, key_mask, ctx) -> jax.Array | None | SKIP

  q, k, v   [Nk, Nk, H, D] arrays in the prologue's attention layout (bf16 for
            the carried layout).  Nk is the prologue tile multiple (>= model N).
  bias      [H, Nk, Nk] pair-bias tensor; official AF3 keeps the ending-node
            bias untransposed, so this matches the stock `nonbatched_bias`.
  key_mask  [Nk, Nk] bool, key_mask[b, s] = pair_mask[s, b] (the stock
            `swapaxes(pair_mask, -1, -2)` key mask).  Padded keys are False.
  ctx       mapping with:
              op, stack, scope, module, direction, transpose,
              shape (model [N, N, C]), dtype, num_head, head_dim,
              padded_to (Nk), config (tile cfg incl. config["pv"]),
              params (the kernel parameter dict), pv_precision, cc,
              interpret, phase, mode,
              default: callable() -> [Nk, Nk, H, D] the untouched Pallas core.

  return    [Nk, Nk, H, D] or [Nk, Nk, H*D] -> attention output (the fused
            epilogue still runs); None -> call ctx["default"](); SKIP -> abort
            the fused path, the stock GridSelfAttention serves this call.
            A 5-positional-argument hook (without ctx) is also accepted.

The hook is composable: it may call ctx["default"]() for the baseline and add
its own quantization around it, or replace the core entirely.  Hooks only run
when the kernels serve the call (or when the caller explicitly sets
cc='8.0' + interpret=True for a CPU parity check).
"""

BLOCK_HOOK_DOC = """\
block_hook(module, act, pair_mask, kp, cfg, ctx) -> None | (output, route)

Installed by install(..., block_hook=fn) / set_block_hook(fn).  It runs inside
GridSelfAttention.__call__ immediately before the regular fused prologue, and
only when the carried kernels serve the call (cc/interpret/served checks have
already passed).  It is the early interception point for quantization:

  module     the GridSelfAttention instance (config, global_config, transpose,
             module_name)
  act        the model pair activation [N, N, C] (bf16)
  pair_mask  the model pair mask [N, N] (un-swapped, as passed to the module)
  kp         the kernel-layout parameter dict (wq_t/wk_t/wv2/wb16/wg_t/wo,
             ln_scale/ln_offset, H, D), already converted by the adapter
  cfg        the resolved attention tile config (S.attn_cfg(N, cc=...); includes
             cfg['pv'] == pv_precision)
  ctx        mapping with at least:
               stack (trunk_pairformer | msa_stack |
                      template_embedding_iteration | confidence_pairformer),
               direction (starting | ending), cc, interpret,
               scope, module (leaf name), shape [N,N,C], dtype,
               pv_precision, padded_to, config, params (== kp),
               haiku_params (raw stock-layout weights:
                 act_norm.scale/offset, q/k/v/pair_bias/gating_query/output_projection),
               phase (trace | runtime), mode

  return     None -> continue with the normal Flash route (the attention hook,
                    if any, is then used);
             (output, route) -> FULL replacement: `output` is returned as the
                    GridSelfAttention output (normally [N,N,C], same dtype as
                    act) and `route` is recorded verbatim in the dispatch
                    report.  The adapter does not run the prologue, attention,
                    or epilogue in this case.

The raw `haiku_params` let a quant block bypass the bf16 Q/K prologue and write
INT8 Q/K directly from the LayerNorm tile.  The block hook is not called when
stock serves the call; that is recorded as a stock route with its reason.
"""

_LOCK = threading.RLock()
_STATE = dict(
    mode="off",
    modules=None,
    orig_tm=None,
    orig_ga=None,
    patched_tm=None,
    patched_ga=None,
    patched_module=None,
    attention_hook=None,
    block_hook=None,
    pv_precision=None,
    cc=None,
    interpret=False,
)

_REC = None  # assigned below


class KernelsUnavailable(RuntimeError):
  """The vendored kernels could not be imported (the adapter falls back to stock)."""


class _HookSkip(RuntimeError):
  """Internal: an attention hook returned SKIP."""


_KSTATE = dict(loaded=False, A=None, K=None, S=None, error=None)
_TABLE_CACHE = dict(key=None, value=None, error=None)


def _normalize_mode(mode) -> str:
  m = str(mode or "both").strip().lower()
  m = _MODE_ALIASES.get(m, m)
  if m not in MODES:
    raise ValueError(f"AF3 flash_pairformer mode must be one of {MODES}, got {mode!r}")
  return m


def _dtype_name(dtype) -> str:
  n = getattr(dtype, "name", None)
  if n:
    return str(n)
  n = getattr(getattr(dtype, "dtype", None), "name", None)
  return str(n) if n else str(dtype)


def _phase(value) -> str:
  try:
    if isinstance(value, jax.core.Tracer):
      return "trace"
    if isinstance(value, jax.Array):
      return "runtime"
  except Exception:  # pragma: no cover - very old jax
    pass
  return "trace"


def _reason(exc: BaseException) -> str:
  kind = getattr(exc, "kind", None)
  detail = getattr(exc, "detail", None)
  if kind or detail:
    return ":".join(str(x) for x in (kind, detail) if x)
  return f"{type(exc).__name__}:{exc}"


def _is_refusal(exc: BaseException) -> bool:
  return type(exc).__name__ == "Refusal" or (hasattr(exc, "kind") and hasattr(exc, "detail"))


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


class _Recorder:
  """Trace-site and runtime-execution dispatch records (kept distinct)."""

  def __init__(self):
    self._lock = threading.RLock()
    self.trace = collections.OrderedDict()
    self.runtime = collections.OrderedDict()
    self.enabled = True
    self.emit_runtime = False

  def clear(self):
    with self._lock:
      self.trace.clear()
      self.runtime.clear()

  @staticmethod
  def _key(rec):
    return (rec.get("stack"), rec.get("scope"), rec.get("module"), rec.get("op"),
            rec.get("direction"), tuple(rec.get("shape") or ()), rec.get("dtype"),
            rec.get("route"), rec.get("reason"), rec.get("cc"),
            rec.get("pv_precision"), bool(rec.get("interpret")), rec.get("kernels"))

  def _add(self, rec: dict, phase: str):
    rec = dict(rec)
    rec["phase"] = phase
    rec["record_kind"] = "trace_site" if phase == "trace" else "runtime_execution"
    key = self._key(rec)
    bucket = self.trace if phase == "trace" else self.runtime
    with self._lock:
      entry = bucket.get(key)
      if entry is None:
        entry = dict(rec)
        entry["count"] = 1
        bucket[key] = entry
      else:
        entry["count"] = int(entry.get("count", 0)) + 1

  def _emit_runtime(self, rec: dict):
    token = jnp.asarray(0, dtype=jnp.int32)

    def _cb(*_):
      self._add(rec, "runtime")

    jax.debug.callback(_cb, token)

  def record(self, rec: dict, act=None):
    if not self.enabled:
      return
    phase = _phase(act)
    self._add(rec, phase)
    if phase == "trace" and self.emit_runtime:
      try:
        self._emit_runtime(rec)
      except Exception:  # pragma: no cover - host callbacks are optional
        log.debug("runtime dispatch callback could not be traced", exc_info=True)


_REC = _Recorder()


def _summary(trace, runtime):
  groups = collections.OrderedDict()

  def put(rec, phase):
    shape = tuple(int(s) for s in (rec.get("shape") or ()))
    key = (rec.get("stack"), rec.get("op"), rec.get("direction"), rec.get("route"),
           shape, rec.get("dtype"), rec.get("cc"), rec.get("pv_precision"),
           bool(rec.get("interpret")))
    group = groups.get(key)
    if group is None:
      group = dict(stack=rec.get("stack"), op=rec.get("op"), direction=rec.get("direction"),
                   route=rec.get("route"), shape=list(shape), dtype=rec.get("dtype"),
                   cc=rec.get("cc"), pv_precision=rec.get("pv_precision"),
                   interpret=bool(rec.get("interpret")), trace_count=0, runtime_count=0,
                   served=False, reason=None)
      groups[key] = group
    group[phase + "_count"] += int(rec.get("count", 0))
    if rec.get("served"):
      group["served"] = True
    if group["reason"] is None and rec.get("reason"):
      group["reason"] = rec.get("reason")

  for rec in trace:
    put(rec, "trace")
  for rec in runtime:
    put(rec, "runtime")
  return list(groups.values())


def _load_kernels():
  """Import the vendored kernels once (lazy: never reached by off/import)."""
  with _LOCK:
    if _KSTATE["loaded"]:
      if _KSTATE["error"] is not None:
        raise _KSTATE["error"]
      return _KSTATE["A"], _KSTATE["K"], _KSTATE["S"]
    try:
      from .kernels import triattn_pallas as A  # noqa: WPS433
      from .kernels import trimul_pallas as K  # noqa: WPS433
      from .kernels import fpf_pallas_serve as S  # noqa: WPS433
    except Exception as exc:  # noqa: BLE001
      err = KernelsUnavailable(f"flash_pairformer.kernels is not importable: {exc}")
      _KSTATE.update(loaded=True, error=err)
      raise err from exc
    _KSTATE.update(loaded=True, A=A, K=K, S=S, error=None)
    return A, K, S


def _tables(S):
  """(cc, table, own, cc_source); explicit cc wins, otherwise the device's."""
  cc_req = _STATE["cc"]
  key = (cc_req,)
  if _TABLE_CACHE["key"] == key:
    if _TABLE_CACHE["error"] is not None:
      raise _TABLE_CACHE["error"]
    return _TABLE_CACHE["value"]
  cc = cc_req
  if cc is None:
    cc = S.compute_capability() if hasattr(S, "compute_capability") else ""
  try:
    cc2, table, own = S.tables_for(cc)
  except Exception as exc:  # noqa: BLE001
    _TABLE_CACHE.update(key=key, value=None, error=exc)
    raise
  value = (cc2, table, own, "explicit" if cc_req is not None else "device")
  _TABLE_CACHE.update(key=key, value=value, error=None)
  return value


def _tiles_label(S, cc, own):
  try:
    return S.tiles_label(cc, own)
  except Exception:  # noqa: BLE001
    return f"own:{cc}" if own else f"cc:{cc}"


def _validate_pv(pv_precision):
  if pv_precision is None:
    return None
  pv = str(pv_precision).strip().lower()
  if pv == "bf16split":
    pv = "bf16_split"
  if pv not in _PV_KNOWN:
    raise ValueError(f"pv_precision must be one of {_PV_KNOWN} (or None), got {pv_precision!r}")
  return pv


def _resolve_pv(A, requested, table_pv):
  if requested is not None:
    allowed = getattr(A, "PV_PRECISIONS", _PV_KNOWN)
    if requested not in allowed:
      raise ValueError(f"the delivered kernels do not list pv_precision={requested!r} ({allowed})")
    return requested, "explicit"
  if table_pv:
    return str(table_pv), "table"
  default = getattr(A, "DEFAULT_PV_PRECISION", None)
  if not default:
    default = (getattr(A, "DEFAULT_ATTN_CFG", {}) or {}).get("pv")
  if default:
    return str(default), "kernel_default"
  return "bf16_split", "adapter_default"


def _classify_stack(name):
  """Map an enclosing module path to one of the four AF3 pair stacks.

  The top-level path component is usually ``evoformer`` (the enclosing model
  block), not the stack, so classify by the canonical stack component inside
  the path.  Names come from evoformer.py (``trunk_pairformer``, ``msa_stack``),
  template_modules.py (``template_embedding_iteration``) and
  confidence_head.py (``confidence_pairformer``).
  """
  parts = [p for p in str(name or "").split("/") if p]
  for part in reversed(parts):
    if part in _STACK_NAMES:
      return part
  low = str(name or "").lower()
  for token, stack in (("confidence", "confidence_pairformer"),
                       ("template", "template_embedding_iteration"),
                       ("msa", "msa_stack"),
                       ("trunk", "trunk_pairformer")):
    if token in low:
      return stack
  return "unknown"


def _scope(mod):
  """(scope, stack, parent_class): enclosing AF3 module with an explicit stack.

  ``stack`` is always one of ``trunk_pairformer`` / ``msa_stack`` /
  ``template_embedding_iteration`` / ``confidence_pairformer`` (or ``unknown``
  outside those stacks).  ``scope`` is the nearest enclosing module path (for a
  layer stack this is e.g. ``evoformer/trunk_pairformer/__layer_stack_no_per_layer``).
  """
  own_name = getattr(mod, "module_name", None) or getattr(mod, "name", None)
  candidates = []
  try:
    frame = sys._getframe(1)
  except Exception:  # pragma: no cover
    frame = None
  while frame is not None:
    candidate = frame.f_locals.get("self")
    if isinstance(candidate, hk.Module) and candidate is not mod:
      name = getattr(candidate, "module_name", None) or getattr(candidate, "name", None)
      if name and name != own_name:
        candidates.append((name, type(candidate).__name__))
    frame = frame.f_back
  for name, cls in candidates:
    stack = _classify_stack(name)
    if stack != "unknown":
      return name, stack, cls
  if candidates:
    name, cls = candidates[0]
    return name, _classify_stack(name), cls
  return own_name or "", _classify_stack(own_name or ""), None


def _base_record(mod, op, direction, act, **extra):
  scope, stack, parent = _scope(mod)
  cc = _STATE["cc"]
  rec = dict(
      op=op,
      direction=direction,
      module=getattr(mod, "module_name", None),
      scope=scope,
      stack=stack,
      parent=parent,
      shape=[int(s) for s in act.shape],
      dtype=_dtype_name(act.dtype),
      cc=cc,
      cc_source="explicit" if cc is not None else "device_or_default",
      pv_precision=_STATE["pv_precision"],
      interpret=bool(_STATE["interpret"]),
      served=False,
      predicate="skipped",
      route=None,
      reason=None,
      kernels=None,
  )
  rec.update(extra)
  return rec


def _stock_call(stock_cls, mod, args, rec, reason, route="stock", **extra):
  out_rec = dict(rec)
  out_rec.update(extra)
  out_rec.update(route=route, reason=reason, served=False, predicate="refused", kernels=None)
  _REC.record(out_rec, args[0])
  if stock_cls is None:
    raise RuntimeError("the stock AF3 class is missing; cannot fall back")
  return stock_cls.__call__(mod, *args)


def _ln_params(name, c):
  with hk.name_scope(name):
    scale = hk.get_parameter("scale", (c,), jnp.float32, init=jnp.ones)
    offset = hk.get_parameter("offset", (c,), jnp.float32, init=jnp.zeros)
  return scale, offset


def _trimul_params(mod, act):
  from alphafold3.model.components import haiku_modules as hm  # noqa: WPS433
  c = int(act.shape[-1])
  w_proj, _ = hm.haiku_linear_get_params(act, num_output=2 * c, name="projection")
  w_gate, _ = hm.haiku_linear_get_params(
      act, num_output=2 * c, initializer=mod.global_config.final_init, name="gate")
  s_in, o_in = _ln_params("left_norm_input", c)
  s_c, o_c = _ln_params("center_norm", c)
  w_out, _ = hm.haiku_linear_get_params(
      act, num_output=c, initializer=mod.global_config.final_init, name="output_projection")
  w_gl, _ = hm.haiku_linear_get_params(
      act, num_output=c, initializer=mod.global_config.final_init, name="gating_linear")
  return dict(ln_in_scale=s_in, ln_in_offset=o_in, w_proj=w_proj, w_gate=w_gate,
              ln_c_scale=s_c, ln_c_offset=o_c, w_out=w_out, w_gl=w_gl)


def _attn_params(mod, act, A, S):
  from alphafold3.model.components import haiku_modules as hm  # noqa: WPS433
  c = int(act.shape[-1])
  h = int(mod.config.num_head)
  d = int(S.head_dim(c, h)) if hasattr(S, "head_dim") else max(c // h, 16)
  hd = h * d
  dt = act.dtype

  def w(name, num_output, *, in_dim=None, initializer="linear", transpose_weights=False):
    # The shape must match the layer's real input, not the module input: the
    # output projection reads the [H*D] attention output, not the [C] act.
    dummy = jax.ShapeDtypeStruct((int(in_dim if in_dim is not None else c),), dt)
    return hm.haiku_linear_get_params(
        dummy, num_output=num_output, initializer=initializer,
        transpose_weights=transpose_weights, name=name)[0]

  s, o = _ln_params("act_norm", c)
  wq = w("q_projection", (h, d), transpose_weights=True)
  wk = w("k_projection", (h, d), transpose_weights=True)
  wv = w("v_projection", (h, d))
  wb = w("pair_bias_projection", h)
  wg = w("gating_query", hd, initializer="zeros", transpose_weights=True)
  wo = w("output_projection", c, in_dim=hd, initializer=mod.global_config.final_init)
  hp = {
      "act_norm": {"scale": s, "offset": o},
      "pair_bias_projection": {"weights": wb},
      "q_projection": {"weights": wq},
      "k_projection": {"weights": wk},
      "v_projection": {"weights": wv},
      "gating_query": {"weights": wg},
      "output_projection": {"weights": wo},
  }
  kp = A.attn_params_from_haiku(hp)
  try:
    bias_zero = bool(jnp.all(wb == 0))
  except Exception:  # pragma: no cover
    bias_zero = None
  return kp, bias_zero, hp


def _block_ctx(mod, rec_ctx, act, kp, hp, cfg, cc, pv_precision):
  ctx = dict(rec_ctx)
  ctx.update(
      stack=rec_ctx.get("stack"),
      direction=rec_ctx.get("direction"),
      cc=cc,
      interpret=bool(_STATE["interpret"]),
      scope=rec_ctx.get("scope"),
      module=rec_ctx.get("module"),
      module_obj=mod,
      shape=[int(s) for s in act.shape],
      dtype=_dtype_name(act.dtype),
      pv_precision=pv_precision,
      config=dict(cfg),
      params=kp,
      haiku_params=hp,
      phase="trace" if _phase(act) == "trace" else "runtime",
      mode=_STATE["mode"],
  )
  return ctx


def _module_tail(act, pair_mask, cfg):
  """Pad the prologue/epilogue tile (same rule as the delivered fused function)."""
  t1, t2 = int(cfg["t1"]), int(cfg["t2"])
  multiple = t1 * t2 // math.gcd(t1, t2)
  n = int(act.shape[0])
  nk = ((n + multiple - 1) // multiple) * multiple
  if nk == n:
    return act, pair_mask, n, n
  pad = nk - n
  return (jnp.pad(act, ((0, pad), (0, pad), (0, 0))),
          jnp.pad(pair_mask, ((0, pad), (0, pad))), nk, n)


def _hook_arity(hook):
  try:
    params = list(inspect.signature(hook).parameters.values())
  except (TypeError, ValueError):  # pragma: no cover
    return 6
  positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
  varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
  return 6 if varargs or len(positional) >= 6 else 5


def _call_hook(hook, q, k, v, bias, key_mask, ctx):
  if _hook_arity(hook) == 5:
    return hook(q, k, v, bias, key_mask)
  return hook(q, k, v, bias, key_mask, ctx)


def _coerce_attn_out(out, n, h, d):
  arr = jnp.asarray(out)
  if arr.shape == (n, n, h, d):
    return arr
  if arr.shape == (n, n, h * d):
    return arr.reshape(n, n, h, d)
  raise ValueError(
      f"attention hook returned {arr.shape}; expected {(n, n, h, d)} or {(n, n, h * d)}")


def _fused_trimul(mod, act, mask, equation):
  A, K, S = _load_kernels()
  cc, _table, own, cc_source = _tables(S)
  meta = dict(cc=cc, cc_source=cc_source, tile_table=_tiles_label(S, cc, own),
              interpret=bool(_STATE["interpret"]), pv_precision=None, pv_source=None,
              block_hook=None,
              served=False, predicate="refused")
  refusal = S.served_reason("trimul", act.shape, act.dtype, mask.shape, cc=cc, pad=True)
  if refusal is not None:
    return None, f"refused:{refusal}", meta
  cfg = S.trimul_cfg(int(act.shape[0]), cc=cc, dtype=act.dtype)
  params = _trimul_params(mod, act)
  out = K.triangle_multiplication_fused(
      act, mask, params, equation=equation, cfg=cfg, interpret=bool(_STATE["interpret"]))
  meta.update(served=True, predicate="ok")
  return out, None, meta


def _attn_with_hook(act, pair_mask, kp, *, cfg, cc, transpose, ending_bias_transposed,
                    hook, pv_precision, rec_ctx):
  A, _K, S = _load_kernels()
  h, d = int(kp["H"]), int(kp["D"])
  act_p, mask_p, nk, nreal = _module_tail(act, pair_mask, cfg)
  q, k, v, braw = A.attn_prologue(
      act_p, kp["ln_scale"], kp["ln_offset"], kp["wq_t"], kp["wk_t"], kp["wv2"],
      kp["wb16"], transpose=transpose, t=cfg["t1"], num_warps=cfg["w1"],
      interpret=bool(_STATE["interpret"]))
  bias = jnp.transpose(braw[:, :, :h], (2, 0, 1))
  if transpose and ending_bias_transposed:
    bias = jnp.swapaxes(bias, -1, -2)
  key_mask = jnp.swapaxes(mask_p, -1, -2) > 0
  q4 = q.reshape(nk, nk, h, d)
  k4 = k.reshape(nk, nk, h, d)
  v4 = v.reshape(nk, nk, h, d)

  def default():
    return A.flash_attention_bshd(
        q4, k4, v4, bias[None], key_mask, bq=cfg["bq"], bk=cfg["bk"],
        num_warps=cfg["wa"], num_stages=cfg["sa"],
        out_dtype=(getattr(A, "F32", jnp.float32) if cfg.get("f32_o") else None),
        interpret=bool(_STATE["interpret"]), pv_precision=pv_precision, real_key_len=nreal)

  ctx = dict(rec_ctx)
  ctx.update(
      shape=[int(s) for s in act.shape], dtype=_dtype_name(act.dtype),
      num_head=h, head_dim=d, padded_to=nk, config=dict(cfg), params=kp,
      pv_precision=pv_precision, cc=cc, interpret=bool(_STATE["interpret"]),
      phase="trace" if _phase(act) == "trace" else "runtime",
      transpose=bool(transpose), direction="ending" if transpose else "starting",
      default=default)
  result = _call_hook(hook, q4, k4, v4, bias, key_mask, ctx)
  if result is SKIP:
    raise _HookSkip("attention hook returned SKIP")
  used_hook = result is not None
  out = default() if not used_hook else _coerce_attn_out(result, nk, h, d)
  out = out.reshape(nk, nk, h * d)
  out = A.attn_epilogue(
      out, act_p, kp["ln_scale"], kp["ln_offset"], kp["wg_t"], kp["wo"],
      transpose=transpose, t=cfg["t2"], num_warps=cfg["w2"],
      interpret=bool(_STATE["interpret"]))
  if nk != nreal:
    out = out[:nreal, :nreal]
  return out, ("hook" if used_hook else "hook_default")


def _fused_triattn(mod, act, pair_mask, hook, rec_ctx):
  A, _K, S = _load_kernels()
  cc, _table, own, cc_source = _tables(S)
  h = int(mod.config.num_head)
  c = int(act.shape[-1])
  d = int(S.head_dim(c, h)) if hasattr(S, "head_dim") else max(c // h, 16)
  cfg = S.attn_cfg(int(act.shape[0]), cc=cc, dtype=act.dtype)
  pv_precision, pv_source = _resolve_pv(A, _STATE["pv_precision"], cfg.get("pv"))
  cfg["pv"] = pv_precision
  ending_bias_transposed = bool(getattr(mod.global_config, "of3_weights", False))
  meta = dict(cc=cc, cc_source=cc_source, tile_table=_tiles_label(S, cc, own),
              interpret=bool(_STATE["interpret"]), pv_precision=pv_precision,
              pv_source=pv_source, num_head=h, head_dim=d,
              ending_bias_transposed=ending_bias_transposed,
              served=False, predicate="refused")
  refusal = S.served_reason(
      "triattn", act.shape, act.dtype, pair_mask.shape, num_head=h, cc=cc, pad=True)
  if refusal is not None:
    return None, f"refused:{refusal}", meta
  kp, bias_zero, hp = _attn_params(mod, act, A, S)
  meta["bias_weights"] = "zero" if bias_zero else "nonzero" if bias_zero is not None else "unknown"
  transpose = bool(getattr(mod, "transpose", False))
  block_hook = _STATE["block_hook"]
  if block_hook is not None:
    block_ctx = _block_ctx(mod, rec_ctx, act, kp, hp, cfg, cc, pv_precision)
    replacement = block_hook(mod, act, pair_mask, kp, cfg, block_ctx)
    if replacement is not None:
      if not isinstance(replacement, (tuple, list)) or len(replacement) != 2:
        raise TypeError("block_hook must return None or (output, route)")
      output, route = replacement
      meta["route"] = str(route) if route is not None else "block_hook"
      meta.update(served=True, predicate="ok", block_hook="replaced")
      return output, None, meta
    meta["block_hook"] = "passed"
  else:
    meta["block_hook"] = None
  if hook is not None:
    out, route = _attn_with_hook(
        act, pair_mask, kp, cfg=cfg, cc=cc, transpose=transpose,
        ending_bias_transposed=ending_bias_transposed, hook=hook,
        pv_precision=pv_precision, rec_ctx=rec_ctx)
    meta["route"] = f"fused:{route}"
  else:
    out = A.grid_self_attention_fused(
        act, pair_mask, kp, transpose=transpose,
        ending_bias_transposed=ending_bias_transposed, cfg=cfg,
        interpret=bool(_STATE["interpret"]))
    meta["route"] = "fused"
  meta.update(served=True, predicate="ok")
  return out, None, meta


def make_classes(stock_tm, stock_ga):
  """Build the two patched classes on top of the given (stock) AF3 classes."""
  class FlashTriangleMultiplication(stock_tm):
    """TriangleMultiplication over the fused prologue / cuBLAS / epilogue."""

    def __call__(self, act, mask):
      eq = getattr(self.config, "equation", None)
      rec = _base_record(
          self, "trimul", _EQUATIONS.get(eq, str(eq)), act,
          use_glu_kernel=bool(getattr(self.config, "use_glu_kernel", True)),
          bias_weights=None)
      if eq not in _EQUATIONS:
        return _stock_call(stock_tm, self, (act, mask), rec,
                           f"unsupported_equation:{eq!r}")
      if _dtype_name(act.dtype) != "bfloat16":
        return _stock_call(stock_tm, self, (act, mask), rec,
                           f"dtype_not_bf16:{_dtype_name(act.dtype)}")
      try:
        out, reason, meta = _fused_trimul(self, act, mask, eq)
      except KernelsUnavailable as exc:
        return _stock_call(stock_tm, self, (act, mask), rec,
                           f"kernels_unavailable:{exc}")
      except Exception as exc:  # noqa: BLE001
        if _is_refusal(exc) or isinstance(exc, (AssertionError, NotImplementedError)):
          return _stock_call(stock_tm, self, (act, mask), rec, _reason(exc))
        raise
      if out is None:
        return _stock_call(stock_tm, self, (act, mask), rec, reason, **meta)
      out_rec = dict(rec)
      out_rec.update(meta)
      out_rec.update(route="fused", served=True, predicate="ok", reason=None,
                     kernels="trimul")
      _REC.record(out_rec, act)
      return out

  class FlashGridSelfAttention(stock_ga):
    """GridSelfAttention over the fused prologue / Pallas flash core / epilogue."""

    def __call__(self, act, pair_mask):
      h = int(self.config.num_head)
      direction = "ending" if bool(getattr(self, "transpose", False)) else "starting"
      rec = _base_record(self, "triattn", direction, act, num_head=h)
      if _dtype_name(act.dtype) != "bfloat16":
        return _stock_call(stock_ga, self, (act, pair_mask), rec,
                           f"dtype_not_bf16:{_dtype_name(act.dtype)}")
      if int(act.shape[-1]) % h != 0:
        return _stock_call(stock_ga, self, (act, pair_mask), rec,
                           f"channels_not_divisible_by_heads:{act.shape[-1]}%{h}")
      hook = _STATE["attention_hook"]
      try:
        out, reason, meta = _fused_triattn(self, act, pair_mask, hook, rec)
      except _HookSkip:
        return _stock_call(stock_ga, self, (act, pair_mask), rec,
                           "attention_hook_skip", route="stock:hook_skip")
      except KernelsUnavailable as exc:
        return _stock_call(stock_ga, self, (act, pair_mask), rec,
                           f"kernels_unavailable:{exc}")
      except Exception as exc:  # noqa: BLE001
        if _is_refusal(exc) or isinstance(exc, (AssertionError, NotImplementedError)):
          return _stock_call(stock_ga, self, (act, pair_mask), rec, _reason(exc))
        raise
      if out is None:
        return _stock_call(stock_ga, self, (act, pair_mask), rec, reason, **meta)
      route = meta.get("route", "fused")
      out_rec = dict(rec)
      out_rec.update(meta)
      out_rec.update(route=route, served=True, predicate="ok", reason=None,
                     kernels="triattn")
      _REC.record(out_rec, act)
      return out

  return FlashTriangleMultiplication, FlashGridSelfAttention


def set_attention_hook(hook):
  """Install (or clear, with None) the composable GridSelfAttention hook."""
  if hook is not None and not callable(hook):
    raise TypeError("attention hook must be callable or None")
  with _LOCK:
    _STATE["attention_hook"] = hook
  return hook


def get_attention_hook():
  return _STATE["attention_hook"]


def set_block_hook(hook):
  """Install (or clear, with None) the early GridSelfAttention block hook."""
  if hook is not None and not callable(hook):
    raise TypeError("block hook must be callable or None")
  with _LOCK:
    _STATE["block_hook"] = hook
  return hook


def get_block_hook():
  return _STATE["block_hook"]


def _restore_locked():
  modules = _STATE["modules"]
  if modules is None:
    return
  patched_tm = _STATE["patched_tm"]
  patched_ga = _STATE["patched_ga"]
  if patched_tm is not None and getattr(modules, "TriangleMultiplication", None) is patched_tm:
    modules.TriangleMultiplication = _STATE["orig_tm"]
  if patched_ga is not None and getattr(modules, "GridSelfAttention", None) is patched_ga:
    modules.GridSelfAttention = _STATE["orig_ga"]
  _STATE["patched_tm"] = None
  _STATE["patched_ga"] = None


def _install_locked(mode, modules):
  if modules is None:
    import alphafold3.model.network.modules as modules  # noqa: WPS433
  if _STATE["modules"] is not None and _STATE["modules"] is not modules:
    _restore_locked()
    _STATE.update(modules=None, orig_tm=None, orig_ga=None)
  if _STATE["modules"] is None:
    _STATE["modules"] = modules
    _STATE["orig_tm"] = getattr(modules, "TriangleMultiplication", None)
    _STATE["orig_ga"] = getattr(modules, "GridSelfAttention", None)
  stock_tm, stock_ga = _STATE["orig_tm"], _STATE["orig_ga"]
  if stock_tm is None or stock_ga is None:
    raise RuntimeError("alphafold3.model.network.modules lacks TriangleMultiplication/GridSelfAttention")
  _restore_locked()
  if mode == "off":
    _STATE["mode"] = "off"
    _STATE["patched_module"] = getattr(modules, "__name__", None)
    return
  flash_tm, flash_ga = make_classes(stock_tm, stock_ga)
  if mode in ("trimul", "both"):
    modules.TriangleMultiplication = flash_tm
    _STATE["patched_tm"] = flash_tm
  if mode in ("triattn", "both"):
    modules.GridSelfAttention = flash_ga
    _STATE["patched_ga"] = flash_ga
  _STATE["mode"] = mode
  _STATE["patched_module"] = getattr(modules, "__name__", None)


def install(mode="both", modules=None, *, attention_hook=None, block_hook=None,
            pv_precision=None, cc=None, interpret=False, runtime_records=False,
            reset_report=True):
  """Bind the requested kernels on ``alphafold3.model.network.modules``.

  mode: off | triattn | trimul | both (``triatt`` accepted as an alias).
  pv_precision: None = the delivered kernel/table default (``bf16_split``);
                "bf16" | "fp16" | "bf16_split" override.
  cc: None = the device capability; "8.0" is the A100 qualification row.  When
      ``interpret=True`` and cc is None, cc becomes "8.0" (explicit CPU parity).
  interpret: run the Pallas programs in JAX interpreter mode; never implied.
  attention_hook: optional GridSelfAttention interception callback
                  (see ATTENTION_HOOK_DOC); None leaves the current hook alone.
  block_hook: optional early GridSelfAttention callback (see BLOCK_HOOK_DOC);
              None leaves the current hook alone.  It runs immediately before
              the fused prologue and may return (output, route) to replace the
              whole block (the quantization path that bypasses bf16 Q/K).
  runtime_records: also emit one record per actual execution (jax.debug.callback).
  """
  mode = _normalize_mode(mode)
  pv_precision = _validate_pv(pv_precision)
  if interpret and cc is None:
    cc = "8.0"
  with _LOCK:
    _STATE.update(pv_precision=pv_precision, cc=None if cc is None else str(cc),
                  interpret=bool(interpret))
    _REC.emit_runtime = bool(runtime_records)
    if attention_hook is not None:
      set_attention_hook(attention_hook)
    if block_hook is not None:
      set_block_hook(block_hook)
    if reset_report:
      _REC.clear()
    if mode == "off" and modules is None and _STATE["modules"] is None:
      _STATE["mode"] = "off"
      return "off"
    _install_locked(mode, modules)
  return mode


def uninstall():
  """Restore the exact stock classes captured at first install (identity checked)."""
  with _LOCK:
    _restore_locked()
    _STATE.update(mode="off", attention_hook=None, block_hook=None)
  return "off"


def install_from_env(modules=None):
  """Explicit opt-in to the upstream-style env switches (not run at import)."""
  mode = os.environ.get("AF3_FLASHPAIRFORMER", "off")
  pv = os.environ.get("AF3_FLASHPAIRFORMER_PV") or None
  cc = os.environ.get("AF3_FLASHPAIRFORMER_CC") or None
  interp = os.environ.get("AF3_FLASHPAIRFORMER_INTERPRET", "0").strip().lower() in (
      "1", "true", "on", "yes")
  return install(mode, modules=modules, pv_precision=pv, cc=cc, interpret=interp)


def status(probe=False):
  """Adapter state.  ``probe=False`` never imports the kernels or asks for a device."""
  st = dict(
      mode=_STATE["mode"],
      installed=_STATE["mode"] != "off",
      patched_module=_STATE["patched_module"],
      attention_hook=(getattr(_STATE["attention_hook"], "__qualname__", None)
                      or getattr(_STATE["attention_hook"], "__name__", None)),
      block_hook=(getattr(_STATE["block_hook"], "__qualname__", None)
                  or getattr(_STATE["block_hook"], "__name__", None)),
      pv_precision=_STATE["pv_precision"],
      pv_precision_effective=(_STATE["pv_precision"] or "kernel/table default (bf16_split)"),
      cc=_STATE["cc"],
      cc_source="explicit" if _STATE["cc"] is not None else "device_or_default",
      interpret=bool(_STATE["interpret"]),
      runtime_records=bool(_REC.emit_runtime),
      record_counts=dict(trace=len(_REC.trace), runtime=len(_REC.runtime)),
      kernels="not_loaded",
      probe="not_requested",
      hook_doc=ATTENTION_HOOK_DOC,
      block_hook_doc=BLOCK_HOOK_DOC,
  )
  if not probe:
    return st
  if _STATE["mode"] == "off":
    st["probe"] = "skipped:off (no kernel import or device enumeration)"
    return st
  try:
    _A, _K, S = _load_kernels()
    st["kernels"] = "loaded"
    cc, _table, own, cc_source = _tables(S)
    st.update(cc=cc, cc_source=cc_source, tile_table=_tiles_label(S, cc, own),
              tile_table_source=getattr(S, "TILE_TABLES_SOURCE", {}).get(cc))
    st["probe"] = "ok"
  except Exception as exc:  # noqa: BLE001
    st.update(kernels="unavailable", error=_reason(exc), probe="failed")
  return st


def dispatch_report():
  """JSON-ready dispatch records (trace sites and runtime executions are distinct)."""
  with _REC._lock:  # pylint: disable=protected-access
    trace = [dict(r) for r in _REC.trace.values()]
    runtime = [dict(r) for r in _REC.runtime.values()]
  return _jsonable({
      "schema": "flash_pairformer.af3.dispatch/v1",
      "mode": _STATE["mode"],
      "status": status(probe=False),
      "qualification": {
          "path": "replay-equivalent: S.attn_cfg/S.trimul_cfg(cc) + cfg['pv'] + interpret",
          "cc": _STATE["cc"],
          "cc_source": "explicit" if _STATE["cc"] is not None else "device_or_default",
          "pv_precision": _STATE["pv_precision"] or "kernel/table default (bf16_split)",
          "interpret": bool(_STATE["interpret"]),
      },
      "trace": trace,
      "runtime": runtime,
      "summary": _summary(trace, runtime),
      "hook_doc": ATTENTION_HOOK_DOC,
      "block_hook_doc": BLOCK_HOOK_DOC,
  })


def served_report():
  """(kernel/op, route, shape, dtype) -> traced count (upstream-compatible shape)."""
  out = {}
  with _REC._lock:  # pylint: disable=protected-access
    records = list(_REC.trace.values())
  for rec in records:
    key = (rec.get("kernels") or rec.get("op"), rec.get("route"),
           tuple(rec.get("shape") or ()), rec.get("dtype"))
    out[key] = out.get(key, 0) + int(rec.get("count", 0))
  return out


def reset_report():
  _REC.clear()
