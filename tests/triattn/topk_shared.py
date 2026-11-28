"""Shared, read-only core for the five top-k triangle-attention experiments.

Owner: worker 2 (experiment 2).  Other workers may import this module but must
not edit it.  No baseline file (``verify.py``, ``accuracy_gate.py``, ``data/``)
is modified.  Every consumer reuses the frozen FP64 reference semantics of
``verify.py`` (stable FP64 softmax over the *full* valid-key set, original
``scale`` / ``bias`` / ``mask``) and the frozen ``accuracy_baseline.json``.

Conventions (identical to the five-hypothesis plan and ACCURACY_GATE.md)
-----------------------------------------------------------------------
* A *row* is a fixed ``(i, j, h)`` triple: ``i`` = stored event index, ``j`` =
  query position along the token axis, ``h`` = head.
* ``p`` is the FP64 stable softmax over the valid keys of row ``(i,h)``.
* ``S_K`` = the top-``K`` valid keys of a row by probability, ties broken by the
  **smaller global key index**.  ``K`` is clamped to the valid-key count.
* ``U = sum_{k in S_K} p_k V_k`` (support-set PV).
* ``eps = 1 - sum_{k in S_K} p_k`` (dropped mass; ``eps = 1`` when K = 0 keys).
* ``mean(V)`` is the mean of ``V`` over the valid keys of ``(i,h)``, shared
  across all queries ``j`` of that ``(i,h)``.  For an all-masked ``i`` it is the
  mean over the **entire** key axis (the gate's all-masked contract).
* Quality statistics exclude padding query positions and all-masked ``i``.
  Output replay keeps every query position, keeps padding, and uses the
  broadcast ``mean(V)`` (whole key axis) for all-masked ``i``.

Public API
----------
Constants
  ``PROJECT_ROOT``, ``FROZEN_CAPTURE_ROOT``, ``FROZEN_ACCURACY_BASELINE``
  ``QKV``, ``DIRECTIONS``, ``KS`` (main+supplementary), ``QUERY_TILE``.

Event + history loading
  ``discover_events(root=DEFAULT, names=None, directions=None)``
      -> ``(events, manifests)``; thin wrapper over ``verify.discover`` (validates
      metadata, hashes, chunking, per-i coverage).
  ``event_operands(event, local)``
      -> ``dict(query, key, value, bias, mask, scale, i, input, direction)``
      with BF16-decoded FP32 ``query/key/value`` ``[n,4,32]``, ``bias`` ``[4,n,n]``,
      boolean ``mask`` ``[n]``.  One event is loaded at a time; callers must drop
      the result before loading the next event to stay memory-bounded.
  ``history_sources(name, block, recycle, direction, root=...)``
      -> list of ``recycle_sparse_data.Source`` (lazy import) for the earlier
      recycle/block captures used by experiments 1 and 4.

Probability core (query-tiled, FP64, full valid-key softmax)
  ``valid_keys(mask)`` -> ``np.ndarray`` of global key indices.
  ``head_probabilities(query, key, bias, valid, scale, *, query_tile)``
      -> ``(p, keys)`` with ``p`` FP64 ``[n, nvalid]`` and ``keys`` the valid key
      indices.  ``bias`` is the per-head ``[n, n]`` slice.
  ``iter_head_probabilities(query, key, bias, valid, scale, *, query_tile)``
      -> generator of ``(start, p_tile, keys)`` for memory-bounded streaming.

Support-set PV, compensation and rounding
  ``support_order(p)`` -> per-row ordering of valid-key columns by descending
      ``p``, ties by smaller column (= smaller global key).
  ``valid_value_mean(value, valid)`` -> FP32/FP64 ``mean(V)`` ``[32]``; whole-axis
      mean when nothing is valid.
  ``support_outputs(p, value_valid, ks=KS, *, shared_mean=None)``
      -> ``{K: dict(U, renorm, mean_comp, eps, retained_mass)}`` FP64 ideals.
  ``tail_mean(reference, U, eps)`` -> dropped-key weighted mean of V.
  ``compensation_identity(U, reference, eps, shared_mean)`` -> residual of
      ``mean_comp - reference == eps * (shared_mean - tail_mean)``.
  ``bf16_round(x)`` -> ``x`` written to and read back from bfloat16 (FP32 out).

Errors and gate reuse
  ``row_errors(reference, candidate)`` -> ``verify.metrics`` dict (relative L2,
      max abs, nonfinite count, worst query/channel).
  ``source_hashes(events)`` -> ``{relative path: sha256}`` for npz + sidecar,
      matching the frozen baseline keys.
  ``evaluate_gate(rows, hashes, baseline_path=FROZEN)`` -> ``accuracy_gate.evaluate``
      result.  ``rows`` are dicts with the gate key columns
      ``(input, direction, source_event, i, head, comparison)`` plus metric fields.
  ``gate_row(...)`` helper to build one metric row.

Notes
-----
Importing this module imports ``verify`` (and thus JAX) but allocates nothing.
``np.argsort(-p, kind='stable')`` yields the required tie-break automatically
because columns are in ascending global key order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import accuracy_gate
import verify

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FROZEN_CAPTURE_ROOT = verify.DEFAULT_CAPTURE_ROOT
FROZEN_ACCURACY_BASELINE = verify.DEFAULT_ACCURACY_BASELINE
FROZEN_BASELINE = FROZEN_ACCURACY_BASELINE  # alias
QKV = verify.QKV
DIRECTIONS = verify.DIRECTIONS
KS = (1, 4, 8, 16, 32, 64)
MAIN_KS = (16, 64)
QUERY_TILE = 128
EPS_BINS = ((0.0, 0.01), (0.01, 0.05), (0.05, 0.1), (0.1, 0.5), (0.5, 1.0))
QUALITY_BAD_EPS = 0.5
QUALITY_BAD_EPS_SENSITIVE = 0.1
CAPTURE = accuracy_gate.CAPTURE
CANDIDATE = accuracy_gate.CANDIDATE


def discover_events(root=FROZEN_CAPTURE_ROOT, names=None, directions=None):
  """Returns ``(events, manifests)`` for the frozen replay captures.

  ``names`` defaults to every input (``theta``/``beta``/``demo``), ``directions``
  to ``starting``/``ending``.  ``root`` may be the frozen 922 MiB root or the
  original 188 GiB ``data/af3_capture``; identical events are selected.
  """
  names = tuple(verify.RUNS) if names is None else tuple(names)
  directions = tuple(verify.DIRECTIONS) if directions is None else tuple(directions)
  return verify.discover(Path(root).expanduser().resolve(), names, directions)


def load_raw(event):
  """Validates and loads one event's uint16/bool arrays (call once per event)."""
  return verify.load_event(event)


def operands_from_raw(raw, meta):
  """Decodes one event's BF16 arrays once: q,k,v (batch,n,4,32), bias (4,n,n)."""
  q, k, v = (verify.decode_bfloat16(raw[name]) for name in QKV)
  bias = verify.decode_bfloat16(raw['bias'])[0]
  return q, k, v, bias


def event_operands(event, local):
  """Decoded operands for one stored ``i``.

  Returns ``query/key/value`` as ``[n, 4, 32]``, ``bias`` as ``[4, n, n]`` (the
  full per-head pair bias; index query rows yourself), boolean ``mask`` ``[n]``,
  and ``scale/i/input/direction``.
  """
  raw = verify.load_event(event)
  meta = event.record['metadata']
  q, k, v, bias = operands_from_raw(raw, meta)
  return dict(
      query=q[local], key=k[local], value=v[local], bias=bias,
      mask=np.asarray(raw['mask'][local, 0, 0]), scale=float(meta['scale']),
      i=event.indices[local], input=meta['input_name'], direction=meta['direction'],
  )


def load_event_arrays(event, local):
  """Return (query, key, value, bias_head[4,n,n], mask[n], scale) for one ``i``."""
  operands = event_operands(event, local)
  return (
      operands['query'], operands['key'], operands['value'],
      operands['bias'], operands['mask'], operands['scale'],
  )


def history_sources(name, block, recycle, direction, root=None):
  """Lazy access to earlier recycle/block captures for experiments 1 and 4."""
  import recycle_sparse_data  # imported lazily: pulls JAX

  root = PROJECT_ROOT / 'data/af3_capture' if root is None else Path(root)
  return recycle_sparse_data.sources(root, name, block, recycle, direction)


def valid_keys(mask):
  return np.flatnonzero(np.asarray(mask, dtype=bool))


def _softmax_tile(query_tile, key, bias_rows, keys, scale):
  """``bias_rows`` is the per-head pair bias for exactly these query rows ``[t, n]``."""
  if not len(keys):
    return np.zeros((len(query_tile), 0), dtype=np.float64)
  logits = query_tile.astype(np.float64) @ key[keys].astype(np.float64).T
  logits *= float(scale)
  logits += bias_rows[:, keys].astype(np.float64)
  logits -= logits.max(axis=-1, keepdims=True)
  np.exp(logits, out=logits)
  logits /= logits.sum(axis=-1, keepdims=True)
  if not np.isfinite(logits).all():
    raise ValueError('Nonfinite FP64 attention probabilities')
  return logits


def iter_head_probabilities(query, key, bias, valid, scale, *, query_tile=QUERY_TILE):
  """Yield ``(start, p_tile, keys)`` with FP64 stable softmax over valid keys."""
  keys = valid_keys(valid)
  for start in range(0, len(query), query_tile):
    stop = start + query_tile
    tile = query[start:stop]
    yield start, _softmax_tile(tile, key, bias[start:stop], keys, scale), keys


def head_probabilities(query, key, bias, valid, scale, *, query_tile=QUERY_TILE):
  """Full FP64 ``p`` ``[n, nvalid]`` and the valid key indices."""
  keys = valid_keys(valid)
  if not keys.size:
    return np.zeros((len(query), 0), dtype=np.float64), keys
  parts = [
      _softmax_tile(query[s:s + query_tile], key, bias[s:s + query_tile], keys, scale)
      for s in range(0, len(query), query_tile)
  ]
  return np.concatenate(parts, axis=0), keys


def support_order(p):
  """Per-row column order by descending ``p``; ties by smaller column (key)."""
  return np.argsort(-np.asarray(p), axis=-1, kind='stable')


def valid_value_mean(value, valid):
  """``mean(V)`` over valid keys; whole-axis mean when nothing is valid."""
  valid = np.asarray(valid, dtype=bool)
  if valid.any():
    return np.asarray(value)[valid].mean(axis=0, dtype=np.float64)
  return np.asarray(value).mean(axis=0, dtype=np.float64)


def support_outputs(p, value_valid, ks=KS, *, shared_mean=None):
  """FP64 ideals for ``U``, ``U/(1-eps)`` and ``U + eps*mean(V)`` per K.

  ``p`` is ``[n, nvalid]`` FP64, ``value_valid`` is ``[nvalid, 32]`` (FP64 or
  FP32).  ``shared_mean`` defaults to ``value_valid.mean(0)``.  ``K`` is clamped
  to ``nvalid``; ``K = 0`` gives ``U = 0`` and ``eps = 1``.  Ephemeral
  ``[n, K, 32]`` gathers are released per K.
  """
  p = np.asarray(p, dtype=np.float64)
  value_valid = np.asarray(value_valid, dtype=np.float64)
  n, nvalid = p.shape
  mean = (
      value_valid.mean(axis=0, dtype=np.float64)
      if shared_mean is None else np.asarray(shared_mean, dtype=np.float64)
  )
  order = support_order(p) if nvalid else np.zeros((n, 0), np.int64)
  results = {}
  for K in ks:
    kk = min(int(K), nvalid)
    if kk:
      sel = order[:, :kk]
      pk = np.take_along_axis(p, sel, axis=1)
      vk = value_valid[sel]
      U = np.einsum('nk,nkc->nc', pk, vk, optimize=True)
    else:
      pk = np.zeros((n, 0), np.float64)
      U = np.zeros((n, value_valid.shape[-1]), np.float64)
    mass = pk.sum(axis=1)
    safe = np.where(mass > 0.0, mass, 1.0)
    results[int(K)] = dict(
        U=U, eps=1.0 - mass, retained_mass=mass,
        renorm=U / safe[:, None],
        mean_comp=U + (1.0 - mass)[:, None] * mean[None, :],
    )
  return results


def tail_mean(reference, U, eps):
  """Dropped-key weighted mean of V: ``(O - U) / eps`` (FP64), NaN when eps=0."""
  reference = np.asarray(reference, dtype=np.float64)
  U = np.asarray(U, dtype=np.float64)
  eps = np.asarray(eps, dtype=np.float64)
  out = np.full_like(reference, np.nan)
  np.divide(reference - U, eps[:, None], out=out, where=eps[:, None] > 0.0)
  return out


def compensation_identity(U, reference, eps, shared_mean):
  """Residual of ``mean_comp - O == eps * (mean(V) - tail_mean)``."""
  reference = np.asarray(reference, dtype=np.float64)
  mean_comp = np.asarray(U, dtype=np.float64) + np.asarray(eps)[:, None] * np.asarray(
      shared_mean, dtype=np.float64
  )[None, :]
  gap = reference - np.asarray(U, dtype=np.float64)
  tail = np.full_like(gap, np.nan)
  eps_col = np.asarray(eps, dtype=np.float64)[:, None]
  np.divide(gap, eps_col, out=tail, where=eps_col > 0.0)
  predicted = np.asarray(eps)[:, None] * (
      np.asarray(shared_mean, dtype=np.float64)[None, :] - tail
  )
  return (mean_comp - reference) - predicted


def bf16_round(x):
  """Round ``x`` through bfloat16 and back, returning FP32."""
  import ml_dtypes

  return np.asarray(x, dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def row_errors(reference, candidate):
  """``verify.metrics`` for one (i, head) output, with FP64 reference semantics."""
  return verify.metrics(np.asarray(reference, dtype=np.float64),
                        np.asarray(candidate, dtype=np.float32))


def reference_output(p, value_valid):
  """FP64 ``O = sum_k p_k V_k`` for a full row set."""
  return np.asarray(p, dtype=np.float64) @ np.asarray(value_valid, dtype=np.float64)


def source_hashes(events):
  """``{relative path: sha256}`` for every event npz and sidecar (baseline keys)."""
  hashes = {}
  for event in events:
    root = FROZEN_CAPTURE_ROOT
    npz = event.path
    try:
      key_npz = npz.relative_to(root).as_posix()
    except ValueError:
      key_npz = npz.name
    hashes[key_npz] = verify.sha256(npz)
    sidecar = npz.with_suffix('.json')
    try:
      key_json = sidecar.relative_to(root).as_posix()
    except ValueError:
      key_json = sidecar.name
    hashes[key_json] = event.record_digest
  return hashes


def evaluate_gate(rows, hashes, baseline_path=FROZEN_ACCURACY_BASELINE):
  """Reuses ``accuracy_gate.evaluate`` with the frozen baseline."""
  import json

  baseline = json.loads(Path(baseline_path).read_text(encoding='utf-8'))
  return accuracy_gate.evaluate(rows, hashes, baseline)


def expected_gate_keys(events, comparisons=(CAPTURE, CANDIDATE)):
  """The required ``((key), comparison)`` set for full 30-event coverage."""
  return {
      ((event.record['metadata']['input_name'], event.record['metadata']['direction'],
        str(event.path), i, head), comparison)
      for event in events for i in event.indices for head in range(4)
      for comparison in comparisons
  }
