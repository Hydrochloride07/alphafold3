#!/usr/bin/env python3
"""Experiment 1: does the same "bad row" reappear across block or recycle?

Hypothesis (user): the rows whose top-k support drops a lot of softmax mass are
*identifiable* -- a row that is bad in one captured (recycle, block) is likely to
be bad in another.  This experiment measures that transfer.

Target of every comparison is fixed at recycle 10 / block 16 (r10/b16), the
frozen triangle-attention gate configuration (seed 1, 30 events, 1300 i).
Two families of predictors are scored:

* **cross-recycle** -- fix the block, use an *earlier* recycle's same row.
* **cross-block**   -- fix the recycle, use an *earlier* block's same row.
  ``block 32 -> block 16`` is a *reverse* (later -> earlier) diagnostic only.

Unit of analysis is a row ``(i, j, h)``: stored event index ``i``, query position
``j`` and head ``h``.  The quality mass follows the frozen reference semantics of
``verify.py`` (FP64 stable softmax over the full valid-key set, original scale /
bias / mask, top-``K`` by probability with ties broken by the smaller global key
index).  Dropped mass ``eps = 1 - sum_{k in S_K} p_k``.  Padding query positions
and all-masked rows are excluded from the quality statistics.

Reported per comparison (input x direction x K x eps-threshold):
  * source / target bad-row counts, intersection, precision, recall, Jaccard;
  * the same after merging heads into ``(i, j)``;
  * a fixed-seed label-permutation control (frequency matched, >= 100 draws)
    with median, central interval and an empirical p-value;
  * Spearman rank correlation of the *continuous* eps (NA when either side is
    constant), separating threshold-identity transfer from ranking transfer;
  * the overlap of each side's worst ``ceil(1%)`` rows, stably tie-broken by
    ``(i, j, h)``;
  * coverage / alignment (token, mask, global i) and event hashes.

Threshold identity (does the *same row* cross the eps threshold?) and ranking
transfer (are the eps *orderings* related?) are deliberately reported apart; a
high rank correlation does **not** license reusing the frozen threshold.

This is an offline diagnostic on the frozen captures.  It is **not** a kernel
candidate and never claims the formal 10,400-row ``accuracy_gate``; there is no
candidate output here.  Results live in
``analysis/triattn/results/topk-five/exp1``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
_WS_TMP = Path(__file__).resolve().parents[2] / 'tmp' / 'topk-exp1'
os.environ.setdefault('MPLCONFIGDIR', str(_WS_TMP / 'mplcache'))
os.environ.setdefault('TMPDIR', str(_WS_TMP / 'scratch'))
os.environ.setdefault('XDG_CACHE_HOME', str(_WS_TMP / 'xdg-cache'))

import numpy as np

_HERE = Path(__file__).resolve().parent
_AF3_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _entry in (str(_HERE), str(_AF3_ROOT), str(_REPO_ROOT)):
  if _entry not in sys.path:
    sys.path.insert(0, _entry)

import verify  # noqa: E402  (frozen FP64 reference semantics + discovery)
# The shared top-k core is owned by worker 2 (topk_shared.py); this experiment
# only reuses the frozen verify.py reference and does not modify the shared core.

RAW_CAPTURE_ROOT = _REPO_ROOT / 'data' / 'af3_capture'
FROZEN_CAPTURE_ROOT = verify.DEFAULT_CAPTURE_ROOT
RESULTS_DIR = _REPO_ROOT / 'analysis' / 'triattn' / 'results' / 'topk-five' / 'exp1'
DEFAULT_TMP_DIR = _AF3_ROOT / 'tmp' / 'topk-exp1'
CURRENT_TOP_OVERLAP = (
    _REPO_ROOT / 'analysis' / 'triattn' / 'results' / 'current-topk' / 'overlap.csv'
)

ALL_INPUTS = ('theta', 'beta', 'demo')
DIRECTIONS = ('starting', 'ending')
TARGET_BLOCK, TARGET_RECYCLE = 16, 10
KS_DEFAULT = (1, 4, 8, 16, 32, 64)
MAIN_KS = (16, 64)
EPS_MAIN, EPS_SENSITIVE = 0.5, 0.1
WORST_FRACTION = 0.01
PLOT_PYTHON = _REPO_ROOT / 'analysis' / 'triattn' / '.venv' / 'bin' / 'python'


# --------------------------------------------------------------------------
# sweep definition
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Comparison:
  """One source -> target transfer pair for a fixed input and direction."""

  source_block: int
  source_recycle: int
  target_block: int
  target_recycle: int
  transfer: str


def default_sweep(name):
  """Supported comparisons for ``name`` with the r10/b16 target.

  Cross-recycle uses an earlier recycle at the fixed target block; only beta was
  captured at more than one recycle.  Cross-block uses an earlier block at r10;
  ``block 32`` is a reverse (later -> earlier) diagnostic.
  """
  sweep = []
  if name == 'beta':
    for recycle in (0, 5):
      sweep.append(Comparison(16, recycle, TARGET_BLOCK, TARGET_RECYCLE,
                              'cross_recycle'))
  for block in (1, 4, 8):
    if name == 'beta':
      sweep.append(Comparison(block, 10, TARGET_BLOCK, TARGET_RECYCLE,
                              'cross_block'))
  for block in (1, 32):
    if name in ('theta', 'demo'):
      transfer = 'cross_block' if block < TARGET_BLOCK else 'cross_block_reverse'
      sweep.append(Comparison(block, 10, TARGET_BLOCK, TARGET_RECYCLE, transfer))
  return sweep


def available_configs(name, root):
  """The (block, recycle) snapshots that exist in ``root`` for ``name``."""
  run = verify.RUNS[name]
  run_dir = (Path(root) / run.attempt / 'tensors' / run.run_id).resolve(strict=True)
  manifest = run_dir / 'events.jsonl'
  seen = set()
  for line in manifest.read_bytes().decode('utf-8').splitlines():
    row = json.loads(line)
    meta = json.loads((run_dir / row['json']).read_text(encoding='utf-8'))['metadata']
    if (meta.get('stage'), meta.get('operator')) != ('trunk', 'attention'):
      continue
    if meta.get('input_name') != name or meta.get('seed') != 1:
      continue
    direction = meta.get('direction')
    if direction not in DIRECTIONS:
      continue
    seen.add((meta['layer'] + 1, meta['recycle'], direction))
  return seen


# --------------------------------------------------------------------------
# event discovery (generalised verify.discover for arbitrary block/recycle)
# --------------------------------------------------------------------------
def discover_config(name, block, recycle, direction, root=RAW_CAPTURE_ROOT):
  """Validated events for one (name, block, recycle, direction) snapshot.

  Mirrors the metadata validation of ``verify.discover`` but selects an arbitrary
  ``layer`` (block - 1) and ``recycle`` instead of the frozen r10/b16.  Returns
  ``(events, hashes)`` with events sorted by chunk start and ``hashes`` mapping
  the run-relative path to sha256 for the manifest, every npz and every sidecar.
  """
  import math as _math

  run = verify.RUNS[name]
  run_dir = (Path(root) / run.attempt / 'tensors' / run.run_id).resolve(strict=True)
  index = run_dir / 'events.jsonl'
  index_bytes = index.read_bytes()
  hashes = {'events.jsonl': hashlib.sha256(index_bytes).hexdigest()}
  events, seen_ids, seen_paths = [], set(), set()
  for line in index_bytes.decode('utf-8').splitlines():
    row = json.loads(line)
    sidecar = (run_dir / row['json']).resolve(strict=True)
    path = (run_dir / row['npz']).resolve()
    if (sidecar.parent != run_dir / 'events'
        or path.with_suffix('.json') != sidecar or path.suffix != '.npz'):
      raise ValueError(f'Invalid manifest paths: {sidecar}')
    record_bytes = sidecar.read_bytes()
    record = json.loads(record_bytes)
    meta = record['metadata']
    if (meta.get('stage'), meta.get('operator'), meta.get('recycle'),
        meta.get('layer')) != ('trunk', 'attention', recycle, block - 1):
      continue
    if meta.get('direction') != direction:
      continue
    if (
        record.get('schema_version') != 1
        or record.get('event_id') != row['event_id']
        or meta.get('input_name') != name
        or meta.get('seed') != 1
        or meta.get('module_path') != f'trunk_pairformer/{verify.DIRECTIONS[direction]}'
        or meta.get('layout') != '...qhc'
        or meta.get('chunk_axis') != 0
        or meta.get('chunk_total') != run.tokens
        or not _math.isfinite(meta['scale'])
        or meta['scale'] <= 0
        or not meta.get('implementation')
        or meta.get('recycle_count') is None
    ):
      raise ValueError(f'Unexpected event metadata: {sidecar}')
    start, end = meta['chunk_start'], meta['chunk_end']
    if (not 0 <= start < end <= run.tokens or start % run.chunk
        or end != min(start + run.chunk, run.tokens)):
      raise ValueError(f'Invalid compute interval: {sidecar}')
    sampled_i = meta.get('sampled_i')
    if run.sample_step is None:
      if sampled_i is not None:
        raise ValueError(f'Unexpected sparse event: {sidecar}')
      indices = tuple(range(start, end))
    else:
      if (type(sampled_i) is not int or not start <= sampled_i < end
          or meta.get('i_step') != run.sample_step):
        raise ValueError(f'Invalid sampled_i: {sidecar}')
      indices = (sampled_i,)
    if path in seen_paths or row['event_id'] in seen_ids:
      raise ValueError(f'Duplicate event: {path}')
    seen_ids.add(row['event_id'])
    seen_paths.add(path)
    rel = path.relative_to(run_dir).as_posix()
    hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes[str(Path(rel).with_suffix('.json'))] = hashlib.sha256(record_bytes).hexdigest()
    events.append(verify.Event(path, record, hashlib.sha256(record_bytes).hexdigest(),
                               indices, run.tokens))
  if not events:
    raise ValueError(f'{name}/{direction}: no captured event for block {block} '
                     f'recycle {recycle}')
  events.sort(key=lambda event: event.indices[0])
  observed = tuple(i for event in events for i in event.indices)
  expected = tuple(range(0, run.tokens, run.sample_step or 1))
  if observed != expected:
    raise ValueError(
        f'{name}/{direction}/b{block}/r{recycle}: missing, overlapping or '
        f'unexpected stored i')
  return events, hashes


# --------------------------------------------------------------------------
# per-configuration dropped-mass snapshot
# --------------------------------------------------------------------------
def compute_snapshot(events, ks):
  """Dropped mass ``eps`` for every matched row of one configuration.

  Returns ``{(i, h): (ids, {k: eps})}`` where ``ids`` are the valid global key
  indices (also the query positions that are scored) and ``eps`` is a length
  ``len(ids)`` FP64 vector, one per query position.  All-masked stored ``i`` are
  skipped (quality statistics exclude them).
  """
  rows = {}
  for event in events:
    raw = verify.load_event(event)
    meta = event.record['metadata']
    scale = float(meta['scale'])
    q_all = verify.decode_bfloat16(raw['query'])
    k_all = verify.decode_bfloat16(raw['key'])
    bias = verify.decode_bfloat16(raw['bias'])[0]
    for local, i in enumerate(event.indices):
      ids = np.flatnonzero(raw['mask'][local, 0, 0])
      if not ids.size:
        continue
      query = q_all[local, ids].astype(np.float64)
      key = k_all[local, ids].astype(np.float64)
      pair = np.ix_(ids, ids)
      for h in range(4):
        logits = query[:, h] @ key[:, h].T
        logits *= scale
        logits += bias[h][pair].astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        order = np.argsort(-logits, axis=1, kind='stable')
        ordered = np.take_along_axis(logits, order, axis=1)
        cumulative = np.cumsum(ordered, axis=1)
        n = len(ids)
        eps = {}
        for k in ks:
          kk = min(int(k), n)
          retained = cumulative[:, kk - 1] if kk > 0 else 0.0
          eps[int(k)] = 1.0 - retained
        # full-key dropped mass: clamped K = n must reproduce the whole softmax
        eps['full'] = 1.0 - cumulative[:, -1]
        rows[(i, h)] = (ids.astype(np.int64), eps)
    del raw, q_all, k_all, bias
  return rows


def snapshot_path(tmp_dir, name, direction, block, recycle):
  return Path(tmp_dir) / f'{name}_{direction}_b{block:02d}_r{recycle:02d}.npz'


def save_snapshot(path, rows, ks):
  keys = sorted(rows)
  ids_list = [rows[key][0] for key in keys]
  counts = np.array([len(x) for x in ids_list], dtype=np.int64)
  flat_ids = np.concatenate(ids_list) if ids_list else np.zeros(0, np.int64)
  eps = np.concatenate([np.stack([rows[key][1][k] for k in ks], axis=1) for key in keys]) \
      if keys else np.zeros((0, len(ks)), np.float64)
  full = np.concatenate([rows[key][1]['full'] for key in keys]) if keys else np.zeros(0)
  np.savez_compressed(
      path, keys=np.asarray(keys, np.int64), counts=counts, flat_ids=flat_ids,
      eps=eps, ks=np.asarray(ks, np.int64), full=full,
  )


def load_snapshot(path):
  with np.load(path) as data:
    keys = [tuple(int(x) for x in row) for row in data['keys']]
    counts = data['counts']
    flat_ids = data['flat_ids']
    eps = data['eps']
    ks = tuple(int(x) for x in data['ks'])
    full = data['full'] if 'full' in data else np.zeros(len(eps))
  rows, offset = {}, 0
  for key, count in zip(keys, counts):
    count = int(count)
    slab = eps[offset:offset + count]
    # ``full`` is a reserved byproduct column, not a selectable K
    selectable = ks[:-1] if (ks and ks[-1] == 'full') else ks
    row_eps = {k: slab[:, j].copy() for j, k in enumerate(selectable)}
    row_eps['full'] = full[offset:offset + count].copy()
    rows[key] = (flat_ids[offset:offset + count].copy(), row_eps)
    offset += count
  return rows, ks


def get_snapshot(name, direction, block, recycle, ks, tmp_dir, rebuild):
  path = snapshot_path(tmp_dir, name, direction, block, recycle)
  if path.exists() and not rebuild:
    rows, stored_ks = load_snapshot(path)
    if set(ks).issubset(stored_ks) and all(
        'full' in value[1] for value in rows.values()):
      return rows
  events, hashes = discover_config(name, block, recycle, direction)
  rows = compute_snapshot(events, ks)
  Path(tmp_dir).mkdir(parents=True, exist_ok=True)
  save_snapshot(path, rows, ks)
  return rows


# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------
def _ratio(numerator, denominator):
  if denominator == 0:
    return None
  return numerator / denominator


def rank_average(values):
  """Average ranks (ties share the mean rank), like ``scipy.stats.rankdata``."""
  values = np.asarray(values, dtype=np.float64)
  order = np.argsort(values, kind='stable')
  ranks = np.empty(len(values), dtype=np.float64)
  sorted_values = values[order]
  i = 0
  while i < len(values):
    j = i + 1
    while j < len(values) and sorted_values[j] == sorted_values[i]:
      j += 1
    ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
    i = j
  return ranks


def spearman(source, target):
  """Spearman rho, or ``None`` when a side is constant / too short."""
  source = np.asarray(source, dtype=np.float64)
  target = np.asarray(target, dtype=np.float64)
  if len(source) < 2:
    return None
  source_rank = rank_average(source)
  target_rank = rank_average(target)
  source_rank -= source_rank.mean()
  target_rank -= target_rank.mean()
  source_norm = math.sqrt(float(source_rank @ source_rank))
  target_norm = math.sqrt(float(target_rank @ target_rank))
  if source_norm == 0.0 or target_norm == 0.0:
    return None
  return float(source_rank @ target_rank / (source_norm * target_norm))


def overlap_metrics(source_bad, target_bad):
  source_bad = np.asarray(source_bad, dtype=bool)
  target_bad = np.asarray(target_bad, dtype=bool)
  both = int(np.count_nonzero(source_bad & target_bad))
  source_count = int(source_bad.sum())
  target_count = int(target_bad.sum())
  union = int(np.count_nonzero(source_bad | target_bad))
  return dict(
      rows=int(len(source_bad)), source_bad=source_count, target_bad=target_count,
      both=both, precision=_ratio(both, source_count),
      recall=_ratio(both, target_count), jaccard=_ratio(both, union),
      prevalence=_ratio(target_count, len(target_bad)) if len(target_bad) else None,
  )


def merge_heads(i_index, j_index, bad):
  """Reduce a per-row bad flag to per-``(i, j)`` OR over heads."""
  order = np.lexsort((j_index, i_index))
  i_sorted, j_sorted, bad_sorted = i_index[order], j_index[order], bad[order]
  change = np.empty(len(order), dtype=bool)
  change[0] = True
  if len(order) > 1:
    change[1:] = (i_sorted[1:] != i_sorted[:-1]) | (j_sorted[1:] != j_sorted[:-1])
  starts = np.flatnonzero(change)
  merged = np.logical_or.reduceat(bad_sorted, starts)
  return merged


def worst_rows(eps, i_index, j_index, h_index, fraction):
  """Indices of the worst ``ceil(fraction * N)`` rows, stable tie-broken."""
  n = len(eps)
  m = max(1, math.ceil(fraction * n))
  order = np.lexsort((h_index, j_index, i_index, -eps))
  return order[:m]


def permutation_control(source_bad, target_bad, strata, nperm, rng):
  """Frequency-matched label permutation within each stratum.

  ``strata`` are integer labels (head index, or 0 for the head-merged grid).
  Source labels are shuffled *within* a stratum, preserving each stratum's number
  of bad rows.  Returns the observed metrics plus the null distribution summary
  and an empirical one-sided p-value for the Jaccard index.
  """
  source_bad = np.asarray(source_bad, dtype=bool)
  target_bad = np.asarray(target_bad, dtype=bool)
  strata = np.asarray(strata, dtype=np.int64)
  observed = overlap_metrics(source_bad, target_bad)
  positions = [np.flatnonzero(strata == value) for value in np.unique(strata)]
  null = defaultdict(list)
  for _ in range(nperm):
    shuffled = source_bad.copy()
    for pos in positions:
      shuffled[pos] = source_bad[rng.permutation(pos)]
    stats = overlap_metrics(shuffled, target_bad)
    for key in ('precision', 'recall', 'jaccard'):
      value = stats[key]
      null[key].append(value if value is not None else np.nan)
  summary = {}
  for key in ('precision', 'recall', 'jaccard'):
    values = np.asarray(null[key], dtype=np.float64)
    summary[key] = dict(
        median=float(np.nanmedian(values)) if np.isfinite(values).any() else None,
        low=float(np.nanpercentile(values, 2.5)) if np.isfinite(values).any() else None,
        high=float(np.nanpercentile(values, 97.5)) if np.isfinite(values).any() else None,
    )
  jaccard_null = np.asarray(null['jaccard'], dtype=np.float64)
  observed_jaccard = observed['jaccard']
  if observed_jaccard is None or not np.isfinite(jaccard_null).any():
    p_value = None
  else:
    exceed = int(np.count_nonzero(jaccard_null >= observed_jaccard - 1e-12))
    p_value = (1 + exceed) / (nperm + 1)
  return observed, summary, p_value


# --------------------------------------------------------------------------
# comparison driver
# --------------------------------------------------------------------------
def worst_overlap_record(source_eps, target_eps, i_index, j_index, h_index,
                         stratum):
  """Overlap of the worst ``ceil(1%)`` rows, stable tie-broken by (i, j, h)."""
  n = int(len(source_eps))
  m = max(1, math.ceil(WORST_FRACTION * n)) if n else 0
  if n == 0:
    return dict(stratum=stratum, rows=0, fraction=WORST_FRACTION, worst_count=0,
                source_worst_in_target=0, target_worst_in_source=0, both=0,
                jaccard=None, precision=None, recall=None)
  grid = np.stack([i_index, j_index, h_index])
  source_worst = set(map(tuple, grid[:, worst_rows(
      source_eps, i_index, j_index, h_index, WORST_FRACTION)].T))
  target_worst = set(map(tuple, grid[:, worst_rows(
      target_eps, i_index, j_index, h_index, WORST_FRACTION)].T))
  both = len(source_worst & target_worst)
  return dict(
      stratum=stratum, rows=n, fraction=WORST_FRACTION, worst_count=m,
      source_worst_in_target=both, target_worst_in_source=both, both=both,
      jaccard=_ratio(both, len(source_worst | target_worst)),
      precision=_ratio(both, len(source_worst)),
      recall=_ratio(both, len(target_worst)),
  )


def align_snapshot(source_rows, target_rows):
  """Match snapshots on ``(i, h)`` with identical valid-key (query) indices."""
  matched = []
  misaligned = 0
  shared = sorted(set(source_rows) & set(target_rows))
  for key in shared:
    source_ids, source_eps = source_rows[key]
    target_ids, target_eps = target_rows[key]
    if not np.array_equal(source_ids, target_ids):
      misaligned += 1
      continue
    matched.append((key, source_ids, source_eps, target_eps))
  return matched, misaligned, shared


def flatten_matched(matched, ks):
  """Flatten matched rows into per-K vectors of i, j, head, eps and ids."""
  i_flat = np.concatenate([np.full(len(ids), key[0], np.int64)
                           for key, ids, _, _ in matched])
  h_flat = np.concatenate([np.full(len(ids), key[1], np.int64)
                           for key, ids, _, _ in matched])
  j_flat = np.concatenate([ids for _, ids, _, _ in matched])
  source_eps = {k: np.concatenate([eps[k] for _, _, eps, _ in matched]) for k in ks}
  target_eps = {k: np.concatenate([eps[k] for _, _, _, eps in matched]) for k in ks}
  return dict(i=i_flat, j=j_flat, h=h_flat, source_eps=source_eps,
              target_eps=target_eps, rows=int(len(i_flat)))


def analyse_comparison(name, direction, comparison, source_rows, target_rows, ks,
                       nperm, rng):
  matched, misaligned, shared = align_snapshot(source_rows, target_rows)
  if not matched:
    return None
  flat = flatten_matched(matched, ks)
  results = []
  for k in ks:
    row = dict(input=name, direction=direction, k=k,
               source_block=comparison.source_block,
               source_recycle=comparison.source_recycle,
               target_block=comparison.target_block,
               target_recycle=comparison.target_recycle,
               transfer=comparison.transfer)
    source_eps = flat['source_eps'][k]
    target_eps = flat['target_eps'][k]
    per_threshold = {}
    for eps_threshold in (EPS_MAIN, EPS_SENSITIVE):
      source_bad = source_eps > eps_threshold
      target_bad = target_eps > eps_threshold
      metrics = overlap_metrics(source_bad, target_bad)
      metrics_merged = overlap_metrics(
          merge_heads(flat['i'], flat['j'], source_bad),
          merge_heads(flat['i'], flat['j'], target_bad),
      )
      per_threshold[eps_threshold] = dict(rows=metrics, merged=metrics_merged)
    # Spearman of the continuous dropped mass, per head and pooled over heads.
    rho_per_head = {}
    for h in range(4):
      mask = flat['h'] == h
      rho_per_head[h] = spearman(source_eps[mask], target_eps[mask])
    rho_pooled = spearman(source_eps, target_eps)
    # Worst ceil(1%) rows, stably tie-broken by (i, j, h); global and per head.
    worst = worst_overlap_record(
        source_eps, target_eps, flat['i'], flat['j'], flat['h'], 'all')
    worst_per_head = {
        h: worst_overlap_record(
            source_eps[flat['h'] == h], target_eps[flat['h'] == h],
            flat['i'][flat['h'] == h], flat['j'][flat['h'] == h],
            flat['h'][flat['h'] == h], str(h))
        for h in range(4)
    }
    results.append(dict(
        identity=row, per_threshold=per_threshold, rho_per_head=rho_per_head,
        rho_pooled=rho_pooled, worst=worst, worst_per_head=worst_per_head,
        misaligned=misaligned, shared_pairs=len(shared),
    ))
  return dict(matched=matched, misaligned=misaligned, shared=shared,
              flat=flat, per_k=results)


# --------------------------------------------------------------------------
# coverage / alignment
# --------------------------------------------------------------------------
def coverage_row(name, direction, comparison, source_events, target_events,
                 source_hashes, target_hashes, source_rows, target_rows,
                 matched, misaligned):
  source_intervals = [(e.record['metadata']['chunk_start'],
                       e.record['metadata']['chunk_end']) for e in source_events]
  target_intervals = [(e.record['metadata']['chunk_start'],
                       e.record['metadata']['chunk_end']) for e in target_events]
  source_i = sorted({key[0] for key in source_rows})
  target_i = sorted({key[0] for key in target_rows})
  source_keys = sorted({int(len(v[0])) for v in source_rows.values()})
  target_keys = sorted({int(len(v[0])) for v in target_rows.values()})
  matched_rows = sum(len(ids) for _, ids, _, _ in matched)
  hash_digest = hashlib.sha256()
  for key in sorted(source_hashes):
    hash_digest.update(key.encode() + source_hashes[key].encode())
  source_digest = hash_digest.hexdigest()
  hash_digest = hashlib.sha256()
  for key in sorted(target_hashes):
    hash_digest.update(key.encode() + target_hashes[key].encode())
  target_digest = hash_digest.hexdigest()
  return dict(
      input=name, direction=direction, transfer=comparison.transfer,
      source_block=comparison.source_block, source_recycle=comparison.source_recycle,
      target_block=comparison.target_block, target_recycle=comparison.target_recycle,
      d_block=comparison.target_block - comparison.source_block,
      d_recycle=comparison.target_recycle - comparison.source_recycle,
      source_events=len(source_events), target_events=len(target_events),
      source_tokens=source_events[0].token_count if source_events else None,
      target_tokens=target_events[0].token_count if target_events else None,
      source_intervals=';'.join(f'{a}-{b}' for a, b in source_intervals),
      target_intervals=';'.join(f'{a}-{b}' for a, b in target_intervals),
      token_aligned=bool(source_intervals == target_intervals),
      source_valid_i=len(source_i), target_valid_i=len(target_i),
      shared_i=len(set(source_i) & set(target_i)),
      source_key_counts=';'.join(map(str, source_keys)),
      target_key_counts=';'.join(map(str, target_keys)),
      key_count_aligned=bool(source_keys == target_keys),
      matched_pairs=len(matched), misaligned_pairs=misaligned,
      matched_rows=matched_rows,
      source_hash=source_digest, target_hash=target_digest,
      source_manifest=source_hashes.get('events.jsonl'),
      target_manifest=target_hashes.get('events.jsonl'),
  )


def verify_target_against_frozen(name, direction, target_hashes):
  """Confirm the raw r10/b16 npz hashes equal the frozen baseline hashes."""
  baseline = json.loads(FROZEN_CAPTURE_ROOT.joinpath('accuracy_baseline.json')
                        .read_text(encoding='utf-8'))['source_hashes']
  run = verify.RUNS[name]
  prefix = f'{run.attempt}/tensors/{run.run_id}/'
  checked, mismatched = 0, []
  for key, digest in target_hashes.items():
    frozen_key = prefix + key
    if frozen_key in baseline:
      checked += 1
      if baseline[frozen_key] != digest:
        mismatched.append(key)
  return dict(checked=checked, mismatched=mismatched)


# --------------------------------------------------------------------------
# output writers
# --------------------------------------------------------------------------
ROW_OVERLAP_FIELDS = (
    'input', 'direction', 'k', 'epsilon', 'transfer', 'from_b', 'from_r',
    'to_b', 'to_r', 'rows', 'source_bad', 'target_bad', 'both', 'recall',
    'precision', 'prevalence', 'jaccard',
)
HEAD_MERGED_FIELDS = (
    'input', 'direction', 'k', 'epsilon', 'transfer', 'from_b', 'from_r',
    'to_b', 'to_r', 'rows', 'source_bad', 'target_bad', 'both', 'recall',
    'precision', 'prevalence', 'jaccard',
)
WORST_FIELDS = (
    'input', 'direction', 'k', 'transfer', 'from_b', 'from_r', 'to_b', 'to_r',
    'stratum', 'rows', 'fraction', 'worst_count', 'source_worst_in_target',
    'target_worst_in_source', 'both', 'jaccard', 'precision', 'recall',
)
SPEARMAN_FIELDS = (
    'input', 'direction', 'k', 'transfer', 'from_b', 'from_r', 'to_b', 'to_r',
    'stratum', 'n', 'rho', 'status',
)
PERM_FIELDS = (
    'input', 'direction', 'k', 'epsilon', 'transfer', 'from_b', 'from_r', 'to_b',
    'to_r', 'stratum', 'permutations', 'seed', 'rows', 'source_bad', 'target_bad',
    'both', 'jaccard', 'recall', 'precision', 'null_jaccard_median',
    'null_jaccard_low', 'null_jaccard_high', 'null_recall_median',
    'null_precision_median', 'p_value_jaccard',
)
COVERAGE_FIELDS = (
    'input', 'direction', 'transfer', 'source_block', 'source_recycle',
    'target_block', 'target_recycle', 'd_block', 'd_recycle', 'source_events',
    'target_events', 'source_tokens', 'target_tokens', 'source_intervals',
    'target_intervals', 'token_aligned', 'source_valid_i', 'target_valid_i',
    'shared_i', 'source_key_counts', 'target_key_counts', 'key_count_aligned',
    'matched_pairs', 'misaligned_pairs', 'matched_rows', 'source_hash',
    'target_hash', 'source_manifest', 'target_manifest',
)


def fmt(value):
  if value is None:
    return ''
  if isinstance(value, bool):
    return 'True' if value else 'False'
  if isinstance(value, float):
    if math.isnan(value):
      return ''
    return repr(value)
  return value


def identity_record(identity):
  """Rename a comparison identity's block/recycle keys to from_/to_ labels."""
  record = dict(identity)
  record['from_b'] = record.pop('source_block')
  record['from_r'] = record.pop('source_recycle')
  record['to_b'] = record.pop('target_block')
  record['to_r'] = record.pop('target_recycle')
  return record


def write_csv(path, fields, rows):
  with Path(path).open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
      writer.writerow({key: fmt(row.get(key)) for key in fields})


def row_overlap_record(result, kind):
  row = dict(result['identity'])
  row['epsilon'] = EPS_MAIN if kind == 'main' else EPS_SENSITIVE
  metrics = result['per_threshold'][row['epsilon']][
      'rows' if kind == 'main' else 'rows']
  row.update(metrics)
  row['from_b'], row['from_r'] = row.pop('source_block'), row.pop('source_recycle')
  row['to_b'], row['to_r'] = row.pop('target_block'), row.pop('target_recycle')
  return row


# --------------------------------------------------------------------------
# reproduction check against the existing overlap table
# --------------------------------------------------------------------------
def reproduction_check(results):
  if not CURRENT_TOP_OVERLAP.exists():
    return dict(status='missing', path=str(CURRENT_TOP_OVERLAP))
  existing = {}
  with CURRENT_TOP_OVERLAP.open(newline='') as handle:
    for row in csv.DictReader(handle):
      existing[(row['input'], row['direction'], int(row['k']), int(row['from_r']),
                int(row['from_b']), int(row['to_r']), int(row['to_b']))] = row
  comparisons, worst = 0, 0.0
  mismatched = []
  for result in results:
    for item in result['per_k']:
      if item['identity']['k'] not in MAIN_KS:
        continue
      metrics = item['per_threshold'][EPS_MAIN]['rows']
      key = (item['identity']['input'], item['identity']['direction'],
             item['identity']['k'], item['identity']['source_recycle'],
             item['identity']['source_block'], item['identity']['target_recycle'],
             item['identity']['target_block'])
      reference = existing.get(key)
      if reference is None:
        continue
      comparisons += 1
      for reference_field, current_field in (('prior_bad', 'source_bad'),
                                             ('target_bad', 'target_bad'),
                                             ('both', 'both')):
        delta = abs(float(reference[reference_field]) - float(metrics[current_field]))
        worst = max(worst, delta)
        if delta != 0:
          mismatched.append((key, reference_field, reference[reference_field],
                             metrics[current_field]))
      for field in ('recall', 'precision', 'jaccard'):
        reference_value = reference[field]
        current = metrics[field]
        if reference_value == '' and current is None:
          continue
        delta = abs(float(reference_value) - float(current))
        worst = max(worst, delta)
        if delta > 1e-9:
          mismatched.append((key, field, reference_value, current))
  return dict(status='ok', path=str(CURRENT_TOP_OVERLAP), comparisons=comparisons,
              worst_abs_delta=worst, mismatches=mismatched[:20])


CURRENT_TOP_MASS = (
    _REPO_ROOT / 'analysis' / 'triattn' / 'results' / 'current-topk' / 'mass.csv'
)


def mass_reproduction_check(target_rows, ks):
  """Reproduce the existing per-row mass table at the frozen r10/b16 target.

  ``target_rows`` is the r10/b16 snapshot keyed by ``(i, h)``.  Compares mean,
  median, p99, max, worst ``(i, j, head)`` and ``count_loss_gt_half`` against
  ``results/current-topk/mass.csv`` for the K values present in both.
  """
  if not CURRENT_TOP_MASS.exists():
    return dict(status='missing', path=str(CURRENT_TOP_MASS))
  existing = {}
  with CURRENT_TOP_MASS.open(newline='') as handle:
    for row in csv.DictReader(handle):
      existing[(row['input'], row['direction'], int(row['k']))] = row
  # Flatten the target snapshot once, tagged with (input, direction): the caller
  # supplies one input/direction per call, so keys are added by the caller.
  records = []
  for (name, direction), rows in target_rows.items():
    i_all = np.concatenate([np.full(len(v[0]), key[0], np.int64)
                            for key, v in sorted(rows.items())])
    j_all = np.concatenate([v[0] for _, v in sorted(rows.items())])
    h_all = np.concatenate([np.full(len(v[0]), key[1], np.int64)
                            for key, v in sorted(rows.items())])
    for k in ks:
      eps = np.concatenate([v[1][k] for _, v in sorted(rows.items())])
      records.append((name, direction, k, i_all, j_all, h_all, eps))
  comparisons, worst_delta, mismatches = 0, 0.0, []
  for name, direction, k, i_all, j_all, h_all, eps in records:
    reference = existing.get((name, direction, k))
    if reference is None:
      continue
    comparisons += 1
    stats = dict(
        mean=float(eps.mean()), median=float(np.median(eps)),
        p99=float(np.percentile(eps, 99)), max=float(eps.max()),
        count_gt_half=int(np.count_nonzero(eps > 0.5)),
    )
    worst_index = int(np.lexsort((h_all, j_all, i_all, -eps))[0])
    worst = (int(i_all[worst_index]), int(j_all[worst_index]),
             int(h_all[worst_index]))
    checks = [
        ('mean_loss', stats['mean']), ('median_loss', stats['median']),
        ('p99_loss', stats['p99']), ('max_loss', stats['max']),
        ('count_loss_gt_half', float(stats['count_gt_half'])),
        ('rows', float(len(eps))),
    ]
    for field, value in checks:
      delta = abs(float(reference[field]) - value)
      worst_delta = max(worst_delta, delta)
      if delta > 1e-9:
        mismatches.append(((name, direction, k), field, reference[field], value))
    reference_worst = (int(reference['worst_i']), int(reference['worst_j']),
                       int(reference['worst_head']))
    if reference_worst != worst:
      mismatches.append(((name, direction, k), 'worst', reference_worst, worst))
  return dict(status='ok', path=str(CURRENT_TOP_MASS), comparisons=comparisons,
              worst_abs_delta=worst_delta, mismatches=mismatches[:20])


def full_k_reconstruction_check(rows):
  """Full-K dropped mass must be 0 within FP64 rounding.

  ``eps['full']`` is computed with the top-k clamp at ``K = valid key count``;
  it must reproduce the whole-key FP64 softmax (retained mass 1), i.e. the frozen
  reference O can be rebuilt from the full-K support.
  """
  worst = 0.0
  for key, (ids, eps) in rows.items():
    worst = max(worst, abs(float(np.max(np.abs(np.asarray(eps['full']))))))
  return dict(full_k_rows=len(rows), worst_full_k_dropped_mass=worst,
              passed=bool(worst < 1e-9))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def parse_args(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--input', choices=('theta', 'beta', 'demo', 'all'),
                      default='all')
  parser.add_argument('--direction', choices=('starting', 'ending', 'both'),
                      default='both')
  parser.add_argument('--k', nargs='+', type=int, default=list(KS_DEFAULT),
                      help='top-k budgets (default 1 4 8 16 32 64)')
  parser.add_argument('--source-block', type=int)
  parser.add_argument('--source-recycle', type=int)
  parser.add_argument('--target-block', type=int)
  parser.add_argument('--target-recycle', type=int)
  parser.add_argument('--output-dir', type=Path, default=RESULTS_DIR)
  parser.add_argument('--tmp-dir', type=Path, default=DEFAULT_TMP_DIR)
  parser.add_argument('--capture-root', type=Path, default=RAW_CAPTURE_ROOT)
  parser.add_argument('--permutations', type=int, default=200)
  parser.add_argument('--seed', type=int, default=20261127)
  parser.add_argument('--rebuild-snapshots', action='store_true')
  parser.add_argument('--no-plot', action='store_true')
  parser.add_argument('--no-check', action='store_true',
                      help='skip reproduction check against the existing table')
  return parser.parse_args(argv)


def build_sweep(args):
  names = list(ALL_INPUTS) if args.input == 'all' else [args.input]
  directions = list(DIRECTIONS) if args.direction == 'both' else [args.direction]
  explicit = [args.source_block, args.source_recycle, args.target_block,
              args.target_recycle]
  if any(value is not None for value in explicit):
    if not all(value is not None for value in explicit):
      raise SystemExit('--source-block/--source-recycle/--target-block/'
                       '--target-recycle must be given together')
    if args.input == 'all' or args.direction == 'both':
      raise SystemExit('explicit source/target requires a single --input and '
                       '--direction')
    comparison = Comparison(
        args.source_block, args.source_recycle, args.target_block,
        args.target_recycle,
        'cross_recycle' if args.target_block == args.source_block else 'cross_block')
    return [(names[0], comparison, directions)], directions
  sweep = []
  for name in names:
    for comparison in default_sweep(name):
      sweep.append((name, comparison, directions))
  if args.target_block is not None or args.target_recycle is not None:
    raise SystemExit('target block/recycle are fixed by the sweep; pass a full '
                     'source/target tuple to force one comparison')
  return sweep, directions


def validate_comparison(name, comparison, directions, root):
  available = available_configs(name, root)
  for direction in directions:
    for block, recycle in (
        (comparison.source_block, comparison.source_recycle),
        (comparison.target_block, comparison.target_recycle)):
      if (block, recycle, direction) not in available:
        raise SystemExit(
            f'unsupported comparison for {name}/{direction}: block {block} '
            f'recycle {recycle} is not present in {root}')


def main(argv=None):
  args = parse_args(argv)
  if min(args.k) < 1:
    raise SystemExit('--k must be positive')
  if args.permutations < 100:
    raise SystemExit('--permutations must be >= 100')
  started = time.time()
  ks = tuple(sorted(set(args.k)))
  sweep, directions = build_sweep(args)
  for name, comparison, _ in sweep:
    validate_comparison(name, comparison, directions, args.capture_root)
  output = Path(args.output_dir).expanduser().resolve()
  output.mkdir(parents=True, exist_ok=True)
  tmp_dir = Path(args.tmp_dir).expanduser().resolve()
  tmp_dir.mkdir(parents=True, exist_ok=True)
  for cache_dir in (tmp_dir / 'mplcache', tmp_dir / 'scratch', tmp_dir / 'xdg-cache'):
    cache_dir.mkdir(parents=True, exist_ok=True)

  cache = {}
  coverage_rows, row_overlap, head_merged, worst_rows_out, spearman_rows = (
      [], [], [], [], [])
  permutation_rows = []
  results_store = []
  rng = np.random.default_rng(args.seed)

  for name, comparison, dirs in sweep:
    for direction in dirs:
      source_key = (name, direction, comparison.source_block,
                    comparison.source_recycle)
      target_key = (name, direction, comparison.target_block,
                    comparison.target_recycle)
      if source_key not in cache:
        cache[source_key] = get_snapshot(
            name, direction, comparison.source_block, comparison.source_recycle,
            ks, tmp_dir, args.rebuild_snapshots)
      if target_key not in cache:
        cache[target_key] = get_snapshot(
            name, direction, comparison.target_block, comparison.target_recycle,
            ks, tmp_dir, args.rebuild_snapshots)
      source_events, source_hashes = discover_config(
          name, comparison.source_block, comparison.source_recycle, direction,
          args.capture_root)
      target_events, target_hashes = discover_config(
          name, comparison.target_block, comparison.target_recycle, direction,
          args.capture_root)
      analysis = analyse_comparison(
          name, direction, comparison, cache[source_key], cache[target_key], ks,
          args.permutations, rng)
      if analysis is None:
        print(f'  skip {name}/{direction}/b{comparison.source_block}'
              f'r{comparison.source_recycle}: no matched rows', flush=True)
        continue
      coverage_rows.append(coverage_row(
          name, direction, comparison, source_events, target_events,
          source_hashes, target_hashes, cache[source_key], cache[target_key],
          analysis['matched'], analysis['misaligned']))
      results_store.append(analysis)
      for item in analysis['per_k']:
        row_overlap.append(row_overlap_record(item, 'main'))
        row_overlap.append(row_overlap_record(item, 'sensitive'))
        for epsilon in (EPS_MAIN, EPS_SENSITIVE):
          record = dict(item['identity'])
          record['epsilon'] = epsilon
          record.update(item['per_threshold'][epsilon]['merged'])
          record['from_b'], record['from_r'] = (
              record.pop('source_block'), record.pop('source_recycle'))
          record['to_b'], record['to_r'] = (
              record.pop('target_block'), record.pop('target_recycle'))
          head_merged.append(record)
        for stratum, worst in [('all', item['worst'])] + [
            (str(h), value) for h, value in item['worst_per_head'].items()]:
          record = dict(worst)
          record.update(item['identity'])
          record['stratum'] = stratum
          record['from_b'], record['from_r'] = (
              record.pop('source_block'), record.pop('source_recycle'))
          record['to_b'], record['to_r'] = (
              record.pop('target_block'), record.pop('target_recycle'))
          worst_rows_out.append(record)
        for stratum, rho in list(item['rho_per_head'].items()) + [
            ('all', item['rho_pooled'])]:
          spearman_rows.append(dict(
              **identity_record(item['identity']), stratum=stratum,
              n=int(np.count_nonzero(analysis['flat']['h'] == stratum))
              if stratum != 'all' else analysis['flat']['rows'],
              rho=rho, status='ok' if rho is not None else 'na_constant_or_short'))
        print(f'  {name}/{direction}/b{comparison.source_block}'
              f'r{comparison.source_recycle}->b{comparison.target_block}'
              f'r{comparison.target_recycle}: rows={item["worst"]["rows"]} '
              f'K={item["identity"]["k"]} '
              f'jaccard={item["per_threshold"][EPS_MAIN]["rows"]["jaccard"]}',
              flush=True)
      # permutation control (main Ks, both thresholds) --------------------
      for k in ks:
        if k not in MAIN_KS:
          continue
        item = next(x for x in analysis['per_k'] if x['identity']['k'] == k)
        flat = analysis['flat']
        for epsilon in (EPS_MAIN, EPS_SENSITIVE):
          source_bad = flat['source_eps'][k] > epsilon
          target_bad = flat['target_eps'][k] > epsilon
          for stratum, labels in (
              ('per_head', flat['h']), ('all', np.zeros_like(flat['h']))):
            observed, summary, p_value = permutation_control(
                source_bad, target_bad, labels, args.permutations, rng)
            permutation_rows.append(dict(
                **identity_record(item['identity']), epsilon=epsilon,
                stratum=stratum,
                permutations=args.permutations, seed=args.seed,
                rows=observed['rows'], source_bad=observed['source_bad'],
                target_bad=observed['target_bad'], both=observed['both'],
                jaccard=observed['jaccard'], recall=observed['recall'],
                precision=observed['precision'],
                null_jaccard_median=summary['jaccard']['median'],
                null_jaccard_low=summary['jaccard']['low'],
                null_jaccard_high=summary['jaccard']['high'],
                null_recall_median=summary['recall']['median'],
                null_precision_median=summary['precision']['median'],
                p_value_jaccard=p_value))
      # release the heavy per-comparison arrays before the next comparison
      analysis.pop('flat', None)
      analysis.pop('matched', None)
      analysis.pop('shared', None)

  write_csv(output / 'row_overlap.csv', ROW_OVERLAP_FIELDS, row_overlap)
  write_csv(output / 'head_merged_overlap.csv', HEAD_MERGED_FIELDS, head_merged)
  write_csv(output / 'worst_fraction_overlap.csv', WORST_FIELDS, worst_rows_out)
  write_csv(output / 'spearman.csv', SPEARMAN_FIELDS, spearman_rows)
  write_csv(output / 'permutation.csv', PERM_FIELDS, permutation_rows)
  write_csv(output / 'coverage.csv', COVERAGE_FIELDS, coverage_rows)

  check = None if args.no_check else reproduction_check(results_store)
  target_by_group = {}
  for (name, direction, block, recycle), rows in cache.items():
    if block == TARGET_BLOCK and recycle == TARGET_RECYCLE:
      target_by_group[(name, direction)] = rows
  mass_check = None if args.no_check else mass_reproduction_check(
      target_by_group, ks)
  full_k_checks = {
      f'{name}/{direction}': full_k_reconstruction_check(rows)
      for (name, direction), rows in target_by_group.items()
  }
  reproduction = dict(overlap=check, mass=mass_check)
  with (output / 'reproduction_check.json').open('w') as handle:
    json.dump(reproduction, handle, indent=2, sort_keys=True, default=str)
    handle.write('\n')

  frozen_checks = {}
  for name in sorted({row['input'] for row in coverage_rows}):
    for direction in sorted({row['direction'] for row in coverage_rows}):
      _, hashes = discover_config(name, TARGET_BLOCK, TARGET_RECYCLE, direction,
                                  args.capture_root)
      frozen_checks[f'{name}/{direction}'] = verify_target_against_frozen(
          name, direction, hashes)
  sources = dict(
      capture_root=str(args.capture_root), frozen_root=str(FROZEN_CAPTURE_ROOT),
      target_block=TARGET_BLOCK, target_recycle=TARGET_RECYCLE,
      ks=list(ks), eps_thresholds=[EPS_MAIN, EPS_SENSITIVE],
      worst_fraction=WORST_FRACTION, permutations=args.permutations,
      seed=args.seed,
      comparisons=[
          dict(input=row['input'], direction=row['direction'],
               transfer=row['transfer'], source_block=row['source_block'],
               source_recycle=row['source_recycle'],
               target_block=row['target_block'],
               target_recycle=row['target_recycle'],
               source_hash=row['source_hash'], target_hash=row['target_hash'],
               source_manifest=row['source_manifest'],
               target_manifest=row['target_manifest'])
          for row in coverage_rows
      ],
      frozen_target_hash_checks=frozen_checks,
  )
  with (output / 'sources.json').open('w') as handle:
    json.dump(sources, handle, indent=2, sort_keys=True)
    handle.write('\n')

  environment = dict(
      platform=platform.platform(), python=sys.version,
      numpy=np.__version__,
      variables={key: os.environ.get(key) for key in
                 ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MPLCONFIGDIR')},
  )
  summary = dict(
      experiment=1, scope='offline diagnostic (not a kernel accuracy gate)',
      ks=list(ks), main_ks=list(MAIN_KS), eps_main=EPS_MAIN,
      eps_sensitive=EPS_SENSITIVE, worst_fraction=WORST_FRACTION,
      permutations=args.permutations, seed=args.seed,
      comparisons=len(coverage_rows), elapsed_seconds=time.time() - started,
      environment=environment, reproduction_check=reproduction,
      frozen_target_hash_checks=frozen_checks,
      full_k_reconstruction=full_k_checks,
      outputs={
          'row_overlap': 'row_overlap.csv',
          'head_merged_overlap': 'head_merged_overlap.csv',
          'worst_fraction_overlap': 'worst_fraction_overlap.csv',
          'spearman': 'spearman.csv', 'permutation': 'permutation.csv',
          'coverage': 'coverage.csv', 'sources': 'sources.json',
          'reproduction_check': 'reproduction_check.json',
      },
  )
  with (output / 'run_summary.json').open('w') as handle:
    json.dump(summary, handle, indent=2, sort_keys=True, default=str)
    handle.write('\n')

  if not args.no_plot:
    maybe_plot(output)
  if check and check.get('status') == 'ok' and check.get('worst_abs_delta', 0) > 1e-9:
    print(f'WARNING: reproduction mismatch vs existing overlap: '
          f'worst_abs_delta={check["worst_abs_delta"]}', file=sys.stderr)
  print(f'{len(coverage_rows)} comparisons, {len(row_overlap)} overlap rows, '
        f'{len(permutation_rows)} permutation rows, '
        f'{time.time() - started:.1f}s -> {output}', flush=True)
  return 0


def maybe_plot(output):
  """Plot in-process if matplotlib is importable, else via the analysis venv."""
  try:
    import topk_exp1_plot  # noqa: PLC0415
    topk_exp1_plot.plot_all(output)
    print(f'wrote curves to {output}', flush=True)
    return
  except Exception as exc:  # pragma: no cover - depends on environment
    reason = f'{type(exc).__name__}: {exc}'
  if not PLOT_PYTHON.exists():
    print(f'plotting skipped (no matplotlib): {reason}', file=sys.stderr)
    return
  plot_script = _HERE / 'topk_exp1_plot.py'
  env = dict(os.environ)
  env.setdefault('MPLCONFIGDIR', str(_WS_TMP / 'mplcache'))
  env.setdefault('TMPDIR', str(_WS_TMP / 'scratch'))
  env.setdefault('XDG_CACHE_HOME', str(_WS_TMP / 'xdg-cache'))
  result = subprocess.run(
      [str(PLOT_PYTHON), str(plot_script), str(output)],
      env=env, capture_output=True, text=True,
  )
  if result.returncode != 0:
    print(f'plotting via analysis venv failed: {result.stderr.strip()}',
          file=sys.stderr)
  else:
    print(f'wrote curves to {output}', flush=True)


if __name__ == '__main__':
  raise SystemExit(main())
