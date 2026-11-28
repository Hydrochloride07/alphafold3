"""Experiment 4: can the previous recycle predict which tiles must fall back?

Read-only reuse of the frozen FP64 reference semantics: ``verify.py`` +
``accuracy_gate.py`` + ``topk_shared.py`` (owner worker 2; imported, never
edited).  Only new files are created.  Nothing in ``data/`` or any baseline is
modified.

Question (plan ``analysis/triattn/topk-five-hypotheses.md`` section 4)
---------------------------------------------------------------------
Experiment 1 measures whether *bad rows* keep their identity across recycles.
Experiment 4 measures, at a fixed fallback budget, how much a *history-only*
tile policy reduces the output error of the fixed experiment-2 sparse output
(``K`` in {16, 64}, compensation ``mean_comp`` = ``U + eps * mean(V)``).

Definitions
-----------
* A *row* is ``(i, head, query)``; a *tile* is a ``Q128 x K64`` block of the
  stored ``...qhc`` layout.  The physical cost unit is one executed PV block,
  identical to experiment 3.
* The **sparse baseline** is top-``K`` valid keys per row, ``mean_comp`` output,
  BF16 write-back (the exact experiment-2 semantics).
* A tile is **protected** if at least one of its query rows has a sparse
  per-row max-abs error above the frozen group ``max_abs`` threshold.
* The three policies only see *history* (an earlier recycle of the same block).
  They are ranked by their score, ties by the smaller global tile index, and
  tiles are fallen back to **dense** greedily until the *added PV-block cost*
  reaches the budget ``rho`` in {1, 5, 10, 25}% of the input's dense block
  total.  The target-round error is used **only** for protection labels, the
  oracle ranking and scoring, never to choose a policy's tiles.
* Cost constraints are shared by the three policies; a short tail stops before
  the next tile would overflow and reports the actual cost and the remaining
  budget.

Coverage
--------
Every query position is kept (padding included); the ending layout is used as
captured (no transpose); an all-masked ``i`` uses the broadcast ``mean(V)``
over the whole key axis.  Quality statistics exclude padding queries and
all-masked ``i``; output replay keeps them.

Because a tile owns a disjoint set of query rows inside one ``(i, head)``, the
per-``(i, head)`` relative L2 (``sqrt(sum of per-tile squared errors) / ||O||``)
and max-abs (maximum over per-tile maxima) reassemble exactly from per-tile
scalars.  A dense fallback is therefore computed once per tile and recombined
without a second replay pass.

Reality of the history
----------------------
The only available same-block earlier recycle is beta b16 r5 -> r10 (gap 5).
theta and demo have no earlier same-block recycle capture, so their policy path
is an explicit **dense** fallback and the full target gate still runs.  No
cross-block data is ever presented as cross-recycle.

Subcommands
-----------
``smoke``  tiny self-test on one frozen event (dense fallback passes the gate).
``run``    the full 30-event pipeline writing every deliverable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
  sys.path.insert(0, str(_HERE))

import accuracy_gate  # noqa: E402
import topk_shared as shared  # noqa: E402
import verify  # noqa: E402

QTILE, KTILE = 128, 64
METHOD = 'mean_comp'
KS = (16, 64)
BUDGETS = (0.01, 0.05, 0.10, 0.25)
INPUTS = ('theta', 'beta', 'demo')
DIRECTIONS = tuple(shared.DIRECTIONS)
STRATEGIES = ('head_risk', 'prev_tile_frac', 'hist_row_maxeps', 'oracle')
POLICIES = STRATEGIES  # oracle is the optimistic reference, not deployable

CAPTURE = accuracy_gate.CAPTURE
CANDIDATE = accuracy_gate.CANDIDATE
PROJECT_ROOT = _HERE.parents[2]
CAPTURE_ROOT = PROJECT_ROOT / 'data' / 'af3_capture'
TMP_ROOT = PROJECT_ROOT / 'tmp' / 'topk-exp4'
RESULT_ROOT = PROJECT_ROOT / 'analysis' / 'triattn' / 'results' / 'topk-five' / 'exp4'
FROZEN_BASELINE = shared.FROZEN_ACCURACY_BASELINE

# History catalog: input -> (block, recycle) -> frozen-root-relative attempt dir.
HISTORY = {
  'beta': {
      (16, 5): 'beta_trunk_offload/attempt-01',
  },
}
# Explicit cross-recycle gap for the deployable history (beta r5 -> r10).
HISTORY_GAP = {'beta': 5}
# theta/demo have no earlier same-block recycle capture (would need r9 -> r10).
R9_CAPTURE_INTERVAL = {'beta': 16, 'demo': 1, 'theta': 1}

STRATEGY_FIELDS = (
    'input', 'direction', 'i', 'head', 'qt', 'K',
    'n_rows', 'n_valid_rows', 'key_count', 'key_tiles_nonempty',
    'dense_blocks', 'sparse_blocks',
    'ss_dense', 'maxabs_dense', 'ss_sparse', 'maxabs_sparse',
    'protected', 'threshold_max_abs', 'group_relative_l2',
    'row_maxabs_max', 'row_maxabs_p95',
    'head_risk_score', 'prev_tile_frac_score', 'hist_row_maxeps_score',
    'oracle_score',
)
SELECTION_FIELDS = (
    'strategy', 'budget', 'K', 'input', 'direction',
    'tiles_total', 'tiles_selected', 'protected_tiles', 'selected_protected',
    'missed_protected', 'sparse_blocks', 'dense_blocks_total', 'executed_blocks',
    'total_pv_accesses', 'block_dense_fraction', 'sparse_pairs', 'dense_pairs',
    'executed_pairs', 'pair_dense_fraction', 'fallback_added', 'forced_added',
    'free_fallback', 'forced_added_pairs', 'budget_added', 'remaining',
    'tail_skipped',
)


def sha256_file(path):
  with Path(path).open('rb') as handle:
    return hashlib.file_digest(handle, 'sha256').hexdigest()


def hash_paths(paths):
  """SHA-256 of each path as ``(hashes, errors)``; missing files -> ``None``."""
  hashes, errors = {}, {}
  for path in sorted({Path(p) for p in paths}):
    try:
      hashes[str(path)] = sha256_file(path)
    except OSError as exc:
      hashes[str(path)] = None
      errors[str(path)] = str(exc)
  return hashes, errors


def history_input_paths(name):
  """All npz+sidecar paths of the earlier same-block recycle captures."""
  paths = []
  gap = history_gap(name)
  if gap is None:
    return paths
  for direction in DIRECTIONS:
    for event in load_history_events(name, 16, gap, direction):
      paths.append(event.path)
      paths.append(event.path.with_suffix('.json'))
  return paths


def write_csv(path, fieldnames, rows):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
      writer.writerow(row)


def percentile(values, q):
  values = np.asarray(values, dtype=np.float64)
  if not values.size:
    return None
  return float(np.quantile(values, q))


def _thresholds(path=FROZEN_BASELINE):
  """Frozen group (relative L2, max abs) thresholds keyed by (input, dir, mask)."""
  baseline = json.loads(Path(path).read_text(encoding='utf-8'))
  table = {}
  for group in baseline['groups']:
    worst = group['capture_worst']
    table[(group['input'], group['direction'], group['mask_group'])] = dict(
        relative_l2=min(0.01, 1.2 * worst['relative_l2']),
        max_abs=1.2 * worst['max_abs'],
    )
  return table


# --------------------------------------------------------------------------- #
# History loading (beta b16 r5 -> r10); theta/demo have no same-block history
# --------------------------------------------------------------------------- #
def history_gap(name):
  """Cross-recycle interval of the deployable history, or ``None`` if absent."""
  return HISTORY_GAP.get(name)


def load_history_events(name, block, recycle, direction):
  """Validated ``verify.Event`` list for one earlier same-block (block, recycle)."""
  catalog = HISTORY.get(name, {})
  if (block, recycle) not in catalog:
    raise ValueError(f'no same-block history capture for {name} b{block} r{recycle}')
  attempt = CAPTURE_ROOT / catalog[(block, recycle)]
  index = next(attempt.rglob('events.jsonl'))
  events = []
  for line in index.read_text().splitlines():
    entry = json.loads(line)
    sidecar = index.parent / entry['json']
    record = json.loads(sidecar.read_text())
    meta = record['metadata']
    if (meta.get('stage'), meta.get('operator')) != ('trunk', 'attention'):
      continue
    if meta.get('direction') != direction or meta.get('recycle') != recycle:
      continue
    if meta.get('layer') + 1 != block:
      continue
    if (meta.get('input_name') != name or meta.get('seed') != 1
        or meta.get('layout') != '...qhc'
        or meta.get('module_path') != f'trunk_pairformer/{verify.DIRECTIONS[direction]}'
        or not math.isfinite(meta['scale']) or meta['scale'] <= 0):
      raise ValueError(f'Unexpected history metadata: {sidecar}')
    path = index.parent / entry['npz']
    start, end = meta['chunk_start'], meta['chunk_end']
    events.append(verify.Event(
        path, record, hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        tuple(range(start, end)), meta['chunk_total'],
    ))
  events.sort(key=lambda event: event.indices[0])
  return events


def history_scalars(name, block, recycle, direction):
  """History-only per-tile risk scalars for the deployable policies.

  Returns ``(tile, head)``:
  * ``tile[(head, i, qt)]`` -> ``{K: {'max_eps','frac_bad'}}`` over the history
    tile's stored query rows, one entry per K in ``KS``.  ``max_eps`` is the
    maximum *continuous* row ``eps`` (the ``hist_row_maxeps`` policy);
    ``frac_bad`` is the ``eps > 0.5`` row fraction (the ``prev_tile_frac``
    policy).  These are distinct quantities on purpose.
  * ``head[(head)]`` -> row-averaged ``eps > 0.5`` fraction of the whole
    history head (the ``head_risk`` policy).
  """
  tile, head = {}, defaultdict(lambda: [0.0, 0])
  for event in load_history_events(name, block, recycle, direction):
    raw = shared.load_raw(event)
    meta = event.record['metadata']
    query, key, value, bias = shared.operands_from_raw(raw, meta)
    scale = float(meta['scale'])
    mask_batch = raw['mask']
    for local, i in enumerate(event.indices):
      qt = i // QTILE
      mask = mask_batch[local, 0, 0]
      keys = shared.valid_keys(mask)
      if not keys.size:
        continue
      for h in range(query.shape[2]):
        p = shared.head_probabilities(
            query[local][:, h], key[local][:, h], bias[h], mask, scale)[0]
        order = shared.support_order(p)
        for K in KS:
          kk = min(int(K), keys.size)
          pk = np.take_along_axis(p, order[:, :kk], axis=1)
          eps = 1.0 - pk.sum(axis=1)
          entry = tile.setdefault(
              (h, i, qt), {k: {'max_eps': 0.0, 'frac_bad': 0.0} for k in KS})
          entry[K]['max_eps'] = max(entry[K]['max_eps'], float(eps.max()))
          entry[K]['frac_bad'] = max(entry[K]['frac_bad'], float(
              (eps > shared.QUALITY_BAD_EPS).mean()))
          head[h][0] += float((eps > shared.QUALITY_BAD_EPS).sum())
          head[h][1] += int(eps.size)
  averaged = {h: (value[0] / value[1] if value[1] else 0.0)
              for h, value in head.items()}
  return tile, averaged


# --------------------------------------------------------------------------- #
# Target-round pass: per-tile dense/sparse scalars (exact recombination)
# --------------------------------------------------------------------------- #
def _tile_stats(row_ss, row_ma, valid_query, threshold, nqt):
  """Reshapes per-row scalars into per-tile sums, maxima and protection flags.

  All token axes here are exact multiples of ``QTILE`` (theta 128, beta 512,
  demo 2560), so a plain reshape is lossless; every query position (padding
  included) is kept.
  """
  ss = row_ss.reshape(nqt, QTILE).sum(axis=1)
  ma = row_ma.reshape(nqt, QTILE).max(axis=1)
  valid = valid_query.reshape(nqt, QTILE)
  ma_rows = row_ma.reshape(nqt, QTILE)
  prot = (valid & (ma_rows > threshold)).any(axis=1)
  return ss, ma, prot


def analyze_target(events, logger):
  """Streams the frozen target events and returns gate-ready tile scalars.

  Returns ``(heads, capture_rows, tiles, dense_blocks_total, sources)``.
  """
  thresholds = _thresholds()
  heads, tiles, capture_rows = {}, {}, []
  dense_blocks_total = defaultdict(int)
  sources = {}
  for index, event in enumerate(events, 1):
    meta = event.record['metadata']
    name, direction = meta['input_name'], meta['direction']
    sources[str(event.path)] = verify.sha256(event.path)
    raw = shared.load_raw(event)
    query, key, value, bias = shared.operands_from_raw(raw, meta)
    scale = float(meta['scale'])
    mask_batch = raw['mask']
    captured = verify.decode_bfloat16(raw['result'])
    n = query.shape[1]
    nqt = n // QTILE
    head_count = query.shape[2]
    for local, i in enumerate(event.indices):
      mask = mask_batch[local, 0, 0]
      keys = shared.valid_keys(mask)
      nk = int(keys.size)
      valid_query = np.asarray(mask, dtype=bool)
      group = 'has_keys' if nk else 'all_masked'
      thr = thresholds[(name, direction, group)]
      for head in range(head_count):
        captured_head = captured[local][:, head]
        head_key = (name, direction, i, head)
        if nk == 0:
          mean_all = value[local][:, head].astype(np.float64).mean(axis=0)
          ref = np.broadcast_to(mean_all, (n, 32)).copy()
          heads[head_key] = dict(
              ref_norm=float(np.linalg.norm(ref)), mask_group=group, key_count=0,
              qt_count=nqt, threshold_max_abs=thr['max_abs'],
              threshold_relative_l2=thr['relative_l2'],
              source_event=str(event.path),
          )
          capture_rows.append(_capture_row(
              name, direction, event.path, i, head, group,
              shared.row_errors(ref, captured_head)))
          dense = shared.bf16_round(ref)
          dense_err = np.abs(dense - ref)
          ss_d, ma_d, _ = _tile_stats(
              (dense_err ** 2).sum(axis=1), dense_err.max(axis=1),
              valid_query, thr['max_abs'], nqt)
          for K in KS:
            for qt in range(nqt):
              tiles[(K, name, direction, i, head, qt)] = dict(
                  ss_dense=float(ss_d[qt]), maxabs_dense=float(ma_d[qt]),
                  ss_sparse=float(ss_d[qt]), maxabs_sparse=float(ma_d[qt]),
                  protected=False, added_blocks=0, dense_blocks=0,
                  dense_pairs=0, sparse_pairs=0, oracle_score=float(ma_d[qt]))
          continue
        p, valid = shared.head_probabilities(
            query[local][:, head], key[local][:, head], bias[head], mask, scale)
        vv = value[local][valid][:, head].astype(np.float64)
        ref = p @ vv
        heads[head_key] = dict(
            ref_norm=float(np.linalg.norm(ref)), mask_group=group, key_count=nk,
            qt_count=nqt, threshold_max_abs=thr['max_abs'],
            threshold_relative_l2=thr['relative_l2'],
            source_event=str(event.path),
        )
        capture_rows.append(_capture_row(
            name, direction, event.path, i, head, group,
            shared.row_errors(ref, captured_head)))
        key_tile_of = (valid // KTILE).astype(np.int64)
        nonempty = int(np.unique(key_tile_of).size)
        for qt in range(nqt):
          if bool(valid_query[qt * QTILE:(qt + 1) * QTILE].any()):
            dense_blocks_total[(name, direction)] += nonempty
        dense = shared.bf16_round(ref)
        dense_err = np.abs(dense - ref)
        ss_d, ma_d, _ = _tile_stats(
            (dense_err ** 2).sum(axis=1), dense_err.max(axis=1),
            valid_query, thr['max_abs'], nqt)
        order = shared.support_order(p)
        outputs = shared.support_outputs(p, vv, ks=KS)
        for K in KS:
          sparse = shared.bf16_round(outputs[K]['mean_comp'])
          sparse_err = np.abs(sparse - ref)
          ss_s, ma_s, prot = _tile_stats(
              (sparse_err ** 2).sum(axis=1), sparse_err.max(axis=1),
              valid_query, thr['max_abs'], nqt)
          kk = min(int(K), nk)
          need = np.zeros(nqt, dtype=np.int64)
          union_keys = np.zeros(nqt, dtype=np.int64)
          if kk:
            for qt in range(nqt):
              sel = order[qt * QTILE:(qt + 1) * QTILE, :kk]
              tiles_needed = np.unique(key_tile_of[sel])
              need[qt] = tiles_needed.size
              union_keys[qt] = int(np.isin(key_tile_of, tiles_needed).sum())
          for qt in range(nqt):
            rows_qt = valid_query[qt * QTILE:(qt + 1) * QTILE]
            nrows = int(rows_qt.sum())
            has_query = nrows > 0
            added = int(nonempty - need[qt]) if has_query else 0
            # Element-level PV work (query x key pairs) at the executed tiles;
            # ``dense_pairs`` uses all valid keys, ``sparse_pairs`` only the keys
            # inside the needed key tiles (both in the same key units).
            dense_pairs = nrows * nk
            sparse_pairs = nrows * int(union_keys[qt]) if has_query else 0
            tiles[(K, name, direction, i, head, qt)] = dict(
                ss_dense=float(ss_d[qt]), maxabs_dense=float(ma_d[qt]),
                ss_sparse=float(ss_s[qt]), maxabs_sparse=float(ma_s[qt]),
                protected=bool(prot[qt]), added_blocks=added,
                dense_blocks=nonempty if has_query else 0,
                dense_pairs=dense_pairs, sparse_pairs=sparse_pairs,
                oracle_score=float(ma_s[qt]),
            )
    logger(f'[{index}/{len(events)}] {event.path.name}: {len(event.indices)} i')
  return heads, capture_rows, tiles, dict(dense_blocks_total), sources


def _capture_row(name, direction, path, i, head, group, metrics):
  row = dict(input=name, direction=direction, source_event=str(path), i=i,
             head=head, mask_group=group, comparison=CAPTURE)
  row.update(metrics)
  return row


# --------------------------------------------------------------------------- #
# History-only policies, budget-balanced selection, and exact recombination
# --------------------------------------------------------------------------- #
def _tile_id(key):
  _, _, _, i, head, qt = key
  return (i, head, qt)


def rank_tiles(keys, scores):
  """Global tile order: score descending, ties by smaller (i, head, qt)."""
  return sorted(keys, key=lambda key: (-scores[key], _tile_id(key)))


def recombine(heads, tiles, selected, K, name, direction):
  """Gate-ready candidate rows; selected (protected) tiles use the dense value.

  Per ``(i, head)``: relative L2 = sqrt(sum_q ss) / ||O||, max-abs = max_q ma.
  Tiles not present use the sparse scalars.
  """
  rows = []
  group_by_head = defaultdict(list)
  for key, tile in tiles.items():
    if key[0] != K or key[1] != name or key[2] != direction:
      continue
    head_key = key[1:5]
    group_by_head[head_key].append(key)
  chosen = set(selected)
  for head_key, tile_keys in sorted(group_by_head.items()):
    name_, direction_, i, head = head_key
    info = heads[head_key]
    ss = 0.0
    ma = 0.0
    for key in tile_keys:
      tile = tiles[key]
      if key in chosen:
        ss += tile['ss_dense']
        ma = max(ma, tile['maxabs_dense'])
      else:
        ss += tile['ss_sparse']
        ma = max(ma, tile['maxabs_sparse'])
    ref_norm = info['ref_norm']
    if ref_norm:
      relative_l2 = math.sqrt(ss) / ref_norm
    else:
      relative_l2 = 0.0 if ss == 0.0 else None
    rows.append(dict(
        input=name_, direction=direction_, source_event=info['source_event'],
        i=i, head=head,
        comparison=CANDIDATE, relative_l2=relative_l2, max_abs=ma,
        mask_group=info['mask_group'], nonfinite_count=0,
        worst_query=-1, worst_channel=-1,
    ))
  return rows


def _strategy_scores(name, direction, K, tiles, history_tile, history_head):
  """History-only tile scores for one input/direction/K (oracle is separate)."""
  scores = {'head_risk': {}, 'prev_tile_frac': {}, 'hist_row_maxeps': {},
            'oracle': {}}
  head_bad = {h: history_head.get(h, 0.0) for h in range(4)}
  present_heads = sorted({key[4] for key in tiles
                          if key[0] == K and key[1] == name and key[2] == direction})
  for key in tiles:
    if key[0] != K or key[1] != name or key[2] != direction:
      continue
    _, _, _, i, head, qt = key
    tile = tiles[key]
    scores['oracle'][key] = tile['oracle_score']
    if history_tile is None:
      # No same-block earlier recycle: zero history signal (dense fallback path
      # is applied separately and the whole input is still gated).
      scores['head_risk'][key] = 0.0
      scores['prev_tile_frac'][key] = 0.0
      scores['hist_row_maxeps'][key] = 0.0
      continue
    hist = history_tile.get((head, i, qt))
    scores['head_risk'][key] = head_bad.get(head, 0.0)
    if hist is None:
      scores['prev_tile_frac'][key] = 0.0
      scores['hist_row_maxeps'][key] = 0.0
    else:
      scores['prev_tile_frac'][key] = hist[K]['frac_bad']
      scores['hist_row_maxeps'][key] = hist[K]['max_eps']
  return scores, present_heads



def _sparse_blocks(tile):
  """PV blocks the raw top-K support must execute for this tile."""
  return tile['dense_blocks'] - tile['added_blocks']


def _max_affordable(cost_of, budget_blocks):
  """Largest added-block total reachable by cheapest-first packing (ties global).

  A common, strategy-independent cost target: every strategy is padded to this
  total, so they are compared at equal executed-PV-block cost.
  """
  total = 0
  for key in sorted(cost_of, key=lambda k: (cost_of[k], _tile_id(k))):
    cost = cost_of[key]
    if total + cost <= budget_blocks:
      total += cost
  return total


def _balance_fill(selected, selected_set, paid_pool, target_added, cost_of):
  """Pads a partial selection to ``target_added`` with cheapest tiles first."""
  added = sum(cost_of[key] for key in selected)
  for key in sorted(paid_pool, key=lambda k: (cost_of[k], _tile_id(k))):
    if key in selected_set:
      continue
    cost = cost_of[key]
    if added + cost > target_added:
      continue
    selected.append(key)
    selected_set.add(key)
    added += cost
  return added


def _select_for_input(name, direction, K, tiles, history_tile, history_head,
                      strategy, budget, dense_blocks_total):
  """Tile selection and honest PV-block accounting for one configuration.

  Returns ``(selected, stats)``.  ``stats`` reports total executed PV blocks,
  the dense fraction, the fallback blocks added on top of the raw sparse
  support, and the fixed (unbudgeted) dense cost of inputs that have no
  same-block earlier recycle (theta, demo).  Tiles whose top-K union already
  spans every non-empty key tile fall back for *zero* added blocks; that is
  reported as ``free_fallback`` and never claimed as sparse savings.

  A tile's *paid* cost is ``added_blocks = dense_blocks - sparse_blocks``; the
  budget is ``floor(rho * dense_blocks_total)`` added blocks.  Every strategy is
  padded to the same reachable added-block total so they are compared at equal
  cost.
  """
  keys = [key for key in tiles
          if key[0] == K and key[1] == name and key[2] == direction]
  dense_total = dense_blocks_total[(name, direction)]
  sparse_total = sum(_sparse_blocks(tiles[key]) for key in keys)
  budget_added = math.floor(budget * dense_total)
  dense_keys = [key for key in keys if tiles[key]['dense_blocks'] > 0]
  free_keys = [key for key in dense_keys if tiles[key]['added_blocks'] == 0]
  paid_keys = [key for key in dense_keys if tiles[key]['added_blocks'] > 0]
  cost_of = {key: tiles[key]['added_blocks'] for key in dense_keys}

  if strategy == 'sparse_none':
    selected, added, forced, free = [], 0, 0, 0
  elif strategy == 'dense_all':
    selected = list(dense_keys)
    added = sum(cost_of[key] for key in selected)
    forced = added
    free = len(free_keys)
  elif history_tile is None:
    # theta / demo: no same-block earlier recycle -> explicit dense fallback.
    # This applies to the deployable strategies *and* the oracle, so the oracle
    # gap measures tile ranking, not history availability.  The cost is real and
    # reported as ``forced_added`` rather than hidden inside ``remaining_blocks``.
    selected = list(dense_keys)
    added = sum(cost_of[key] for key in selected)
    forced = added
    free = len(free_keys)
  else:
    scores, _ = _strategy_scores(name, direction, K, tiles, history_tile, history_head)
    target_added = _max_affordable(cost_of, budget_added)
    ordered = rank_tiles(paid_keys, scores[strategy])
    selected = list(free_keys)
    selected_set = set(selected)
    added, tail = 0, 0
    for key in ordered:
      if key in selected_set:
        continue
      cost = cost_of[key]
      if added + cost > target_added:
        tail += 1
        continue
      selected.append(key)
      selected_set.add(key)
      added += cost
    added = _balance_fill(selected, selected_set, paid_keys, target_added, cost_of)
    forced, free = 0, len(free_keys)

  selected_set = set(selected)
  executed = sparse_total + added
  pair_sparse = sum(tiles[key]['sparse_pairs'] for key in keys)
  pair_dense = sum(tiles[key]['dense_pairs'] for key in keys)
  pair_executed = sum(
      tiles[key]['dense_pairs'] if key in selected_set else tiles[key]['sparse_pairs']
      for key in keys)
  pair_forced = sum(
      tiles[key]['dense_pairs'] - tiles[key]['sparse_pairs']
      for key in dense_keys if history_tile is None and key in selected_set)
  stats = dict(
      strategy=strategy, budget=budget, K=K, input=name, direction=direction,
      tiles_total=len(keys), tiles_selected=len(selected),
      sparse_blocks=sparse_total, dense_blocks_total=dense_total,
      executed_blocks=executed, total_pv_accesses=executed,
      block_dense_fraction=(executed / dense_total if dense_total else 0.0),
      sparse_pairs=pair_sparse, dense_pairs=pair_dense, executed_pairs=pair_executed,
      pair_dense_fraction=(pair_executed / pair_dense if pair_dense else 0.0),
      fallback_added=added, forced_added=forced, free_fallback=free,
      forced_added_pairs=pair_forced,
      budget_added=budget_added, remaining=budget_added - added,
      tail_skipped=locals().get('tail', 0),
  )
  return selected, stats


def run_configuration(name, direction, K, tiles, heads, history_tile,
                      history_head, strategy, budget, dense_blocks_total):
  """Selects, recombines, and returns one gate-scorable configuration."""
  selected, stats = _select_for_input(
      name, direction, K, tiles, history_tile, history_head, strategy, budget,
      dense_blocks_total)
  candidate = recombine(heads, tiles, set(selected), K, name, direction)
  keys = [key for key in tiles
          if key[0] == K and key[1] == name and key[2] == direction]
  protected = sum(1 for key in keys if tiles[key]['protected'])
  selected_protected = sum(1 for key in selected if tiles[key]['protected'])
  stats.update(
      protected_tiles=protected, selected_protected=selected_protected,
      missed_protected=protected - selected_protected,
  )
  return candidate, stats


# --------------------------------------------------------------------------- #
# Strategy set, gate evaluation, and deliverables
# --------------------------------------------------------------------------- #
STRATEGY_NOTE = {
    'dense_all': 'all non-empty tiles fallen back (dense reference)',
    'sparse_none': 'no fallback (raw top-K mean_comp baseline)',
    'head_risk': 'rank by history (direction, head) bad-row fraction',
    'prev_tile_frac': 'rank by previous-recycle same-tile bad-row fraction',
    'hist_row_maxeps': 'rank by previous-recycle same-tile maximum row eps',
    'oracle': 'rank by the target round maximum row abs error (evaluation only)',
}


def gate_report(capture_rows, candidate_rows, hashes, baseline_path=FROZEN_BASELINE):
  """Runs ``accuracy_gate.evaluate`` on the union of capture and candidate rows."""
  rows = capture_rows + candidate_rows
  baseline = json.loads(Path(baseline_path).read_text(encoding='utf-8'))
  return accuracy_gate.evaluate(rows, hashes, baseline)


def gate_scope_report(gate, name, direction):
  """Extracts the per-input/direction violation summary from a full gate result."""
  violations = 0
  worst_rel = 0.0
  worst_abs = 0.0
  for group in gate.get('groups', []):
    if group['input'] != name or group['direction'] != direction:
      continue
    violations += len(group['violations'])
    for metric, key in (('relative_l2', 'worst_rel_l2'), ('max_abs', 'worst_max_abs')):
      stat = group['metrics'].get(metric, {})
      worst = stat.get('worst')
      if worst is not None:
        value = worst[metric]
        if metric == 'relative_l2':
          worst_rel = max(worst_rel, value)
        else:
          worst_abs = max(worst_abs, value)
  return violations, worst_rel, worst_abs


def aggregate_rows(name, direction, K, tiles):
  rows = []
  for key, tile in sorted(tiles.items()):
    if key[0] != K or key[1] != name or key[2] != direction:
      continue
    _, _, _, i, head, qt = key
    rows.append(dict(
        input=name, direction=direction, i=i, head=head, qt=qt, K=K,
        ss_dense=tile['ss_dense'], maxabs_dense=tile['maxabs_dense'],
        ss_sparse=tile['ss_sparse'], maxabs_sparse=tile['maxabs_sparse'],
        protected=int(tile['protected']), added_blocks=tile['added_blocks'],
        dense_blocks=tile['dense_blocks'], dense_pairs=tile['dense_pairs'],
        sparse_pairs=tile['sparse_pairs'], oracle_score=tile['oracle_score'],
    ))
  return rows


def _logger(path):
  handle = path.open('w', encoding='utf-8')

  def log(message):
    print(message, flush=True)
    handle.write(message + '\n')
    handle.flush()
  return log, handle


def collect_history(name, direction):
  """History tile/head scalars, or ``(None, {})`` when no same-block capture."""
  if history_gap(name) is None:
    return None, {}
  tile, head = history_scalars(name, 16, history_gap(name), direction)
  return tile, head


def config_integrity(capture_rows, candidate_rows, event_hashes, expected_keys,
                     inputs_unchanged=True, logger=None):
  """Formal per-configuration checks: unique keys, coverage, hashes, finiteness.

  Returns ``(gate, report)``.  ``expected_keys`` is the frozen 10,400-row
  ``((input, direction, source_event, i, head), comparison)`` set built from the
  replayed events, so every configuration must reproduce 5,200
  ``capture_vs_fp64`` + 5,200 ``candidate_vs_fp64`` unique error records and the
  gate must accept the frozen source/baseline hashes.
  """
  rows = capture_rows + candidate_rows
  keys = {(r['input'], r['direction'], r['source_event'], r['i'], r['head'],
           r['comparison']) for r in rows}
  if expected_keys is None:
    expected_keys = keys
  reasons = accuracy_gate.integrity_errors(
      rows, expected_keys, failures=[], inputs_unchanged=inputs_unchanged)
  nonfinite = sum(1 for r in rows if r.get('nonfinite_count'))
  coverage = defaultdict(int)
  for r in rows:
    coverage[r['comparison']] += 1
  if len(keys) != len(rows):
    reasons.append('duplicate or unexpected metric rows')
  if coverage.get(accuracy_gate.CAPTURE, 0) != 5200:
    reasons.append('capture row count is not 5,200')
  if coverage.get(accuracy_gate.CANDIDATE, 0) != 5200:
    reasons.append('candidate row count is not 5,200')
  if nonfinite:
    reasons.append('nonfinite output')
  gate = gate_report(capture_rows, candidate_rows, event_hashes)
  report = dict(
      unique_records=len(keys), record_rows=len(rows),
      capture_rows=coverage.get(accuracy_gate.CAPTURE, 0),
      candidate_rows=coverage.get(accuracy_gate.CANDIDATE, 0),
      nonfinite=nonfinite, hash_count=len(event_hashes),
      inputs_unchanged=bool(inputs_unchanged),
      integrity_reasons=list(reasons),
      expected_keys=len(expected_keys),
  )
  if logger is not None:
    logger(f'integrity: unique={report["unique_records"]} capture={report["capture_rows"]} '
           f'candidate={report["candidate_rows"]} nonfinite={nonfinite} '
           f'hashes={report["hash_count"]} reasons={reasons}')
  return gate, report


def run_configs(tiles, heads, dense_blocks_total, history, event_hashes,
                capture_rows, expected_keys, inputs_unchanged, logger):
  """Builds every configuration, scores the full gate, returns rows + gates."""
  selection_rows, gate_results, integrity_results = [], {}, {}
  candidate_cache = {}
  # (K, strategy, budget-or-None).  Budgets apply to the four ranked strategies.
  ranked = ('head_risk', 'prev_tile_frac', 'hist_row_maxeps', 'oracle')
  plan = []
  for K in KS:
    plan.append((K, 'dense_all', None))
    plan.append((K, 'sparse_none', None))
    for strategy in ranked:
      for budget in BUDGETS:
        plan.append((K, strategy, budget))
  for K, strategy, budget in plan:
    label = f'K{K}|{strategy}|' + ('none' if budget is None else f'{budget:.2f}')
    candidates = []
    for name in INPUTS:
      for direction in DIRECTIONS:
        history_tile, history_head = history[name][direction]
        eff_budget = 0.0 if budget is None else budget
        candidate, row = run_configuration(
            name, direction, K, tiles, heads, history_tile, history_head,
            strategy, eff_budget, dense_blocks_total)
        row['budget'] = '' if budget is None else budget
        candidates.extend(candidate)
        selection_rows.append(row)
        candidate_cache[(label, name, direction)] = candidate
    gate, integrity = config_integrity(
        capture_rows, candidates, event_hashes, expected_keys, inputs_unchanged)
    scope = {f'{name}/{direction}': gate_scope_report(gate, name, direction)
             for name in INPUTS for direction in DIRECTIONS}
    gate_results[label] = dict(status=gate['status'], passed=gate['passed'],
                               violation_count=gate['violation_count'], scope=scope)
    integrity_results[label] = integrity
    logger(f'gate {label}: {gate["status"]} violations={gate["violation_count"]} '
           f'integrity_reasons={integrity["integrity_reasons"]}')
  return selection_rows, gate_results, integrity_results, candidate_cache


def verify_full_coverage(capture_rows, candidate_rows, event_hashes,
                         expected_keys, inputs_unchanged, logger):
  """Asserts the formal 10,400-unique-row coverage on the raw sparse baseline."""
  gate, report = config_integrity(
      capture_rows, candidate_rows, event_hashes, expected_keys, inputs_unchanged)
  if report['unique_records'] != 10400 or report['capture_rows'] != 5200 \
      or report['candidate_rows'] != 5200:
    raise ValueError('formal row coverage is not 5,200 capture + 5,200 candidate')
  return gate


# --------------------------------------------------------------------------- #
# Plots (PIL only; no matplotlib needed) and summaries
# --------------------------------------------------------------------------- #
def _plot(path, panels):
  from PIL import Image, ImageDraw

  width = 1200
  height = 120 + 260 * len(panels)
  image = Image.new('RGB', (width, height), (255, 255, 255))
  draw = ImageDraw.Draw(image)
  fg, grid = (20, 20, 20), (220, 220, 220)
  colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]
  for pi, panel in enumerate(panels):
    x0, y0, x1, y1 = 90, 60 + pi * 260, width - 60, 60 + pi * 260 + 190
    draw.rectangle([x0, y0, x1, y1], outline=fg)
    for frac in (0.25, 0.5, 0.75):
      y = y0 + (y1 - y0) * frac
      draw.line([x0, y, x1, y], fill=grid)
    draw.text((x0, y0 - 16), panel['title'], fill=fg)
    draw.text(((x0 + x1) / 2 - 30, y1 + 12), panel['xlabel'], fill=fg)
    draw.text((x0 - 60, y0 - 16), panel['ylabel'], fill=fg)
    xs = panel['xs']
    ymax = max([max(v) for v in panel['series'].values()] + [1e-12])
    xmin, xmax = min(xs), max(xs)
    for si, (label, ys) in enumerate(panel['series'].items()):
      pts = []
      for x, y in zip(xs, ys):
        px = x0 + (x1 - x0) * ((x - xmin) / (xmax - xmin) if xmax > xmin else 0.5)
        py = y1 - (y1 - y0) * min(max(y / ymax, 0.0), 1.0)
        pts.append((px, py))
      color = colors[si % len(colors)]
      if len(pts) > 1:
        draw.line(pts, fill=color, width=2)
      for px, py in pts:
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)
      draw.line([(x0 + 8, y0 + 8 + si * 14), (x0 + 28, y0 + 8 + si * 14)],
                fill=color, width=3)
      draw.text((x0 + 32, y0 + 2 + si * 14), label, fill=fg)
  image.save(path)
  return path


def _storage_cost(selection_rows, tiles):
  """Per-tile scalar carry cost for one cross-recycle transfer (bytes)."""
  cells = {}
  for key in tiles:
    K, name, direction, i, head, qt = key
    if name == 'beta' and direction in DIRECTIONS and K == 64:
      cells.setdefault((name, direction), set()).add((head, i, qt))
  rows = []
  for (name, direction), keys in sorted(cells.items()):
    n = len(keys)
    rows.append(dict(input=name, direction=direction, tile_scalars=n,
                     fp32_bytes=n * 4, fp16_bytes=n * 2, int8_bytes=n * 1,
                     packed_1bit_bytes=(n + 7) // 8))
  return rows


def _strategy_metrics(selection_rows, gate_results):
  """Aggregates selection + gate scope into per-(K, strategy, budget) metrics."""
  scope_rows = {}
  for label, result in gate_results.items():
    K = int(label.split('|')[0][1:])
    strategy = label.split('|')[1]
    budget = label.split('|')[2]
    scope_rows[(K, strategy, budget)] = result
  by_key = defaultdict(lambda: defaultdict(float))
  for row in selection_rows:
    if row['budget'] == '':
      key = (int(row['K']), row['strategy'], 'none')
    else:
      key = (int(row['K']), row['strategy'], f"{float(row['budget']):.2f}")
    agg = by_key[key]
    for field in ('executed_blocks', 'total_pv_accesses', 'dense_blocks_total',
                  'sparse_blocks', 'fallback_added', 'forced_added',
                  'free_fallback', 'protected_tiles', 'selected_protected',
                  'missed_protected', 'budget_added', 'remaining', 'tail_skipped',
                  'sparse_pairs', 'dense_pairs', 'executed_pairs',
                  'forced_added_pairs'):
      agg[field] += float(row[field])
  out = []
  for key, agg in sorted(by_key.items()):
    K, strategy, budget = key
    result = scope_rows.get(key, {})
    violations = sum(value[0] for value in result.get('scope', {}).values())
    head = by_key.get((K, 'head_risk', budget), {})
    oracle = by_key.get((K, 'oracle', budget), {})
    total = agg['protected_tiles'] or 1.0
    dense_total = agg['dense_blocks_total'] or 1.0
    dense_pairs = agg['dense_pairs'] or 1.0
    out.append(dict(
        K=K, strategy=strategy, budget=budget,
        executed_blocks=int(agg['executed_blocks']),
        total_pv_accesses=int(agg['total_pv_accesses']),
        dense_blocks_total=int(agg['dense_blocks_total']),
        block_dense_fraction=agg['executed_blocks'] / dense_total,
        sparse_pairs=int(agg['sparse_pairs']), dense_pairs=int(agg['dense_pairs']),
        executed_pairs=int(agg['executed_pairs']),
        pair_dense_fraction=agg['executed_pairs'] / dense_pairs,
        forced_added_pairs=int(agg['forced_added_pairs']),
        fallback_added=int(agg['fallback_added']),
        forced_added=int(agg['forced_added']),
        free_fallback=int(agg['free_fallback']),
        budget_added=int(agg['budget_added']),
        remaining=int(agg['remaining']),
        tail_skipped=int(agg['tail_skipped']),
        protected_tiles=int(agg['protected_tiles']),
        missed_protected=int(agg['missed_protected']),
        protected_recall=(agg['selected_protected'] / total),
        gate_violations=violations, gate_status=result.get('status', ''),
        head_missed=int(head.get('missed_protected', agg['missed_protected'])),
        head_gain_missed=int(head.get('missed_protected', 0) - agg['missed_protected']),
        oracle_missed=int(oracle.get('missed_protected', agg['missed_protected'])),
        oracle_gap_missed=int(agg['missed_protected'] - oracle.get('missed_protected', 0)),
    ))
  return out


def run_hash_check(events, before, out, logger):
  """Re-hashes every target and history npz/sidecar after computation.

  Writes ``hash_check.json`` with the before/after digests and a change list.
  Returns ``(unchanged, report)``; any mismatch fails the run.
  """
  paths = []
  for event in events:
    paths.append(event.path)
    paths.append(event.path.with_suffix('.json'))
  for name in INPUTS:
    paths.extend(history_input_paths(name))
  after, errors = hash_paths(paths)
  changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
  unchanged = not changed and not errors
  report = dict(checked=len(after), unchanged=unchanged, changed=changed,
                errors=errors, before=before, after=after)
  (out / 'hash_check.json').write_text(json.dumps(report, indent=2) + '\n')
  logger(f'hash_check: checked={len(after)} unchanged={unchanged} '
         f'changed={len(changed)} errors={len(errors)}')
  return unchanged, report


def _config_slug(label):
  return label.replace('|', '_').replace('.', 'p')


def write_config_errors(out, capture_rows, candidate_cache, logger):
  """Writes one 10,400-row error file per configuration plus an index.

  Each file holds the 5,200 frozen ``capture_vs_fp64`` rows plus that
  configuration's 5,200 ``candidate_vs_fp64`` rows, in the same key/threshold
  form as ``accuracy_gate``.
  """
  errors_dir = out / 'errors'
  errors_dir.mkdir(parents=True, exist_ok=True)
  index_rows = []
  labels = sorted({label for label, _, _ in candidate_cache})
  for label in labels:
    candidates = []
    for name in INPUTS:
      for direction in DIRECTIONS:
        candidates.extend(candidate_cache.get((label, name, direction), []))
    rows = capture_rows + candidates
    keys = {(r['input'], r['direction'], r['source_event'], r['i'], r['head'],
             r['comparison']) for r in rows}
    path = errors_dir / f'{_config_slug(label)}.csv'
    write_errors_csv(path, rows)
    index_rows.append(dict(
        config=label, file=str(path.relative_to(out)),
        total_rows=len(rows), unique_records=len(keys),
        capture_rows=sum(1 for r in rows if r['comparison'] == CAPTURE),
        candidate_rows=sum(1 for r in rows if r['comparison'] == CANDIDATE),
    ))
  write_csv(out / 'errors_index.csv', list(index_rows[0]), index_rows)
  logger(f'wrote {len(index_rows)} per-config error files under errors/')
  return index_rows


ERROR_FIELDS = (
    'input', 'direction', 'source_event', 'i', 'head', 'mask_group',
    'comparison', 'relative_l2', 'max_abs', 'worst_query', 'worst_channel',
    'nonfinite_count',
)


def write_errors_csv(path, rows):
  """Writes the gate-ready per-(i, head, comparison) error rows."""
  write_csv(path, list(ERROR_FIELDS),
            [{k: row.get(k, '') for k in ERROR_FIELDS} for row in rows])


def history_provenance(name, direction):
  """One JSON line per input/direction describing the history capture used."""
  gap = history_gap(name)
  if gap is None:
    return json.dumps(dict(input=name, direction=direction, has_history=False,
                           gap=None, method='dense_fallback'))
  record = dict(input=name, direction=direction, has_history=True, gap=gap,
                block=16, recycle=gap, method='history_tile_scalars')
  files = {}
  for event in load_history_events(name, 16, gap, direction):
    files[event.path.name] = verify.sha256(event.path)
    files[event.path.with_suffix('.json').name] = event.record_digest
  record['sources'] = files
  return json.dumps(record)


def write_deliverables(out, selection_rows, gate_results, integrity_results,
                       tiles, heads, dense_blocks_total, history, sources, logger):
  """Writes CSVs, gate JSON, plots, hashes and the run summary."""
  write_csv(out / 'selection.csv', SELECTION_FIELDS,
            [{k: row.get(k, '') for k in SELECTION_FIELDS} for row in selection_rows])
  tile_rows = []
  for name in INPUTS:
    for direction in DIRECTIONS:
      for K in KS:
        tile_rows.extend(aggregate_rows(name, direction, K, tiles))
  write_csv(out / 'tiles.csv', list(tile_rows[0]), tile_rows)
  # gate table
  gate_rows = []
  for label, result in sorted(gate_results.items()):
    K, strategy, budget = label.split('|')
    gate_rows.append(dict(config=label, K=K, strategy=strategy, budget=budget,
                          status=result['status'], passed=int(bool(result['passed'])),
                          violation_count=result['violation_count']))
  write_csv(out / 'gate.csv', list(gate_rows[0]), gate_rows)
  (out / 'gate_results.json').write_text(json.dumps(gate_results, indent=2) + '\n')
  (out / 'integrity.json').write_text(json.dumps(integrity_results, indent=2) + '\n')
  # budget coverage
  budget_rows = [row for row in selection_rows if row['budget'] != '']
  write_csv(out / 'budget_coverage.csv', SELECTION_FIELDS,
            [{k: row.get(k, '') for k in SELECTION_FIELDS} for row in budget_rows])
  (out / 'history_scalars.json').write_text(json.dumps(
      {name: {direction: {'has_history': history[name][direction][0] is not None,
                          'gap': history_gap(name),
                          'head_bad_fraction': history[name][direction][1]}
              for direction in DIRECTIONS} for name in INPUTS}, indent=2) + '\n')
  (out / 'dense_blocks.json').write_text(json.dumps(
      {f'{k[0]}/{k[1]}': v for k, v in dense_blocks_total.items()}, indent=2) + '\n')
  (out / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
  metrics = _strategy_metrics(selection_rows, gate_results)
  write_csv(out / 'strategy_metrics.csv', list(metrics[0]), metrics)
  storage = _storage_cost(selection_rows, tiles)
  write_csv(out / 'storage_cost.csv', list(storage[0]), storage)
  (out / 'storage_cost.json').write_text(json.dumps(storage, indent=2) + '\n')
  _plot_curves(out / 'curves.png', selection_rows, gate_results)
  return tile_rows, gate_rows, metrics, storage


def _plot_curves(path, selection_rows, gate_results):
  """Missed-protected fraction and gate violations vs fallback budget."""
  budgeted = [row for row in selection_rows if row['budget'] != '']
  ranked = ('head_risk', 'prev_tile_frac', 'hist_row_maxeps', 'oracle')
  panels = []
  for K in KS:
    series = {}
    xs = [b for b in BUDGETS]
    for strategy in ranked:
      ys = []
      for budget in BUDGETS:
        rows = [row for row in budgeted
                if row['strategy'] == strategy and abs(row['budget'] - budget) < 1e-9]
        total = sum(row['protected_tiles'] for row in rows) or 1
        missed = sum(row['missed_protected'] for row in rows)
        ys.append(missed / total)
      series[strategy] = ys
    panels.append(dict(title=f'K{K}: missed protected-tile fraction vs budget',
                       xlabel='fallback budget (fraction of dense PV blocks)',
                       ylabel='missed protected', xs=xs, series=series))
  if panels:
    _plot(path, panels)


def run(args):
  out = Path(args.output_dir).expanduser().resolve()
  out.mkdir(parents=True, exist_ok=False)
  log_path = out / 'run.log'
  logger, handle = _logger(log_path)
  start = __import__('time').perf_counter()
  try:
    if args.input or args.direction:
      raise ValueError('--input/--direction are not supported: exp4 always replays '
                       'the full 30-event, 1,300-i configuration')
    names, directions = INPUTS, DIRECTIONS
    events, manifests = shared.discover_events(names=names, directions=directions)
    logger(f'{len(events)} frozen events, inputs={names}, directions={directions}')
    # Real before-hashes: every target npz+sidecar AND every history npz+sidecar.
    hash_paths_all = [p for event in events for p in
                      (event.path, event.path.with_suffix('.json'))]
    for name in INPUTS:
      hash_paths_all.extend(history_input_paths(name))
    before_hashes, before_errors = hash_paths(hash_paths_all)
    if before_errors:
      raise ValueError(f'cannot hash inputs: {before_errors}')
    logger(f'pre-hashed {len(before_hashes)} target+history files')
    history = {}
    for name in INPUTS:
      history[name] = {}
      for direction in DIRECTIONS:
        history[name][direction] = collect_history(name, direction)
        present = history[name][direction][0] is not None
        logger(f'history {name}/{direction}: same_block={present} '
               f'gap={history_gap(name)}')
    heads, capture_rows, tiles, dense_blocks_total, sources = analyze_target(events, logger)
    event_hashes = shared.source_hashes(events)
    unchanged, hash_report = run_hash_check(events, before_hashes, out, logger)
    expected_keys = shared.expected_gate_keys(events)
    # Raw sparse baseline (K64, no fallback) full coverage + gate + errors CSV.
    baseline_candidates = [row for name in names for direction in directions
                           for row in recombine(heads, tiles, set(), 64, name, direction)]
    verify_full_coverage(capture_rows, baseline_candidates, event_hashes,
                         expected_keys, unchanged, logger)
    write_errors_csv(out / 'errors_k64_sparse_none.csv',
                     capture_rows + baseline_candidates)
    (out / 'history.jsonl').write_text('\n'.join(history_provenance(name, direction)
        for name in INPUTS for direction in DIRECTIONS) + '\n')
    selection_rows, gate_results, integrity_results, candidate_cache = run_configs(
        tiles, heads, dense_blocks_total, history, event_hashes, capture_rows,
        expected_keys, unchanged, logger)
    errors_index = write_config_errors(out, capture_rows, candidate_cache, logger)
    tile_rows, gate_rows, metrics, storage = write_deliverables(
        out, selection_rows, gate_results, integrity_results, tiles, heads,
        dense_blocks_total, history, sources, logger)
    summary = dict(
        experiment=4, owner='worker4', method=METHOD, ks=list(KS),
        budgets=list(BUDGETS), strategies=STRATEGIES,
        strategy_note=STRATEGY_NOTE, query_tile=QTILE, key_tile=KTILE,
        history_gap=HISTORY_GAP, r9_needed=R9_CAPTURE_INTERVAL,
        event_count=len(events), i_count=sum(len(e.indices) for e in events),
        capture_rows=len(capture_rows), candidate_rows=5200, gate_rows=10400,
        expected_keys=len(expected_keys),
        hash_check=dict(checked=hash_report['checked'], unchanged=hash_report['unchanged'],
                        changed=hash_report['changed']),
        errors_index_rows=len(errors_index),
        error_files=len(errors_index),
        integrity={label: {'unique_records': r['unique_records'],
                           'capture_rows': r['capture_rows'],
                           'candidate_rows': r['candidate_rows'],
                           'nonfinite': r['nonfinite'],
                           'reasons': r['integrity_reasons']}
                   for label, r in integrity_results.items()},
        dense_blocks={f'{k[0]}/{k[1]}': v for k, v in dense_blocks_total.items()},
        storage_cost=storage,
        gate_passing_configs=[label for label, r in gate_results.items() if r['passed']],
        gate_results={label: r['status'] for label, r in gate_results.items()},
        runtime_seconds=round(__import__('time').perf_counter() - start, 1),
        module_sha256=sha256_file(Path(__file__)),
        shared_sha256=sha256_file(_HERE / 'topk_shared.py'),
        baseline_sha256=sha256_file(FROZEN_BASELINE),
        environment=dict(JAX_PLATFORMS=os.environ.get('JAX_PLATFORMS'),
                         OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                         OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS')),
        reference='NumPy FP64 stable softmax; O=sum_k p_k V_k; all-masked i -> broadcast mean(V)',
    )
    summary['all_configs_integral'] = all(
        not r['integrity_reasons'] for r in integrity_results.values())
    summary['hashes_unchanged'] = bool(unchanged)
    summary['passed'] = bool(summary['all_configs_integral'] and unchanged)
    (out / 'run_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    logger(f'done in {summary["runtime_seconds"]}s; '
           f'gate-passing configs={len(summary["gate_passing_configs"])}; '
           f'all_configs_integral={summary["all_configs_integral"]}; '
           f'hashes_unchanged={unchanged}')
    return 0 if summary['passed'] else 1
  finally:
    handle.close()


def smoke(args):
  """Self-test: dense fallback of the frozen target passes the gate."""
  out = Path(args.output_dir).expanduser().resolve()
  out.mkdir(parents=True, exist_ok=False)
  events, _ = shared.discover_events(names=['theta'], directions=['ending'])
  heads, capture_rows, tiles, dense_blocks_total, sources = analyze_target(
      events, lambda m: print(m, flush=True))
  hashes = shared.source_hashes(events)
  results = {}
  for K in KS:
    candidates = recombine(heads, tiles, set(), K, 'theta', 'ending')
    gate = gate_report(capture_rows, candidates, hashes)
    results[f'K{K}_sparse'] = gate['violation_count']
    dense = {key for key in tiles if key[0] == K and key[1] == 'theta'
             and key[2] == 'ending' and tiles[key]['dense_blocks'] > 0}
    candidates_dense = recombine(heads, tiles, dense, K, 'theta', 'ending')
    gate_dense = gate_report(capture_rows, candidates_dense, hashes)
    results[f'K{K}_dense'] = dict(status=gate_dense['status'],
                                  violations=gate_dense['violation_count'])
  print(json.dumps(results, indent=2))
  (out / 'smoke.json').write_text(json.dumps(results, indent=2) + '\n')
  # The dense fallback must pass; sparse must fail.
  ok = all(results[f'K{K}_dense']['status'] == 'passed' for K in KS)
  print('SMOKE', 'PASS' if ok else 'FAIL')
  return 0 if ok else 1


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest='command', required=True)
  run_parser = sub.add_parser('run', help='full 30-event pipeline')
  run_parser.add_argument('--output-dir', required=True, type=Path)
  run_parser.add_argument('--input', choices=INPUTS)
  run_parser.add_argument('--direction', choices=DIRECTIONS)
  run_parser.set_defaults(func=run)
  smoke_parser = sub.add_parser('smoke', help='one-event self-test')
  smoke_parser.add_argument('--output-dir', required=True, type=Path)
  smoke_parser.set_defaults(func=smoke)
  args = parser.parse_args(argv)
  return args.func(args)


if __name__ == '__main__':
  raise SystemExit(main())
