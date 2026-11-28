"""Experiment 3: is triangle-attention sparsity concentrated in heads / tiles?

Read-only reuse of the frozen FP64 semantics: ``verify.py`` + ``accuracy_gate.py``
+ ``topk_shared.py`` (the last owned by worker 2 and never edited).  New files
only; no baseline file or other worker's file is modified.  Temporary shards,
caches and logs live under ``alphafold3/tmp/topk-exp3``; deliverables under
``analysis/triattn/results/topk-five/exp3``.

Question (plan ``analysis/triattn/topk-five-hypotheses.md`` section 3)
----------------------------------------------------------------------
A row may need only a few keys, yet the union of keys needed by all rows of one
``Q128 x K64`` tile can still cover every key tile, erasing the saving.  Per
fixed ``K in {1,4,8,16,32,64}`` and per adaptive ``K95`` / ``K99`` (minimal
probability-sorted valid-key prefix first reaching 0.95 / 0.99, ties broken by
the smaller global key index) this module measures:

* per-row budget distributions aggregated per ``(input, direction, head)``;
* the original-axis ``Q128 x K64`` layout: per query tile the maximum row budget
  and the **union** of needed key tiles;
* two support families replayed with the three experiment-2 compensations
  ``U``, ``U/(1-eps)`` and ``U + eps*mean(V)`` (``eps`` recomputed on the retained
  support):
  - ``rowsup``: each row keeps its own top-K valid keys (diagnostic);
  - ``union``: each query tile keeps the union of its rows' needed key tiles and
    re-uses every valid key inside those tiles;
* physical cost in executed PV blocks, preserving padding-query execution, with
  all-empty key tiles in a separate column and short tails costed by their actual
  valid-element count;
* history-selected ``unified`` / ``head`` / ``qtile`` budgets with a **common
  historical key-tile order** (block-internal max query mass), frozen on the
  history captures (beta r5/b16, theta & demo r10/b1) and then scored on the
  frozen target (r10/b16); the three strategies are balanced to equal *history*
  actual block counts;
* the target-probability **oracle** as a separate optimistic column;
* one full ``accuracy_gate`` per ``(config, method)``: 30 events, 1,300 i,
  10,400 unique rows (5,200 ``candidate_vs_fp64`` + 5,200 ``capture_vs_fp64``)
  against the frozen ``data/accuracy_baseline.json``.

Coverage: every query position is kept (padding included), the ending layout is
used as captured (never transposed), and an all-masked ``i`` uses the broadcast
``mean(V)`` over the whole key axis.  Quality statistics exclude padding queries
and all-masked ``i``; output replay keeps them.

Subcommands
-----------
``smoke``  tiny self-test (one frozen event + synthetic rows).
``run``    the full pipeline (one heavy CPU pass) writing every deliverable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
  sys.path.insert(0, str(_HERE))

import accuracy_gate  # noqa: E402
import topk_shared as shared  # noqa: E402
import verify  # noqa: E402

QTILE = 128
KTILE = 64
KS = (1, 4, 8, 16, 32, 64)
MAIN_KS = (16, 64)
GATED_KS = KS
METHODS = ('u', 'renorm', 'mean_comp')
PRIMARY_METHOD = 'mean_comp'
INPUTS = ('theta', 'beta', 'demo')
DIRECTIONS = ('starting', 'ending')
MODULE_FILE = Path(__file__).resolve()
PROJECT_ROOT = _HERE.parents[2]
CAPTURE_ROOT = PROJECT_ROOT / 'data' / 'af3_capture'
TMP_ROOT = _HERE.parents[1] / 'tmp' / 'topk-exp3'
RESULT_ROOT = PROJECT_ROOT / 'analysis' / 'triattn' / 'results' / 'topk-five' / 'exp3'
GT_EPS = 0.5
GT_EPS_SENSITIVE = 0.1
CAPTURE = accuracy_gate.CAPTURE
CANDIDATE = accuracy_gate.CANDIDATE

HISTORY = {
  'beta': dict(block=16, recycle=5, root='beta_trunk_offload/attempt-01',
               label='beta r5/b16'),
  'theta': dict(block=1, recycle=10,
                root='trunk_recycle10_blocks1_16_32/batch-01/theta/attempt-01',
                label='theta r10/b1'),
  'demo': dict(block=1, recycle=10,
               root='trunk_recycle10_blocks1_16_32/batch-01/demo-cluster/attempt-04',
               label='demo r10/b1'),
}
# Equal-cost tiers: history union block totals of the row-support families.
TIER_FAMILY = {
  'unionK16': 16,
  'unionK64': 64,
  'unionK95': 95,
  'unionK99': 99,
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sha256_file(path):
  with Path(path).open('rb') as handle:
    return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_csv(path, fields, rows):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for row in rows:
      writer.writerow(row)


def write_json(path, payload):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(
      json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n',
      encoding='utf-8')


def percentile(values, q):
  values = np.asarray(values, dtype=np.float64)
  if not values.size:
    return None
  return float(np.quantile(values, q))


def largest_remainder(total, weights, caps):
  """Saturating largest-remainder allocation (ties by smaller global index)."""
  weights = np.asarray(weights, dtype=np.float64)
  caps = np.asarray(caps, dtype=np.int64)
  n = len(weights)
  total = int(max(0, min(int(total), int(caps.sum()))))
  if n == 0 or total == 0:
    return np.zeros(n, dtype=np.int64)
  weight_sum = weights.sum()
  share = np.full(n, 1.0 / n) if weight_sum <= 0 else weights / weight_sum
  exact = share * total
  allocation = np.minimum(np.floor(exact).astype(np.int64), caps)
  remainder = exact - np.floor(exact)
  shortfall = total - int(allocation.sum())
  order = sorted(range(n), key=lambda u: (-remainder[u], u))
  while shortfall > 0:
    progressed = False
    for u in order:
      if shortfall == 0:
        break
      if allocation[u] < caps[u]:
        allocation[u] += 1
        shortfall -= 1
        progressed = True
    if not progressed:
      break
  return allocation


# --------------------------------------------------------------------------- #
# Support / output primitives
# --------------------------------------------------------------------------- #
def row_budget(p, order, threshold):
  if p.shape[1] == 0:
    return np.zeros(p.shape[0], dtype=np.int64)
  ordered = np.take_along_axis(p, order, axis=1)
  cumulative = np.cumsum(ordered, axis=1)
  reached = cumulative >= threshold
  first = np.argmax(reached, axis=1)
  return np.where(reached.any(axis=1), first + 1, p.shape[1]).astype(np.int64)


def rowwise_support(order, keys, budgets):
  n, nk = order.shape
  support = np.zeros((n, nk), dtype=bool)
  if nk == 0:
    return support
  width = min(int(budgets.max()) if budgets.size else 0, nk)
  if width <= 0:
    return support
  cols = order[:, :width]
  keep = budgets[:, None] > np.arange(width)[None, :]
  rows = np.broadcast_to(np.arange(n)[:, None], (n, width))
  support[rows[keep], cols[keep]] = True
  return support


def tile_union_support_from_budgets(order, keys, budgets):
  """Per query tile, the union of its rows' needed key tiles (all valid keys)."""
  n, nk = order.shape
  q_tiles = (n + QTILE - 1) // QTILE
  if nk == 0:
    return np.zeros((n, 0), dtype=bool), np.zeros(q_tiles, dtype=np.int64)
  tile_of = (keys // KTILE).astype(np.int64)
  present = np.unique(tile_of)
  support = np.zeros((n, nk), dtype=bool)
  counts = np.zeros(q_tiles, dtype=np.int64)
  for qt in range(q_tiles):
    rows = slice(qt * QTILE, min((qt + 1) * QTILE, n))
    b = budgets[rows]
    width = int(b.max()) if b.size else 0
    if width <= 0:
      continue
    width = min(width, nk)
    cols = order[rows, :width]
    keep = b[:, None] > np.arange(width)[None, :]
    needed = np.unique(tile_of[cols[keep]])
    if needed.size:
      support[rows] = np.isin(tile_of, needed)[None, :]
    counts[qt] = needed.size
  return support, counts


def tile_union_support_from_order(common_order, keys, budget):
  """Support from the first ``budget`` key tiles of a shared tile order."""
  n, nk = keys.shape[0], keys.size
  if nk == 0 or budget <= 0:
    return np.zeros((n, nk), dtype=bool)
  tile_of = (keys // KTILE).astype(np.int64)
  chosen = common_order[:budget]
  if not chosen.size:
    return np.zeros((n, nk), dtype=bool)
  return np.broadcast_to(np.isin(tile_of, chosen), (n, nk)).copy()


def retained_outputs(p, values, support, methods=METHODS):
  nk = p.shape[1]
  if nk == 0:
    # All-masked i: broadcast mean(V) over the whole key axis (gate contract).
    broadcast = np.broadcast_to(
        values.mean(axis=0, dtype=np.float64),
        (p.shape[0], values.shape[-1])).copy()
    return {m: broadcast for m in methods}, np.ones(p.shape[0])
  mean = values.mean(axis=0, dtype=np.float64)
  masked = np.where(support, p, 0.0)
  mass = masked.sum(axis=1)
  U = masked @ values
  safe = np.where(mass > 0.0, mass, 1.0)
  full = {
      'u': U,
      'renorm': U / safe[:, None],
      'mean_comp': U + (1.0 - mass)[:, None] * mean[None, :],
  }
  return {m: full[m] for m in methods}, 1.0 - mass


def executed_blocks(support, keys):
  """Distinct nonempty key tiles touched by ``support`` (block cost)."""
  if keys.size == 0 or not support.any():
    return 0
  tile_of = keys // KTILE
  return int(np.unique(tile_of[support.any(axis=0)]).size)


def unique_keys_per_i_head(support, keys):
  return int(support.any(axis=0).sum())


# --------------------------------------------------------------------------- #
# Config model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
  name: str
  kind: str            # dense|rowsup_K|rowsup_adapt|union_K|union_adapt|oracle|alloc
  param: object = None
  note: str = ''


def gated_configs(ks=GATED_KS):
  configs = [Config('dense', 'dense', None, 'keep every valid key')]
  for K in ks:
    configs.append(Config(f'rowsupK{K}', 'rowsup_K', K, 'per-row top-K support'))
  configs.append(Config('rowsupK95', 'rowsup_adapt', 0.95, 'per-row adaptive 95%'))
  configs.append(Config('rowsupK99', 'rowsup_adapt', 0.99, 'per-row adaptive 99%'))
  for K in ks:
    configs.append(Config(f'unionK{K}', 'union_K', K, 'per-qtile union of top-K rows'))
  configs.append(Config('unionK95', 'union_adapt', 0.95, 'per-qtile union of K95 rows'))
  configs.append(Config('unionK99', 'union_adapt', 0.99, 'per-qtile union of K99 rows'))
  configs.append(Config('oracle', 'oracle', 'unionK95',
                        'same-cost target-mass oracle (per-qtile block count '
                        'equal to unionK95, tiles by target mass)'))
  for tier in TIER_FAMILY:
    for strategy in ('unified', 'head', 'qtile'):
      configs.append(Config(
          f'alloc_{strategy}_{tier}', 'alloc', (strategy, tier),
          f'history {strategy} budget at {tier} cost'))
  return configs


CONFIGS = gated_configs()
OCCUPANCY_KEYS = (*KS, 95, 99)


# --------------------------------------------------------------------------- #
# Event loading
# --------------------------------------------------------------------------- #
def frozen_events(names=None, directions=None, root=None):
  return shared.discover_events(
      root=shared.FROZEN_CAPTURE_ROOT if root is None else root,
      names=names, directions=directions,
  )


def history_events(name, direction, root=None):
  spec = HISTORY[name]
  root = CAPTURE_ROOT if root is None else Path(root)
  index = next((root / spec['root']).rglob('events.jsonl'))
  events = []
  for line in index.read_text().splitlines():
    entry = json.loads(line)
    sidecar = index.parent / entry['json']
    record = json.loads(sidecar.read_text())
    meta = record['metadata']
    if (meta.get('stage'), meta.get('operator')) != ('trunk', 'attention'):
      continue
    if (meta.get('direction') != direction or meta.get('recycle') != spec['recycle']
        or meta.get('layer') + 1 != spec['block']):
      continue
    if (
        meta.get('input_name') != name or meta.get('seed') != 1
        or meta.get('layout') != '...qhc'
        or meta.get('module_path') != f'trunk_pairformer/{verify.DIRECTIONS[direction]}'
        or not math.isfinite(meta['scale']) or meta['scale'] <= 0
    ):
      raise ValueError(f'Unexpected history metadata: {sidecar}')
    start, end = meta['chunk_start'], meta['chunk_end']
    sampled_i = meta.get('sampled_i')
    if sampled_i is None:
      indices = tuple(range(start, end))
    else:
      if not (type(sampled_i) is int and start <= sampled_i < end):
        raise ValueError(f'Invalid sampled_i: {sidecar}')
      indices = (sampled_i,)
    events.append(verify.Event(
        index.parent / entry['npz'], record, verify.sha256(sidecar),
        indices, meta['chunk_total'],
    ))
  events.sort(key=lambda event: event.indices[0])
  if not events:
    raise ValueError(f'no history events for {name}/{direction}')
  return events, spec


# --------------------------------------------------------------------------- #
# History pass
# --------------------------------------------------------------------------- #
def _head_probabilities(query, key, bias, mask, scale):
  """FP64 stable softmax over valid keys for one ``(i, head)``."""
  return shared.head_probabilities(query, key, bias, mask, scale)


def _tiles_of(keys):
  return np.unique(keys // KTILE).astype(np.int64)


def _mask_bits(tiles):
  bits = 0
  for tile in tiles:
    bits |= 1 << int(tile)
  return bits


def history_pass(logger, inputs=INPUTS):
  """Occupaance masks, common tile order, per-unit union costs, common mass."""
  history = {}
  for name in inputs:
    for direction in DIRECTIONS:
      events, spec = history_events(name, direction)
      per_unit = defaultdict(lambda: defaultdict(list))  # tier -> (head,qt) -> [counts]
      order_mass = None
      i_masks = []
      i_tiles = []
      q_tiles = key_tiles = heads = None
      for event in events:
        meta = event.record['metadata']
        raw = shared.load_raw(event)
        query, key, value, bias = shared.operands_from_raw(raw, meta)
        scale = float(meta['scale'])
        mask_batch = raw['mask']
        heads = query.shape[2]
        for t in range(len(event.indices)):
          mask = mask_batch[t, 0, 0]
          n = query.shape[1]
          q_tiles = (n + QTILE - 1) // QTILE
          key_tiles = int(math.ceil(n / KTILE))
          if order_mass is None:
            order_mass = np.full((heads, key_tiles), -np.inf)
          keys_all = shared.valid_keys(mask)
          tiles = _tiles_of(keys_all)
          i_tiles.append(tiles)
          i_masks.append(_mask_bits(tiles))
          for head in range(heads):
            p, keys = _head_probabilities(
                query[t][:, head], key[t][:, head], bias[head], mask, scale)
            nk = keys.size
            order = shared.support_order(p)
            if nk:
              tile_of = (keys // KTILE).astype(np.int64)
              for qt in range(q_tiles):
                rows = slice(qt * QTILE, min((qt + 1) * QTILE, n))
                tile_mass = np.bincount(
                    tile_of, weights=p[rows].sum(axis=0), minlength=key_tiles)
                order_mass[head] = np.maximum(order_mass[head], tile_mass)
            budgets = {K: np.full(n, min(K, nk), dtype=np.int64) for K in KS}
            budgets[95] = row_budget(p, order, 0.95)
            budgets[99] = row_budget(p, order, 0.99)
            for family, budget_k in TIER_FAMILY.items():
              _, counts = tile_union_support_from_budgets(
                  order, keys, budgets[budget_k])
              for qt in range(q_tiles):
                per_unit[family][(head, qt)].append(int(counts[qt]))
      common_mass = order_mass.max(axis=0)
      present = np.unique(np.concatenate(i_tiles))
      common_order = present[np.argsort(-common_mass[present], kind='stable')]
      costs = {
          family: {unit: float(np.mean(values)) for unit, values in table.items()}
          for family, table in per_unit.items()
      }
      history[(name, direction)] = dict(
          spec=spec, label=spec['label'], events=events, common_order=common_order,
          common_mass=common_mass, i_masks=i_masks, i_tiles=i_tiles,
          costs=costs, q_tiles=q_tiles, key_tiles=key_tiles, heads=heads,
      )
      logger(f'history {name}/{direction}: {len(i_masks)} i, '
             f'{len(common_order)}/{key_tiles} ranked tiles, tier union costs '
             + ', '.join(f'{f}={sum(costs[f].values()):.1f}' for f in sorted(costs)))
  return history


def _prefix_costs(i_masks, common_order):
  """[n_i, len(order)+1] popcount(mask_i & top-b tiles) for the common order."""
  cap = common_order.size
  prefix = np.zeros((len(i_masks), cap + 1), dtype=np.int64)
  top = 0
  masks = np.asarray(i_masks, dtype=object)
  for b in range(1, cap + 1):
    top |= 1 << int(common_order[b - 1])
    prefix[:, b] = np.array([int(m & top).bit_count() for m in masks], dtype=np.int64)
  return prefix


def _grid_cost(prefix, grid):
  """Mean kept blocks per history i for a [heads, q_tiles] tile-budget grid."""
  if prefix.size == 0:
    return 0.0
  cap = prefix.shape[1] - 1
  budgets = np.clip(grid, 0, cap).ravel()
  per_i = prefix[:, budgets].sum(axis=1)
  return float(per_i.mean())


def _units_and_costs(cost, strategy, q_tiles, heads):
  if strategy == 'unified':
    return np.array([sum(cost.values())]), (heads, q_tiles), 'unified'
  if strategy == 'head':
    return (np.array([sum(v for (h, _), v in cost.items() if h == head)
                      for head in range(heads)]), (heads, q_tiles), 'head')
  return (np.array([cost.get((head, qt), 0.0)
                    for head in range(heads) for qt in range(q_tiles)]),
          (heads, q_tiles), 'qtile')


def _grid_from_units(budgets, strategy, q_tiles, heads):
  if strategy == 'unified':
    return np.full((heads, q_tiles), budgets[0], dtype=np.int64)
  if strategy == 'head':
    return np.repeat(budgets[:, None], q_tiles, axis=1)
  return budgets.reshape(heads, q_tiles)


def allocation_grid(allocations, name, direction, strategy, tier, heads, q_tiles):
  key = (name, direction, tier, strategy)
  if key not in allocations:
    raise KeyError(f'missing allocation {key}')
  grid = allocations[key]['grid']
  if grid.shape == (heads, q_tiles):
    return grid
  if grid.shape[0] == 1:
    return np.full((heads, q_tiles), int(grid[0, 0]), dtype=np.int64)
  raise ValueError(f'allocation shape mismatch for {key}: {grid.shape}')


def _slot_cost(prefix, flat):
  """Physical block total for budgets ``flat`` (sum over i of min(budget, nempty_i))."""
  budgets = np.clip(flat, 0, prefix.shape[1] - 1)
  return int(prefix[:, budgets].sum())


def select_budgets(history, logger):
  """Equal-cost budget grids per (input, direction, tier, strategy).

  The unified strategy fixes one tile budget ``b0`` for every ``(head, query
  tile)`` and defines the anchor physical block total.  The head and qtile
  strategies then spend the same *integer block total* using capped largest-remainder allocation
  (ties by smaller global index), so the three physical costs match
  exactly whenever the target is reachable; any residual is reported in
  ``matched_spread`` and ``exact`` and never hidden.
  """
  allocations = {}
  for (name, direction), payload in history.items():
    prefix = _prefix_costs(payload['i_masks'], payload['common_order'])
    cap = payload['common_order'].size
    q_tiles, heads = payload['q_tiles'], payload['heads']
    units = heads * q_tiles
    for tier, cost in payload['costs'].items():
      weights_q, _, _ = _units_and_costs(cost, 'qtile', q_tiles, heads)
      unit_mean = float(np.mean(weights_q)) if weights_q.size else 0.0
      b0 = int(min(max(round(unit_mean), 0), cap))
      grid_u = np.full((heads, q_tiles), b0, dtype=np.int64)
      anchor = _slot_cost(prefix, grid_u.reshape(-1))
      grids = {'unified': grid_u}
      metas = {'unified': dict(exact=True, achieved=anchor)}
      # All active i in these captures have the same effective-key mask.
      # Consequently every additional budget slot costs one block per active i.
      # Verify this property before using a fixed head/query-tile grid.
      marginal = np.diff(prefix, axis=1).sum(axis=0)
      if marginal.size and not np.all(marginal == marginal[0]):
        raise ValueError('Unequal key-tile costs require per-i allocation')
      slot_total = b0 * units
      head_weights = np.array(
          [sum(v for (h, _), v in cost.items() if h == head)
           for head in range(heads)], dtype=np.float64)
      # Keep one shared budget for each head across its query tiles.
      per_head = largest_remainder(
          slot_total // q_tiles, head_weights, np.full(heads, cap))
      grids['head'] = np.repeat(per_head[:, None], q_tiles, axis=1)
      minimum = np.ones(units, dtype=np.int64) if slot_total >= units else np.zeros(units, dtype=np.int64)
      per_query = minimum + largest_remainder(
          slot_total - int(minimum.sum()), weights_q,
          np.full(units, cap) - minimum)
      grids['qtile'] = per_query.reshape(heads, q_tiles)
      for strategy in ('head', 'qtile'):
        actual = _slot_cost(prefix, grids[strategy].reshape(-1))
        metas[strategy] = dict(exact=actual == anchor, achieved=actual)
      costs = {k: _slot_cost(prefix, g.reshape(-1)) for k, g in grids.items()}
      spread = max(costs.values()) - min(costs.values())
      if not all(m['exact'] for m in metas.values()):
        logger(f'WARNING {name}/{direction}/{tier}: not exactly cost-matched '
               f'(spread {spread}); anchor {anchor}, achieved '
               + ', '.join(f'{k}={costs[k]}' for k in grids))
      for strategy, grid in grids.items():
        allocations[(name, direction, tier, strategy)] = dict(
            grid=grid, actual=costs[strategy], slots=int(grid.sum()),
            anchor_slots=anchor, tier_history_cost=sum(cost.values()),
            matched_spread=spread, cost_matched=all(m['exact'] for m in metas.values()),
            saturated=bool((grid >= cap).any()))
      logger(f'select {name}/{direction}/{tier}: anchor {anchor} blocks '
             f'(unified budget {b0}); head={costs["head"]} qtile={costs["qtile"]}; '
             f'spread {spread}')
  return allocations


# --------------------------------------------------------------------------- #
# Target pass
# --------------------------------------------------------------------------- #
def pv_block_cost(support, keys):
  total = 0
  for start in range(0, support.shape[0], QTILE):
    active = support[start:start + QTILE].any(axis=0)
    if active.any():
      total += int(np.unique((keys // KTILE)[active]).size)
  return total


def tile_order_support(common_order, keys, per_qt_budget):
  """[n, nk] support from a shared tile order and per-query-tile tile budgets."""
  n, nk = len(per_qt_budget) * QTILE, keys.size
  support = np.zeros((n, nk), dtype=bool)
  if nk == 0:
    return support
  tile_of = (keys // KTILE)
  for qt, budget in enumerate(per_qt_budget):
    budget = int(min(max(budget, 0), common_order.size))
    if budget <= 0:
      continue
    chosen = common_order[:budget]
    rows = slice(qt * QTILE, min((qt + 1) * QTILE, n))
    support[rows] = np.isin(tile_of, chosen)[None, :]
  return support


def config_support(config, context):
  """Boolean support for one config inside one ``(i, head)``."""
  keys = context['keys']
  order = context['order']
  n = order.shape[0]
  nk = keys.size
  if config.kind == 'dense':
    return np.ones((n, nk), dtype=bool)
  if config.kind == 'rowsup_K':
    return rowwise_support(order, keys, np.full(n, min(int(config.param), nk)))
  if config.kind == 'rowsup_adapt':
    return rowwise_support(
        order, keys, context['b95' if config.param == 0.95 else 'b99'])
  if config.kind == 'union_K':
    support, _ = tile_union_support_from_budgets(
        order, keys, np.full(n, min(int(config.param), nk)))
    return support
  if config.kind == 'union_adapt':
    support, _ = tile_union_support_from_budgets(
        order, keys, context['b95' if config.param == 0.95 else 'b99'])
    return support
  if config.kind == 'oracle':
    # Same physical cost as unionK95: per query tile keep exactly as many key
    # tiles as unionK95 does, but choose them by target-row mass.
    _, counts = tile_union_support_from_budgets(order, keys, context['b95'])
    return oracle_same_cost_support(context['p'], keys, counts)
  if config.kind == 'alloc':
    strategy, tier = config.param
    grid = allocation_grid(
        context['allocations'], context['input'], context['direction'], strategy,
        tier, context['heads'], context['q_tiles'])
    per_qt = grid[context['head']].tolist()
    return tile_order_support(context['common_order'], keys, per_qt)
  raise ValueError(f'unknown config kind {config.kind}')


def oracle_same_cost_support(p, keys, per_qt_counts):
  """Per query tile, pick the ``count`` key tiles with largest target mass.

  Optimistic same-cost reference for unionK95: identical executed block count
  per query tile, tiles chosen greedily by row-summed target probability mass
  (ties by smaller tile index), expanded to all valid keys.
  """
  n = p.shape[0]
  nk = keys.size
  if nk == 0:
    return np.zeros((n, 0), dtype=bool)
  tile_of = (keys // KTILE).astype(np.int64)
  n_tiles = int(tile_of.max()) + 1
  support = np.zeros((n, nk), dtype=bool)
  for qt, count in enumerate(per_qt_counts):
    count = int(min(max(count, 0), n_tiles))
    if count <= 0:
      continue
    rows = slice(qt * QTILE, min((qt + 1) * QTILE, n))
    mass = np.bincount(tile_of, weights=p[rows].sum(axis=0), minlength=n_tiles)
    present = np.unique(tile_of)
    ranking = present[np.argsort(-mass[present], kind='stable')]
    chosen = ranking[:count]
    support[rows] = np.isin(tile_of, chosen)[None, :]
  return support


CONFIG_METHODS = {}
for _config in CONFIGS:
  CONFIG_METHODS[_config.name] = (
      METHODS if _config.kind in ('rowsup_K', 'rowsup_adapt', 'union_K',
                                  'union_adapt') else (PRIMARY_METHOD,))


def target_pass(events, allocations, history, logger, checkpoint=None):
  records = defaultdict(list)
  head_acc = defaultdict(lambda: defaultdict(list))
  tile_acc = defaultdict(lambda: defaultdict(list))
  row_acc = defaultdict(lambda: defaultdict(list))
  cost_acc = defaultdict(lambda: defaultdict(float))
  fp64_acc = defaultdict(list)
  completed = 0
  if checkpoint is not None and checkpoint.exists():
    with checkpoint.open('rb') as handle:
      saved = pickle.load(handle)
    completed = saved['completed']
    records.update(saved['records'])
    for name, accumulator in [('head', head_acc), ('tile', tile_acc),
                              ('row', row_acc), ('cost', cost_acc)]:
      for key, value in saved[name].items():
        accumulator[key].update(value)
    fp64_acc.update(saved['fp64'])
    logger(f'Resuming after {completed} completed target events')
  for index, event in enumerate(events, 1):
    if index <= completed:
      continue
    meta = event.record['metadata']
    name, direction = meta['input_name'], meta['direction']
    source = str(event.path)
    raw = shared.load_raw(event)
    query, key, value, bias = shared.operands_from_raw(raw, meta)
    scale = float(meta['scale'])
    captured = verify.decode_bfloat16(raw['result'])
    mask_batch = raw['mask']
    n = query.shape[1]
    q_tiles = (n + QTILE - 1) // QTILE
    key_tiles = int(math.ceil(n / KTILE))
    heads = query.shape[2]
    hist = history[(name, direction)] if (name, direction) in history else None
    common_order = hist['common_order'] if hist else None
    for t, i in enumerate(event.indices):
      mask = mask_batch[t, 0, 0]
      keys_all = shared.valid_keys(mask)
      i_tiles = _tiles_of(keys_all)
      empty_tiles = key_tiles - int(i_tiles.size)
      for head in range(heads):
        p, keys = _head_probabilities(
            query[t][:, head], key[t][:, head], bias[head], mask, scale)
        nk = keys.size
        context = dict(
            p=p, keys=keys, order=shared.support_order(p), input=name,
            direction=direction, head=head, q_tiles=q_tiles, heads=heads,
            allocations=allocations, common_order=common_order,
        )
        context['b95'] = row_budget(p, context['order'], 0.95)
        context['b99'] = row_budget(p, context['order'], 0.99)
        context['valid'] = np.asarray(mask, dtype=bool)
        values = value[t][:, head][keys].astype(np.float64) if nk else \
            value[t][:, head].astype(np.float64)
        if nk:
          reference = p @ values
        else:
          reference = np.broadcast_to(values.mean(axis=0), (query.shape[1], 32))
        common = dict(
            input=name, direction=direction, source_event=source, i=int(i),
            head=head, mask_group='has_keys' if nk else 'all_masked',
            key_count=int(nk),
        )
        records[('capture', PRIMARY_METHOD)].append(
            _row(common, CAPTURE, shared.row_errors(reference, captured[t][:, head])))
        _quality_acc(row_acc, name, direction, head, p, context, nk, mask)
        _head_acc(head_acc, name, direction, head, context['b95'], context['b99'],
                  nk, context['valid'])
        if nk:
          _tile_acc(tile_acc, name, direction, head, q_tiles, key_tiles, context)
        for config in CONFIGS:
          support = config_support(config, context)
          methods = CONFIG_METHODS[config.name]
          outputs, _ = retained_outputs(p, values, support, methods)
          for method in methods:
            ideal = outputs[method]
            written = shared.bf16_round(ideal)
            records[(config.name, method)].append(
                _row(common, CANDIDATE,
                     shared.row_errors(reference, written)))
            fp64_acc[(config.name, method, name, direction,
                      common['mask_group'])].append(
                shared.row_errors(reference, ideal))
          if PRIMARY_METHOD in methods:
            blocks = pv_block_cost(support, keys)
            cost_acc[config.name]['pv_blocks'] += blocks
            cost_acc[config.name]['unique_keys_per_i_head'] += unique_keys_per_i_head(support, keys)
            cost_acc[config.name]['empty_key_tiles'] += empty_tiles
            cost_acc[config.name]['query_tiles'] += q_tiles
            cost_acc[config.name]['key_tiles'] += key_tiles
            cost_acc[config.name]['rows'] += 1
    logger(f'[{index}/{len(events)}] {name}/{direction} {event.path.name}')
    if checkpoint is not None:
      state = dict(completed=index, records=dict(records), fp64=dict(fp64_acc))
      for label, accumulator in [('head', head_acc), ('tile', tile_acc),
                                  ('row', row_acc), ('cost', cost_acc)]:
        state[label] = {key: dict(value) for key, value in accumulator.items()}
      temporary = checkpoint.with_suffix('.pending')
      with temporary.open('wb') as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
      temporary.replace(checkpoint)
  return (records, _summarize_head(head_acc), _summarize_tile(tile_acc),
          _summarize_rows(row_acc), cost_acc, _summarize_ideal(fp64_acc))


def _row(common, comparison, metrics):
  row = dict(common)
  row['comparison'] = comparison
  row.update(metrics)
  return row


def _quality_acc(acc, name, direction, head, p, context, nk, mask):
  if nk == 0:
    return
  keep = np.asarray(mask, dtype=bool)
  ordered = np.take_along_axis(p, context['order'], axis=1)
  cumulative = np.cumsum(ordered, axis=1)
  for K in KS:
    kk = min(K, nk)
    eps = 1.0 - cumulative[:, kk - 1] if kk else np.ones(p.shape[0])
    acc[(name, direction, head)][f'eps{K}'].append(eps[keep])


def _head_acc(acc, name, direction, head, b95, b99, nk, valid):
  entry = acc[(name, direction, head)]
  entry['b95'].append(b95[valid])
  entry['b99'].append(b99[valid])
  entry['nk'].append(nk)


def _tile_acc(acc, name, direction, head, q_tiles, key_tiles, context):
  order, keys = context['order'], context['keys']
  valid = context['valid']
  tile_of = keys // KTILE
  entry = acc[(name, direction, head)]
  physical_counts = {
      tag: tile_union_support_from_budgets(order, keys, context['b' + tag])[1]
      for tag in ('95', '99')}
  for qt in range(q_tiles):
    rows = slice(qt * QTILE, min((qt + 1) * QTILE, order.shape[0]))
    local = valid[rows]
    if not local.any():
      continue
    for tag in ('95', '99'):
      budgets = context['b' + tag][rows][local]
      width = int(budgets.max())
      ranks = order[rows][local][:, :width]
      chosen = ranks[np.arange(width)[None, :] < budgets[:, None]]
      entry['max' + tag].append(width)
      entry['union' + tag].append(int(np.unique(tile_of[chosen]).size))
      entry['physical_union' + tag].append(int(physical_counts[tag][qt]))
    entry['key_tiles'].append(key_tiles)
    entry['active_key_tiles'].append(int(np.unique(tile_of).size))


def _summarize_head(acc):
  rows = []
  for (name, direction, head), entry in sorted(acc.items()):
    k95 = np.concatenate(entry['b95'])
    k99 = np.concatenate(entry['b99'])
    nk = int(max(entry['nk']))
    rows.append(dict(
        input=name, direction=direction, head=head, rows=int(k95.size),
        key_count=nk,
        k95_median=percentile(k95, 0.5), k95_p95=percentile(k95, 0.95),
        k95_p99=percentile(k95, 0.99), k95_max=percentile(k95, 1.0),
        k99_median=percentile(k99, 0.5), k99_p95=percentile(k99, 0.95),
        k99_p99=percentile(k99, 0.99), k99_max=percentile(k99, 1.0),
        k95_over_16=int((k95 > 16).sum()), k95_over_32=int((k95 > 32).sum()),
        k99_over_32=int((k99 > 32).sum()), k99_over_64=int((k99 > 64).sum()),
    ))
  return rows


def _summarize_tile(acc):
  rows = []
  for (name, direction, head), entry in sorted(acc.items()):
    max95 = np.asarray(entry['max95'], dtype=np.int64)
    union95 = np.asarray(entry['union95'], dtype=np.int64)
    max99 = np.asarray(entry['max99'], dtype=np.int64)
    union99 = np.asarray(entry['union99'], dtype=np.int64)
    key_tiles = int(max(entry['key_tiles']))
    active = int(max(entry['active_key_tiles']))
    rows.append(dict(
        input=name, direction=direction, head=head,
        query_tiles=int(max95.size), key_tiles=key_tiles, active_key_tiles=active,
        max_budget95_median=percentile(max95, 0.5),
        max_budget95_max=percentile(max95, 1.0),
        union95_mean=float(union95.mean()),
        union95_p95=percentile(union95, 0.95), union95_max=percentile(union95, 1.0),
        union95_full=int((union95 >= active).sum()),
        physical_union95_mean=float(np.mean(entry['physical_union95'])),
        physical_union95_full=int((np.asarray(entry['physical_union95']) >= active).sum()),
        max_budget99_median=percentile(max99, 0.5),
        max_budget99_max=percentile(max99, 1.0),
        union99_mean=float(union99.mean()), union99_p95=percentile(union99, 0.95),
        union99_max=percentile(union99, 1.0),
        union99_full=int((union99 >= active).sum()),
        physical_union99_mean=float(np.mean(entry['physical_union99'])),
        physical_union99_full=int((np.asarray(entry['physical_union99']) >= active).sum()),
    ))
  return rows


def _summarize_ideal(acc):
  """Aggregate FP64-ideal errors per (config, method, group), for contrast."""
  rows = []
  for (config, method, name, direction, mask_group), items in sorted(acc.items()):
    rel = [item['relative_l2'] for item in items if item['relative_l2'] is not None]
    abs_ = [item['max_abs'] for item in items if item['max_abs'] is not None]
    rows.append(dict(
        config=config, method=method, input=name, direction=direction,
        mask_group=mask_group, rows=len(items),
        ideal_worst_rel_l2=max(rel) if rel else None,
        ideal_worst_max_abs=max(abs_) if abs_ else None,
    ))
  return rows


def _summarize_rows(acc):
  rows = []
  for (name, direction, head), entry in sorted(acc.items()):
    for K in KS:
      eps = np.concatenate(entry[f'eps{K}'])
      rows.append(dict(
          input=name, direction=direction, head=head, k=K, rows=int(eps.size),
          mean_eps=float(eps.mean()), median_eps=percentile(eps, 0.5),
          p99_eps=percentile(eps, 0.99), max_eps=percentile(eps, 1.0),
          frac_gt_half=float((eps > GT_EPS).mean()),
          frac_gt_tenth=float((eps > GT_EPS_SENSITIVE).mean()),
      ))
  return rows


# --------------------------------------------------------------------------- #
# Accuracy gate
# --------------------------------------------------------------------------- #
_BASELINE_CACHE = None


def baseline():
  global _BASELINE_CACHE
  if _BASELINE_CACHE is None:
    _BASELINE_CACHE = json.loads(
        shared.FROZEN_ACCURACY_BASELINE.read_text(encoding='utf-8'))
  return _BASELINE_CACHE


def event_hashes(events):
  hashes = {}
  for event in events:
    npz = event.path.relative_to(shared.FROZEN_CAPTURE_ROOT).as_posix()
    sidecar = event.path.with_suffix('.json').relative_to(
        shared.FROZEN_CAPTURE_ROOT).as_posix()
    hashes[npz] = verify.sha256(event.path)
    hashes[sidecar] = event.record_digest
  return hashes


def _expected_pairs(events, comparison):
  return {
      ((event.record['metadata']['input_name'], event.record['metadata']['direction'],
        str(event.path), i, head), comparison)
      for event in events for i in event.indices for head in range(4)
  }


def _compact_gate(gate, example_limit=5):
  """Trims per-row violation lists to bound the JSON size; keeps counts."""
  groups = []
  for group in gate.get('groups', []):
    violations = group.get('violations', [])
    trimmed = []
    for item in violations[:example_limit]:
      row = dict(item['row'])
      trimmed.append(dict(metric=item['metric'], row=row))
    groups.append(dict(
        input=group['input'], direction=group['direction'],
        mask_group=group['mask_group'], thresholds=group['thresholds'],
        metrics=_compact_metrics(group['metrics']),
        passed=group['passed'], violation_count=len(violations),
        violations_example=trimmed))
  gate['groups'] = groups
  return gate


def _compact_metrics(metrics):
  out = {}
  for metric, stats in metrics.items():
    worst = stats.get('worst')
    out[metric] = dict(
        median=stats.get('median'), p95=stats.get('p95'),
        worst=None if worst is None else {
            k: worst[k] for k in ('input', 'direction', 'i', 'head', 'key_count',
                                  'mask_group', 'relative_l2', 'max_abs',
                                  'nonfinite_count')},
    )
  return out


def run_gate(records, events, logger, before_hashes=None):
  """Full frozen gate + integrity for every ``(config, method)``.

  ``before_hashes`` maps every source path (target npz + sidecar, history npz)
  to its pre-run sha256.  Each path is re-hashed here; any change is reported as
  a concrete integrity failure instead of assuming the inputs are clean.
  """
  hashes = event_hashes(events)
  expected = {CAPTURE: _expected_pairs(events, CAPTURE),
              CANDIDATE: _expected_pairs(events, CANDIDATE)}
  failures = []
  inputs_unchanged = True
  if before_hashes is not None:
    for path, digest in before_hashes.items():
      if verify.sha256(Path(path)) != digest:
        failures.append(dict(event=str(path), error='source hash changed during run'))
    inputs_unchanged = not failures
  gates = {}
  for (config, method), rows in records.items():
    comparison = CAPTURE if config == 'capture' else CANDIDATE
    observed = {(tuple(row[field] for field in
                       ('input', 'direction', 'source_event', 'i', 'head')),
                 row['comparison']) for row in rows}
    reasons = accuracy_gate.integrity_errors(
        rows, expected[comparison], failures=failures,
        inputs_unchanged=inputs_unchanged)
    if len(observed) != len(rows):
      reasons.append('duplicate metric rows')
    if comparison == CANDIDATE and len(rows) != len(expected[CANDIDATE]):
      reasons.append(f'expected {len(expected[CANDIDATE])} rows, got {len(rows)}')
    try:
      gate = accuracy_gate.evaluate(rows, hashes, baseline())
    except (KeyError, ValueError, TypeError) as exc:
      gate = dict(status='failed', passed=False, violation_count=None,
                  reasons=[f'gate error: {exc}'])
    gate = _compact_gate(dict(gate))
    gate['integrity_reasons'] = reasons
    gate['row_count'] = len(rows)
    gate['unique_count'] = len(observed)
    gate['inputs_unchanged'] = inputs_unchanged
    gate['failures'] = failures
    gates[f'{config}:{method}'] = gate
    logger(f'gate {config}:{method}: {gate["status"]} '
           f'({gate.get("violation_count", "?")} violations, {len(rows)} rows, '
           f'integrity={len(reasons)})')
  return gates


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _cost_rows(cost_acc):
  rows = []
  dense_blocks = cost_acc.get('dense', {}).get('pv_blocks') or 0.0
  for config, totals in sorted(cost_acc.items()):
    blocks = totals['pv_blocks']
    rows.append(dict(
        config=config, rows=totals['rows'], pv_blocks=blocks,
        unique_keys_per_i_head=totals['unique_keys_per_i_head'],
        empty_key_tiles=totals['empty_key_tiles'],
        query_tiles=totals['query_tiles'], key_tiles=totals['key_tiles'],
        dense_pv_blocks=dense_blocks,
        block_saving=(1.0 - blocks / dense_blocks) if dense_blocks else None))
  return rows


def _config_summary(gates, cost_acc):
  rows = []
  for key, gate in sorted(gates.items()):
    config, method = key.split(':', 1)
    groups = gate.get('groups', [])
    worst = max((g['metrics']['relative_l2']['worst']['relative_l2']
                 for g in groups
                 if g['metrics']['relative_l2']['worst'] is not None), default=None)
    rows.append(dict(
        config=config, method=method, status=gate['status'],
        violations=gate.get('violation_count'),
        rows=gate['row_count'], unique=gate['unique_count'],
        integrity=';'.join(gate['integrity_reasons']),
        worst_rel_l2=worst,
        pv_blocks=cost_acc.get(config, {}).get('pv_blocks'),
    ))
  return rows


def _equal_cost_summary(gates, allocations, history):
  """Per (input, direction, tier, strategy): matched physical cost and gate."""
  rows = []
  for key, payload in sorted(allocations.items()):
    name, direction, tier, strategy = key
    config = f'alloc_{strategy}_{tier}'
    gate = gates.get(f'{config}:{PRIMARY_METHOD}', {})
    scoped = [g for g in gate.get('groups', [])
              if g['input'] == name and g['direction'] == direction]
    violations = sum(g['violation_count'] for g in scoped)
    status = 'passed' if scoped and all(g['passed'] for g in scoped) else 'failed'
    rows.append(dict(
        input=name, direction=direction, tier=tier, strategy=strategy,
        tier_history_cost=payload['tier_history_cost'],
        anchor_blocks=payload['anchor_slots'], actual_blocks=payload['actual'],
        matched_spread=payload['matched_spread'],
        cost_matched=payload['cost_matched'], saturated=payload['saturated'],
        grid_rows=json.dumps(payload['grid'].tolist()),
        status=status, violations=violations,
    ))
  return rows


def write_plots(result_dir, cost_rows, head_rows, row_rows, equal_rows,
                config_rows):
  """PNG curves via the workspace PIL helper (no matplotlib / no installs)."""
  result_dir = Path(result_dir)
  notes = []
  try:
    from topk_exp2_plot import Panel, draw_curve
    from PIL import Image, ImageDraw
  except Exception as exc:  # pragma: no cover
    return [f'PIL helper unavailable: {exc}']
  BG, FG, GRID = (255, 255, 255), (20, 20, 20), (220, 220, 220)
  colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
            (148, 103, 189), (140, 86, 75)]

  def make_png(path, panels, legend):
    width, height = 1200, 460 if len(panels) == 2 else 840
    image = Image.new('RGB', (width, height), BG)
    draw = ImageDraw.Draw(image)
    color_by_label = dict(legend)
    for box, title, xlabel, ylabel, xs, series in panels:
      panel = Panel(draw, box, title, xlabel, ylabel, None)
      ymax = max((max(v) for v in series.values()), default=1.0) or 1.0
      panel.ymax = ymax
      panel.frame()
      for index, (label, ys) in enumerate(series.items()):
        draw_curve(panel, xs, ys, color_by_label.get(label, colors[index % len(colors)]))
    for index, (label, color) in enumerate(legend):
      y = height - 50 + (index % 3) * 14
      x = 70 + (index // 3) * 260
      draw.line([(x, y), (x + 26, y)], fill=color, width=3)
      draw.text((x + 30, y - 6), label, fill=FG)
    image.save(path)
    return str(path)

  gated = {row['config']: row for row in config_rows
           if row['method'] == PRIMARY_METHOD}
  # Plot 1: gate violations vs K, per family (mean_comp).
  families = {'rowup': [], 'union': []}
  for K in KS:
    families['rowup'].append((K, gated.get(f'rowsupK{K}', {}).get('violations')
                              or 0))
    families['union'].append((K, gated.get(f'unionK{K}', {}).get('violations')
                              or 0))
  xs = [K for K, _ in families['union']]
  series = {
      'rowup violations': [v for _, v in families['rowup']],
      'union violations': [v for _, v in families['union']],
  }
  notes.append(make_png(
      result_dir / 'violations_vs_k.png',
      [((70, 40, 1130, 360), 'Gate violations vs K (mean_comp, 5200 rows)',
        'K', 'violations', xs, series)],
      [(label, colors[i]) for i, label in enumerate(series)],
  ))
  # Plot 2: PV blocks vs K, and mean dropped mass vs K.
  cost = {row['config']: row for row in cost_rows}
  blocks = {'rowup pv_blocks': [cost.get(f'rowsupK{K}', {}).get('pv_blocks') or 0
                                for K in KS],
            'union pv_blocks': [cost.get(f'unionK{K}', {}).get('pv_blocks') or 0
                                for K in KS]}
  mass = {}
  for name in INPUTS:
    mass[name] = []
    for K in KS:
      vals = [row['mean_eps'] for row in row_rows
              if row['k'] == K and row['input'] == name]
      mass[name].append(float(np.mean(vals)) if vals else 0.0)
  notes.append(make_png(
      result_dir / 'cost_and_mass_vs_k.png',
      [((70, 40, 560, 360), 'Executed PV blocks vs K', 'K', 'pv_blocks', KS,
        blocks),
       ((640, 40, 1130, 360), 'Mean dropped mass vs K', 'K', 'mean eps', KS,
        mass)],
      [(label, colors[i]) for i, label in enumerate(blocks)]
      + [(name, colors[i + 2]) for i, name in enumerate(INPUTS)],
  ))
  return notes


def write_deliverables(result_dir, tmp_dir, payload):
  result_dir = Path(result_dir)
  tmp_dir = Path(tmp_dir)
  result_dir.mkdir(parents=True, exist_ok=True)
  tmp_dir.mkdir(parents=True, exist_ok=True)
  write_csv(result_dir / 'row_summary.csv', ROW_FIELDS, payload['row_rows'])
  write_csv(result_dir / 'head_summary.csv', HEAD_FIELDS, payload['head_rows'])
  write_csv(result_dir / 'tile_summary.csv', TILE_FIELDS, payload['tile_rows'])
  write_csv(result_dir / 'cost.csv', COST_FIELDS, payload['cost_rows'])
  write_csv(result_dir / 'config_summary.csv', CONFIG_FIELDS,
            payload['config_rows'])
  write_csv(result_dir / 'equal_cost.csv', EQUAL_FIELDS, payload['equal_rows'])
  write_json(result_dir / 'accuracy_gate.json', payload['gates'])
  write_json(result_dir / 'coverage.json', payload['coverage'])
  write_json(result_dir / 'run_summary.json', payload['summary'])
  write_json(result_dir / 'sources.json', payload['sources'])
  write_csv(result_dir / 'fp64_ideal.csv', IDEAL_FIELDS, payload['ideal_rows'])
  notes = write_plots(result_dir, payload['cost_rows'], payload['head_rows'],
                      payload['row_rows'], payload['equal_rows'],
                      payload['config_rows'])
  write_config_error_dumps(result_dir, payload['records'])
  with (tmp_dir / 'gate_records.jsonl').open('w') as handle:
    for key, rows in payload['records'].items():
      for row in rows:
        handle.write(json.dumps({'config': key, **row}, default=str) + '\n')
  return notes


ERROR_FIELDS = ['config', 'method', 'comparison', 'input', 'direction',
                'source_event', 'i', 'head', 'mask_group', 'key_count',
                'relative_l2', 'max_abs', 'worst_query', 'worst_channel',
                'nonfinite_count']


def write_config_error_dumps(result_dir, records):
  """Per-config full error dump: 5,200 capture + 5,200 candidate = 10,400 rows.

  Each ``(config, method)`` CSV keeps every metric row (no trimming) so the
  gate can be re-checked offline.  The ``capture`` rows are repeated under every
  candidate config so each file is self-contained.
  """
  errors_dir = Path(result_dir) / 'errors'
  errors_dir.mkdir(parents=True, exist_ok=True)
  capture_rows = records.get(('capture', PRIMARY_METHOD), [])
  for (config, method), rows in sorted(records.items()):
    if config == 'capture':
      continue
    path = errors_dir / f'{config}__{method}.csv'
    with path.open('w', newline='') as handle:
      writer = csv.DictWriter(handle, fieldnames=ERROR_FIELDS)
      writer.writeheader()
      for row in capture_rows:
        writer.writerow({'config': config, 'method': method, **{
            key: row.get(key) for key in ERROR_FIELDS if key not in (
                'config', 'method')}})
      for row in rows:
        writer.writerow({'config': config, 'method': method, **{
            key: row.get(key) for key in ERROR_FIELDS if key not in (
                'config', 'method')}})


ROW_FIELDS = ['input', 'direction', 'head', 'k', 'rows', 'mean_eps', 'median_eps',
              'p99_eps', 'max_eps', 'frac_gt_half', 'frac_gt_tenth']
HEAD_FIELDS = ['input', 'direction', 'head', 'rows', 'key_count', 'k95_median',
               'k95_p95', 'k95_p99', 'k95_max', 'k99_median', 'k99_p95',
               'k99_p99', 'k99_max', 'k95_over_16', 'k95_over_32', 'k99_over_32',
               'k99_over_64']
TILE_FIELDS = ['input', 'direction', 'head', 'query_tiles', 'key_tiles', 'active_key_tiles',
               'max_budget95_median', 'max_budget95_max', 'union95_mean',
               'union95_p95', 'union95_max', 'union95_full', 'max_budget99_median',
               'max_budget99_max', 'union99_mean', 'union99_p95', 'union99_max',
               'union99_full', 'physical_union95_mean', 'physical_union95_full',
               'physical_union99_mean', 'physical_union99_full']
COST_FIELDS = ['config', 'rows', 'pv_blocks', 'unique_keys_per_i_head', 'empty_key_tiles',
               'query_tiles', 'key_tiles', 'dense_pv_blocks', 'block_saving']
CONFIG_FIELDS = ['config', 'method', 'status', 'violations', 'rows', 'unique',
                 'integrity', 'worst_rel_l2', 'pv_blocks']
EQUAL_FIELDS = ['input', 'direction', 'tier', 'strategy', 'tier_history_cost',
                'anchor_blocks', 'actual_blocks', 'matched_spread',
                'cost_matched', 'saturated', 'grid_rows', 'status', 'violations']
IDEAL_FIELDS = ['config', 'method', 'input', 'direction', 'mask_group', 'rows',
                'ideal_worst_rel_l2', 'ideal_worst_max_abs']


# --------------------------------------------------------------------------- #
# Coverage / provenance
# --------------------------------------------------------------------------- #
def build_coverage(events):
  coverage = defaultdict(lambda: {'events': 0, 'i': 0, 'valid_rows': 0,
                                  'key_counts': set()})
  for event in events:
    meta = event.record['metadata']
    key = (meta['input_name'], meta['direction'])
    raw = shared.load_raw(event)
    for t, i in enumerate(event.indices):
      nk = int(raw['mask'][t, 0, 0].sum())
      entry = coverage[key]
      entry['events'] = entry['events'] + (1 if t == 0 else 0)
      entry['i'] += 1
      entry['key_counts'].add(nk)
      if nk:
        entry['valid_rows'] += 4
  result = {}
  for (name, direction), entry in coverage.items():
    result[f'{name}/{direction}'] = dict(
        events=entry['events'], i=entry['i'], valid_rows=entry['valid_rows'],
        key_counts=sorted(entry['key_counts']),
    )
  return result


def build_sources(events, history):
  sources = {'module': {
      'path': str(MODULE_FILE),
      'sha256': sha256_file(MODULE_FILE),
  }, 'target_events': {}, 'history': {}}
  for event in events:
    meta = event.record['metadata']
    rel = event.path.relative_to(shared.FROZEN_CAPTURE_ROOT).as_posix()
    sources['target_events'][rel] = {
        'sha256': verify.sha256(event.path),
        'sidecar_sha256': event.record_digest,
        'input': meta['input_name'], 'direction': meta['direction'],
        'block': meta['layer'] + 1, 'recycle': meta['recycle'],
    }
  for (name, direction), payload in history.items():
    sources['history'][f'{name}/{direction}'] = {
        'label': payload['label'], 'events': [
            {'source': event.path.relative_to(PROJECT_ROOT).as_posix(),
             'sha256': verify.sha256(event.path)}
            for event in payload['events']],
        'common_order': payload['common_order'].tolist(),
    }
  return sources


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #
def smoke(logger=print):
  """Tiny self-test: synthetic rows + one frozen event, no heavy compute."""
  rng = np.random.default_rng(0)
  p = np.array([[0.6, 0.3, 0.05, 0.03, 0.02],
                [0.25, 0.25, 0.25, 0.25, 0.0]])
  order = shared.support_order(p)
  assert order[0, 0] == 0 and order[1, 0] == 0, 'tie-break by smaller key'
  b95 = row_budget(p, order, 0.95)
  assert list(b95) == [3, 4], f'row_budget wrong: {b95}'
  keys = np.array([0, 1, 2, 64, 65])
  support, counts = tile_union_support_from_budgets(order, keys, np.array([2, 4]))
  assert counts[0] == 2, f'union tiles wrong: {counts}'
  values = rng.normal(size=(5, 32))
  outputs, eps = retained_outputs(p, values, np.ones_like(p, dtype=bool))
  ref = p @ values
  assert np.allclose(outputs['u'], ref), 'dense U mismatch'
  assert np.allclose(eps, 0.0), 'dense eps nonzero'
  # all-masked handling
  zero_support = np.zeros((2, 5), dtype=bool)
  outputs0, eps0 = retained_outputs(p, values, zero_support)
  assert np.allclose(outputs0['u'], 0.0) and np.all(eps0 == 1.0)
  alloc = largest_remainder(3, np.array([0.5, 0.5, 0.0]), np.array([2, 2, 2]))
  assert alloc.sum() == 3, f'allocation sum wrong {alloc}'
  logger('synthetic checks passed')

  events, _ = frozen_events(names=['theta'], directions=['starting'])
  event = events[0]
  raw = shared.load_raw(event)
  query, key, value, bias = shared.operands_from_raw(raw, event.record['metadata'])
  meta = event.record['metadata']
  mask = raw['mask'][0, 0, 0]
  p_head, keys_head = _head_probabilities(
      query[0][:, 0], key[0][:, 0], bias[0], mask, float(meta['scale']))
  total = p_head.sum(axis=1)
  assert np.allclose(total, 1.0), 'softmax rows must sum to one'
  assert keys_head.size == int(mask.sum())
  logger(f'frozen theta event OK: {keys_head.size} valid keys, '
         f'p shape {p_head.shape}')
  logger('smoke complete')
  return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def activate_configs(ks=GATED_KS):
  """Rebuilds the module-level gated configs for the requested fixed K set."""
  global CONFIGS, CONFIG_METHODS
  selected = set(int(k) for k in ks)
  CONFIGS = gated_configs(selected)
  CONFIG_METHODS = {c.name: (
      METHODS if c.kind in ('rowsup_K', 'rowsup_adapt', 'union_K',
                            'union_adapt') else (PRIMARY_METHOD,))
      for c in CONFIGS}
  return CONFIGS


def run(inputs, directions, result_dir, tmp_dir, logger=print, target=('r10', 'b16'),
        ks=None):
  t0 = time.time()
  activate_configs(GATED_KS if ks is None else ks)
  if tuple(target) != ('r10', 'b16'):
    raise SystemExit(
        f'unsupported target block/recycle {target}: the frozen captures are only '
        'recycle 10, block 16 (theta/beta/demo, seed 1). Re-run without overrides '
        'or supply an aligned capture set.')
  result_dir = Path(result_dir)
  tmp_dir = Path(tmp_dir)
  tmp_dir.mkdir(parents=True, exist_ok=True)
  log_path = tmp_dir / 'run.log'

  def log(message):
    stamp = f'[{time.time() - t0:8.1f}s] {message}'
    logger(stamp)
    with log_path.open('a') as handle:
      handle.write(stamp + '\n')

  events, _ = frozen_events(names=inputs, directions=directions)
  log(f'target: {len(events)} events, {sum(len(e.indices) for e in events)} i')
  coverage = build_coverage(events)
  mask_nonempty = defaultdict(lambda: defaultdict(list))
  for event in events:
    meta = event.record['metadata']
    raw = shared.load_raw(event)
    for t in range(len(event.indices)):
      tiles = _tiles_of(shared.valid_keys(raw['mask'][t, 0, 0]))
      mask_nonempty[meta['input_name']][meta['direction']].append(int(tiles.size))

  before_hashes = {}
  for event in events:
    before_hashes[str(event.path)] = verify.sha256(event.path)
    before_hashes[str(event.path.with_suffix('.json'))] = verify.sha256(
        event.path.with_suffix('.json'))
  for name in inputs:
    for direction in directions:
      historical_events, _ = history_events(name, direction)
      for event in historical_events:
        for path in (event.path, event.path.with_suffix('.json')):
          before_hashes[str(path)] = verify.sha256(path)
  fingerprint = hashlib.sha256(json.dumps(
      {'module': sha256_file(MODULE_FILE), 'sources': before_hashes,
       'configs': [c.name for c in CONFIGS]}, sort_keys=True).encode()).hexdigest()[:16]
  history_cache = tmp_dir / f'history-{fingerprint}.pkl'
  if history_cache.exists():
    with history_cache.open('rb') as handle:
      history = pickle.load(handle)
    log('Loaded verified history cache')
  else:
    history = history_pass(log, inputs)
    with history_cache.open('wb') as handle:
      pickle.dump(history, handle, protocol=pickle.HIGHEST_PROTOCOL)
  log(f'hashed {len(before_hashes)} source files before the run')
  allocations = select_budgets(history, log)
  result_dir.mkdir(parents=True, exist_ok=True)
  write_json(result_dir / 'locked_allocations.json', {
      '|'.join(key): {'grid': value['grid'].tolist(),
                      'actual_blocks': value['actual']}
      for key, value in allocations.items()})
  (records, head_rows, tile_rows, row_rows, cost_acc, ideal_rows) = target_pass(
      events, allocations, history, log,
      checkpoint=tmp_dir / f'target-{fingerprint}.pkl')
  gates = run_gate(records, events, log, before_hashes=before_hashes)
  cost_rows = _cost_rows(cost_acc)
  config_rows = _config_summary(gates, cost_acc)
  equal_rows = _equal_cost_summary(gates, allocations, history)
  sources = build_sources(events, history)
  summary = dict(
      module=str(MODULE_FILE), module_sha256=sha256_file(MODULE_FILE),
      target_root=str(shared.FROZEN_CAPTURE_ROOT),
      history_root=str(CAPTURE_ROOT),
      inputs=list(inputs), directions=list(directions), q_tile=QTILE, k_tile=KTILE,
      configs=[dict(name=c.name, kind=c.kind, param=c.param, note=c.note)
               for c in CONFIGS],
      methods=list(METHODS), primary_method=PRIMARY_METHOD,
      write_back=('bfloat16 (gate scores the BF16-written candidate); '
                  'fp64_ideal.csv reports the pre-rounding FP64 ideal'),
      gate_summary={k: {'status': v['status'], 'violations': v.get('violation_count'),
                        'rows': v['row_count'], 'unique': v['unique_count'],
                        'integrity': v['integrity_reasons']}
                    for k, v in gates.items()},
      elapsed_seconds=time.time() - t0,
  )
  notes = write_deliverables(result_dir, tmp_dir, dict(
      records=records, head_rows=head_rows, tile_rows=tile_rows, row_rows=row_rows,
      cost_rows=cost_rows, config_rows=config_rows, equal_rows=equal_rows,
      gates=gates, coverage=coverage, summary=summary, sources=sources,
      ideal_rows=ideal_rows))
  summary['plots'] = notes
  write_json(result_dir / 'run_summary.json', summary)
  log(f'done in {time.time() - t0:.1f}s; results in {result_dir}')
  return 0


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest='command', required=True)
  smoke_parser = sub.add_parser('smoke', help='synthetic + single-event self-test')
  smoke_parser.add_argument('--input', choices=INPUTS, default='theta')
  smoke_parser.add_argument('--direction', choices=DIRECTIONS, default='starting')
  run_parser = sub.add_parser('run', help='full pipeline')
  run_parser.add_argument('--input', nargs='+', choices=INPUTS, default=list(INPUTS))
  run_parser.add_argument('--direction', nargs='+', choices=DIRECTIONS,
                          default=list(DIRECTIONS))
  run_parser.add_argument('--output-dir', type=Path, default=RESULT_ROOT)
  run_parser.add_argument('--tmp-dir', type=Path, default=TMP_ROOT)
  run_parser.add_argument('--block', type=int, default=16,
                          help='target block (only 16 is captured; others rejected)')
  run_parser.add_argument('--recycle', type=int, default=10,
                          help='target recycle (only 10 is captured; others rejected)')
  run_parser.add_argument('--k', nargs='+', type=int, default=list(GATED_KS),
                          help='fixed K values to gate (default: 1 4 8 16 32 64)')
  args = parser.parse_args(argv)
  if args.command == 'smoke':
    return smoke()
  unsupported = [token for token in _unsupported_requests(args)]
  if unsupported:
    raise SystemExit(
        'Unsupported arguments for experiment 3: ' + '; '.join(unsupported)
        + '. The frozen target captures are only seed 1, recycle 10, block 16 '
          '(theta/beta/demo). Available fixed K here: '
        + ' '.join(map(str, GATED_KS)) + '.')
  return run(tuple(args.input), tuple(args.direction), args.output_dir,
             args.tmp_dir, target=(f'r{args.recycle}', f'b{args.block}'),
             ks=tuple(args.k))


def _unsupported_requests(args):
  reasons = []
  if args.block != 16:
    reasons.append(f'block={args.block} (only block 16 is captured)')
  if args.recycle != 10:
    reasons.append(f'recycle={args.recycle} (only recycle 10 is captured)')
  extra = sorted(set(args.k) - set(GATED_KS))
  if extra:
    reasons.append(f'k={extra} (supported K: {list(GATED_KS)})')
  return reasons


if __name__ == '__main__':
  raise SystemExit(main())
