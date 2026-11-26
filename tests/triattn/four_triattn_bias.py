"""Measure frozen pair-bias ordering and cross-i key-tile probability mass."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

import verify
from mod.triattn import sageattention2pp as base
from mod.triattn import shared_bias_order


KEY_TILE = base._KEY_TILE
BUDGETS = (1, 2, 4, 8, 16)
LOW_MASS = 0.01
FEATURE_ROOT = Path(__file__).resolve().parents[3] / 'data/af3_capture/features'


def write_csv(path, rows):
  with path.open('w', newline='') as handle:
    if rows:
      writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
      writer.writeheader()
      writer.writerows(rows)


def feature_geometry(root, name, n):
  path = root / name / 'seed-1.npz'
  with np.load(path, allow_pickle=False) as data:
    valid, chain, residue = (data[k] for k in ('seq_mask', 'asym_id', 'residue_index'))
  if any(a.shape != (n,) for a in (valid, chain, residue)) or not np.array_equal(valid, chain > 0):
    raise ValueError(f'Cannot align captured token axes with {path}')
  return (valid, chain, residue), dict(path=str(path), sha256=verify.sha256(path))


def distance_order(geometry, q_tile, k_tiles):
  valid, chain, residue = geometry
  length = len(valid)
  key_valid = valid.reshape(k_tiles, KEY_TILE)
  key_chain = chain.reshape(k_tiles, KEY_TILE)
  key_residue = residue.reshape(k_tiles, KEY_TILE)
  orders = []
  for start in range(0, length, q_tile):
    q = slice(start, start + q_tile)
    same = (chain[q, None, None] == key_chain[None, :, :])
    aligned = same & valid[q, None, None] & key_valid[None, :, :]
    distance = np.abs(residue[q, None, None] - key_residue[None, :, :])
    nearest = np.where(aligned, distance, np.inf).min(axis=(0, 2))
    orders.append(np.argsort(nearest, kind='stable'))
  return np.stack(orders)


def tile_mass(q, k, bias, mask, scale):
  keys = np.flatnonzero(mask)
  scores = q.astype(np.float64) @ k[keys].astype(np.float64).T
  scores *= scale
  scores += bias[:, keys]
  scores -= scores.max(axis=1, keepdims=True)
  np.exp(scores, out=scores)
  scores /= scores.sum(axis=1, keepdims=True)
  mass = np.zeros((len(q), len(mask) // KEY_TILE), dtype=np.float64)
  for tile in np.unique(keys // KEY_TILE):
    lo, hi = np.searchsorted(keys, (tile * KEY_TILE, (tile + 1) * KEY_TILE))
    mass[:, tile] = scores[:, lo:hi].sum(axis=1)
  np.testing.assert_allclose(mass.sum(axis=1), 1., rtol=0, atol=1e-12)
  return mass.astype(np.float32)


def coverage(mass, bias_order, dist_order, active, valid, q_tile, common):
  scores = defaultdict(list)
  row_indices = []
  for block, start in enumerate(range(0, len(mass), q_tile)):
    q = np.arange(start, min(start + q_tile, len(mass)))
    q = q[valid[q]]
    if not len(q):
      continue
    rows = mass[q]
    row_indices.extend(q)
    ideal = np.argsort(-rows.max(axis=0), kind='stable')
    options = dict(natural=np.arange(len(active)), distance=dist_order[block],
                   bias=bias_order[block], ideal_shared=ideal)
    for strategy, order in options.items():
      order = order[active[order]]
      scores[strategy].append(np.cumsum(rows[:, order], axis=1))
    scores['ideal_per_query'].append(np.cumsum(np.sort(rows[:, active], axis=1)[:, ::-1], axis=1))
  for strategy, parts in scores.items():
    values = np.concatenate(parts)
    for budget in BUDGETS:
      actual = min(values.shape[1], budget)
      mass = values[:, actual - 1]
      yield dict(**common, strategy=strategy, budget=budget, active_tiles=values.shape[1],
                 visited_tiles=actual, query_rows=len(mass), mean_coverage=float(mass.mean(dtype=np.float64)),
                 minimum_coverage=float(mass.min()), worst_query=int(row_indices[mass.argmin()]))


def key_chain_class(geometry):
  valid, chain, _ = geometry
  chain = chain.reshape(-1, KEY_TILE)
  same = (chain[None, :, :] == geometry[1][:, None, None]) & (chain[None, :, :] != 0)
  others = (chain[None, :, :] != geometry[1][:, None, None]) & (chain[None, :, :] != 0)
  return {
      'all_valid_queries': np.broadcast_to(valid[:, None], same.shape[:2]),
      'same_chain_only': valid[:, None] & same.any(axis=-1) & ~others.any(axis=-1),
      'cross_chain_only': valid[:, None] & ~same.any(axis=-1) & others.any(axis=-1),
      'mixed_key_tile': valid[:, None] & same.any(axis=-1) & others.any(axis=-1),
  }


def event_data(event, raw, geometry, bias, bias_order, distance, group, root):
  meta = event.record['metadata']
  q, k = (verify.decode_bfloat16(raw[name]) for name in ('query', 'key'))
  n, q_tile, k_tiles = len(bias[0]), min(len(bias[0]), base._QUERY_TILE), len(bias[0]) // KEY_TILE
  valid = geometry[0]
  mask = raw['mask'][:, 0, 0]
  if np.any(mask & ~valid) or np.any(mask.any(axis=1) & ~valid[list(event.indices)]):
    raise ValueError(f'Mask is not aligned to the frozen token features: {event.path}')
  count = mask.reshape(len(mask), k_tiles, KEY_TILE).sum(axis=-1)
  scaled = np.zeros((len(mask), len(bias), n, k_tiles), np.float32)
  rows = []
  for local, index in enumerate(event.indices):
    if not mask[local].any():
      continue
    for head in range(len(bias)):
      mass = tile_mass(q[local, :, head], k[local, :, head], bias[head], mask[local], meta['scale'])
      scaled[local, head] = mass
      common = dict(input=meta['input_name'], direction=meta['direction'],
                    bias_sha256=group, i=index, head=head)
      rows.extend(coverage(mass, bias_order[head], distance, count[local] > 0, valid, q_tile, common))
  path = root / f'{event.path.stem}.npz'
  np.savez_compressed(path, mass=scaled, valid_key_counts=count, indices=event.indices)
  return path, rows


def group_statistics(paths, identity, geometry):
  valid, _, _ = geometry
  categories = key_chain_class(geometry)
  minimum = maximum = support = None
  masked = active = 0
  for path in paths:
    with np.load(path, allow_pickle=False) as data:
      mass, counts = data['mass'], data['valid_key_counts']
    if support is None:
      maximum = np.zeros(mass.shape[1:], np.float32)
      minimum = np.full(mass.shape[1:], np.inf, np.float32)
      support = np.zeros(counts.shape[1], np.int32)
    present = counts > 0
    support += present.sum(axis=0)
    active += int(present.any(axis=1).sum())
    masked += int((~present.any(axis=1)).sum())
    include = present[:, None, None, :]
    maximum = np.maximum(maximum, np.where(include, mass, 0.).max(axis=0))
    minimum = np.minimum(minimum, np.where(include, mass, np.inf).min(axis=0))
  if active == 0:
    return [], []
  always_low = (support >= 2) & (maximum <= LOW_MASS) & valid[:, None]
  sometimes = (support >= 2) & (minimum <= LOW_MASS) & (maximum > LOW_MASS)
  distribution = []
  for name, category in categories.items():
    for head in range(len(maximum)):
      population = category & (support >= 2)
      distribution.append(dict(
          **identity, head=head, key_tile_category=name, active_i=active, all_masked_i=masked,
          opportunities=int(population.sum()), always_low=int((population & always_low[head]).sum()),
          sometimes_high=int((population & sometimes[head]).sum()),
          always_high=int((population & (minimum[head] > LOW_MASS)).sum()),
          single_i_support=int((category & (support == 1)).sum()),
          empty_support=int((category & (support == 0)).sum()),
      ))
  deletion = []
  for path in paths:
    with np.load(path, allow_pickle=False) as data:
      for index, mass, counts in zip(data['indices'], data['mass'], data['valid_key_counts'], strict=True):
        if not counts.any():
          continue
        removed = np.where(always_low, mass, 0.).sum(axis=-1)[:, valid]
        for head, row in enumerate(removed):
          deletion.append(dict(**identity, head=head, i=int(index),
                               mean_deleted_mass=float(row.mean(dtype=np.float64)),
                               maximum_deleted_mass=float(row.max())))
  return distribution, deletion


def analyze(args):
  out = args.output_dir.resolve()
  mass_dir = out / 'tile-mass'
  mass_dir.mkdir(parents=True, exist_ok=False)
  names = (args.input,) if args.input else tuple(verify.RUNS)
  directions = (args.direction,) if args.direction else tuple(verify.DIRECTIONS)
  events, _ = verify.discover(args.capture_root, names, directions)
  coverage_rows, sources, identities = [], [], {}
  groups = defaultdict(list)
  geometry = {}
  digest_orders = {}
  for name in names:
    geometry[name], identities[name] = feature_geometry(args.features, name, verify.RUNS[name].tokens)
  for event in events:
    raw = verify.load_event(event)
    meta = event.record['metadata']
    name, direction = meta['input_name'], meta['direction']
    q_tile = min(event.token_count, base._QUERY_TILE)
    bias_sha = hashlib.sha256(raw['bias'].tobytes()).hexdigest()
    group = name, direction, bias_sha
    bias = verify.decode_bfloat16(raw['bias'][0])
    if group not in digest_orders:
      order = np.asarray(jax.device_get(shared_bias_order.key_order(bias, event.token_count, q_tile)))
      distance = distance_order(geometry[name], q_tile, event.token_count // KEY_TILE)
      digest_orders[group] = order, distance
    path, rows = event_data(event, raw, geometry[name], bias, *digest_orders[group], bias_sha, mass_dir)
    groups[group].append(path)
    coverage_rows.extend(rows)
    sources.append(dict(
        input=name, direction=direction, bias_sha256=bias_sha,
        path=str(event.path), sha256=verify.sha256(event.path), shape=list(raw['bias'].shape),
        dtype='bfloat16', chunk=[meta['chunk_start'], meta['chunk_end']],
        indices=list(event.indices), mass_path=str(path.relative_to(out)),
    ))
    print(f'{name}/{direction}: {event.path.name}', flush=True)
  distribution, deletion, preprocessing = [], [], []
  for (name, direction, digest), paths in groups.items():
    identity = dict(input=name, direction=direction, bias_sha256=digest)
    stats, removed = group_statistics(paths, identity, geometry[name])
    distribution.extend(stats)
    deletion.extend(removed)
    n = verify.RUNS[name].tokens
    active = stats[0]['active_i'] if stats else 0
    preprocessing.append(dict(
        **identity, matching_events=len(paths), active_i=active, all_masked_i=stats[0]['all_masked_i'] if stats else None,
        bias_elements=4*n*n, keys_per_tile=KEY_TILE, query_rows_per_block=min(n, base._QUERY_TILE),
        bias_elements_per_active_i=(4*n*n/active if active else None),
        shareable_order_indices=digest_orders[name, direction, digest][0].size,
    ))
  write_csv(out / 'coverage.csv', coverage_rows)
  write_csv(out / 'cross-i.csv', distribution)
  write_csv(out / 'cumulative-low-mass.csv', deletion)
  write_csv(out / 'preprocessing.csv', preprocessing)
  (out / 'sources.json').write_text(json.dumps(dict(
      low_mass=LOW_MASS, features=identities, events=sources,
  ), indent=2) + '\n')
  return 0


def register(commands):
  parser = commands.add_parser('bias-diagnostics', help='compare shared orders with FP64 probability mass')
  parser.add_argument('--input', choices=tuple(verify.RUNS))
  parser.add_argument('--direction', choices=tuple(verify.DIRECTIONS))
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--capture-root', type=Path, default=verify.DEFAULT_CAPTURE_ROOT)
  parser.add_argument('--features', type=Path, default=FEATURE_ROOT)
  parser.set_defaults(action=analyze)
