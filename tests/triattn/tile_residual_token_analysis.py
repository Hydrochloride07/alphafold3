#!/usr/bin/env python3
"""Compare high-error query positions across recycles and blocks."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from mod.triattn import sageattention2pp as base


HOT_FRACTION = 0.05
NEAR_RADII = (4, 16)
METRICS = (
    'jaccard', 'null_jaccard', 'near4', 'null_near4', 'near16', 'null_near16',
    'median_distance', 'null_median_distance', 'spearman',
)


def _hot_positions(errors):
  """Top 5 percent, resolving ties by token order and excluding exact zero."""
  count = math.ceil(HOT_FRACTION * errors.size)
  eligible = np.flatnonzero(errors > 0)
  order = np.argsort(-errors[eligible], kind='stable')[:count]
  return np.sort(eligible[order])


def _nearest_distance(points, targets):
  """Finds the nearest sorted target on the linear token axis."""
  after = np.searchsorted(targets, points)
  left = targets[np.maximum(after - 1, 0)]
  right = targets[np.minimum(after, len(targets) - 1)]
  return np.minimum(np.abs(points - left), np.abs(points - right))


def _similarity(positions, a, b):
  if not a.size or not b.size:
    return (None,) * (len(METRICS) - 1)

  # Enumerate circular shifts of the second profile over valid positions.
  # Shift zero is observed. Distances are measured on the original token axis.
  shifted_b = (b[None, :] + np.arange(len(positions))[:, None]) % len(positions)
  a_positions = positions[a]
  from_b = _nearest_distance(positions, a_positions)[shifted_b]
  from_a = np.stack([_nearest_distance(a_positions, row) for row in np.sort(positions[shifted_b])])
  matched = (from_b == 0).sum(axis=1)
  jaccard = matched / (a.size + b.size - matched)
  medians = np.median(np.concatenate((from_a, from_b), axis=1), axis=1)
  near = tuple(0.5 * ((from_a <= radius).mean(axis=1) + (from_b <= radius).mean(axis=1))
               for radius in NEAR_RADII)
  return tuple(float(value) for statistic in (jaccard, *near, medians)
               for value in (statistic[0], statistic[1:].mean()))


def _axis(a, b):
  if a['block'] == b['block']:
    return 'recycle'
  if a['recycle'] == b['recycle']:
    return 'block'
  return 'recycle_and_block'


def _rows(folder, exclude_terminal_query_tile, rankings):
  metadata = json.loads((folder / 'metadata.json').read_text())
  with np.load(folder / 'errors.npz', allow_pickle=False) as archive:
    rms = archive['rms']
  snapshots, configs = metadata['snapshots'], metadata['configs']
  paired, tokens = [], []
  if rms.shape != (len(snapshots), len(metadata['metrics']), len(configs), metadata['length']):
    raise ValueError(f'{folder}: wrong error tensor shape')
  if not np.isfinite(rms).all():
    raise ValueError(f'{folder}: nonfinite errors')

  for direction, query_positions in metadata['query_positions'].items():
    positions = np.asarray(query_positions, dtype=int)
    if exclude_terminal_query_tile:
      positions = positions[positions // base._QUERY_TILE < positions[-1] // base._QUERY_TILE]
      if positions.size < 2:
        raise ValueError(f'{folder}/{direction}: terminal tile covers all valid query positions')
    indices = [i for i, row in enumerate(snapshots) if row['direction'] == direction]
    for threshold_index, config in enumerate(configs):
      for metric_index, metric in enumerate(metadata['metrics']):
        if config['percentile'] == 0 and metric == 'vs_all_residuals':
          continue
        context = dict(dataset=metadata['dataset'], direction=direction,
                       calibration=config['source'], percentile=config['percentile'], metric=metric)
        values = rms[indices, metric_index, threshold_index][:, positions]
        ranks = rankdata(values, axis=1)
        centered = ranks - ranks.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        hot = [_hot_positions(scores) for scores in values]
        for local, index in enumerate(indices):
          snapshot = snapshots[index]
          tokens.append(dict(**context, recycle=snapshot['recycle'], block=snapshot['block'],
                             eligible_tokens=positions.size, high_count=hot[local].size,
                             high_tokens=' '.join(map(str, positions[hot[local]]))))
          if rankings is not None:
            scores = values[local]
            for rank, token in enumerate(np.argsort(-scores, kind='stable'), 1):
              rankings.append(dict(**context, recycle=snapshot['recycle'], block=snapshot['block'],
                                   rank=rank, query_token=int(positions[token]),
                                   rms_error=float(scores[token])))
        for i, j in combinations(range(len(indices)), 2):
          a, b = snapshots[indices[i]], snapshots[indices[j]]
          stats = _similarity(positions, hot[i], hot[j])
          spearman = (float(centered[i] @ centered[j] / (norms[i] * norms[j]))
                      if norms[i] and norms[j] else None)
          paired.append(dict(
              **context, axis=_axis(a, b), left_recycle=a['recycle'], left_block=a['block'],
              right_recycle=b['recycle'], right_block=b['block'], eligible_tokens=positions.size,
              left_high=hot[i].size, right_high=hot[j].size,
              **dict(zip(METRICS, (*stats, spearman), strict=True)),
          ))
  return paired, tokens


def _summarize(rows, dimensions):
  grouped = defaultdict(list)
  for row in rows:
    grouped[tuple(row[field] for field in dimensions)].append(row)
  for key, items in sorted(grouped.items()):
    means = {}
    for field in METRICS:
      samples = [row[field] for row in items if row[field] is not None]
      means[field] = float(np.mean(samples)) if samples else None
    yield dict(zip(dimensions, key), pairs=len(items),
               nonempty_pairs=sum(row['jaccard'] is not None for row in items), **means)


def _write_csv(path, rows):
  if not rows:
    raise ValueError(f'No rows for {path}')
  with path.open('x', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--exclude-terminal-query-tile', action='store_true')
  parser.add_argument('--export-ranks', action='store_true', help='Write all token ranks and RMS errors')
  parser.add_argument('captures', type=Path, nargs='+')
  args = parser.parse_args()
  rows, tokens = [], []
  rankings = [] if args.export_ranks else None
  for folder in args.captures:
    pairs, hot = _rows(folder, args.exclude_terminal_query_tile, rankings)
    rows.extend(pairs)
    tokens.extend(hot)
  args.output.mkdir(parents=True, exist_ok=False)
  dimensions = ('dataset', 'metric', 'axis', 'percentile')
  _write_csv(args.output / 'snapshot_pairs.csv', rows)
  _write_csv(args.output / 'high_error_tokens.csv', tokens)
  _write_csv(args.output / 'by_calibration.csv', list(_summarize(rows, (*dimensions, 'calibration', 'direction'))))
  _write_csv(args.output / 'summary.csv', list(_summarize(rows, dimensions)))
  if rankings is not None:
    _write_csv(args.output / 'token_ranks.csv', rankings)


if __name__ == '__main__':
  main()
