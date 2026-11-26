#!/usr/bin/env python3
"""Compare the physical Q/K residual tiles skipped by matched QuaRot gates."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import quarot_gate_profile as calibration
import verify

from mod.triattn import sageattention2pp as base


ROTATIONS = ('identity', 'hadamard')
OPERANDS = ('Q', 'K')
POLICIES = tuple(f'p{p}' for p in calibration.PERCENTILES)


def _read_profiles(paths, frozen):
  profiles = {}
  for rotation, path in zip(ROTATIONS, paths, strict=True):
    profile = json.loads(path.read_text())
    if (profile['rotation'], profile['rotation_seed']) != (rotation, 0):
      raise ValueError(f'{path}: expected a {rotation} seed-0 profile')
    if profile['source_hashes'] != frozen:
      raise ValueError(f'{path}: capture hashes differ from the frozen baseline')
    profiles[rotation] = profile
  return profiles


def _cutoff(profiles, rotation, name, operand, policy):
  return profiles[rotation]['cutoffs'][name][policy][f'{operand.lower()}_mse']


def _event_pairs(event, raw):
  by_rotation = []
  for rotation in ROTATIONS:
    scores = tuple(map(np.asarray, calibration._scores(
        raw['query'], raw['key'], raw['mask'], rotation=rotation, rotation_seed=0,
    )))
    calibration._validate_scores(event, scores, raw['mask'][:, 0, 0], raw['query'].shape[-2])
    by_rotation.append(scores)
  identity, hadamard = by_rotation
  valid = tuple(np.isfinite(scores) for scores in identity)
  if any(not np.array_equal(mask, np.isfinite(scores))
         for mask, scores in zip(valid, hadamard, strict=True)):
    raise ValueError(f'Unmatched eligible tile coordinates in {event.path.name}')
  for index, operand in enumerate(OPERANDS):
    positions = np.where(valid[index])
    opposite = valid[1 - index].sum(axis=-1)
    weights = opposite[positions[:2]]
    yield operand, positions, (identity[index][positions], hadamard[index][positions], weights)


def _skip_flags(profiles, name, operand, values):
  return tuple(
      np.stack([score <= _cutoff(profiles, rotation, name, operand, policy)
                for policy in POLICIES])
      for rotation, score in zip(ROTATIONS, values[:2], strict=True)
  )


def _changed_tiles(event, operand, positions, values, profiles):
  metadata = event.record['metadata']
  name = metadata['input_name']
  identity, hadamard = _skip_flags(profiles, name, operand, values)
  only_identity, only_hadamard = identity & ~hadamard, hadamard & ~identity
  changed = np.flatnonzero((only_identity | only_hadamard).any(axis=0))
  tile_size = min(event.token_count, base._QUERY_TILE) if operand == 'Q' else base._KEY_TILE
  for index in changed:
    local, head, tile = (int(axis[index]) for axis in positions)
    start = tile * tile_size
    yield dict(
        input=name, direction=metadata['direction'], source_event=event.path.name,
        i=event.indices[local], head=head, operand=operand, tile=tile,
        token_start=start, token_end=min(start + tile_size, event.token_count),
        identity_mse=float(values[0][index]), hadamard_mse=float(values[1][index]),
        residual_dot_weight=int(values[2][index]),
        identity_only_skip_policies=' '.join(
            policy for policy, different in zip(POLICIES, only_identity[:, index], strict=True)
            if different
        ),
        hadamard_only_skip_policies=' '.join(
            policy for policy, different in zip(POLICIES, only_hadamard[:, index], strict=True)
            if different
        ),
    )


def _overlap_counts(left, right, weights, unit):
  shared = int(weights[left & right].sum())
  identity_only = int(weights[left & ~right].sum())
  hadamard_only = int(weights[right & ~left].sum())
  union = shared + identity_only + hadamard_only
  return {
      f'eligible_{unit}': int(weights.sum()),
      f'identity_skipped_{unit}': shared + identity_only,
      f'hadamard_skipped_{unit}': shared + hadamard_only,
      f'shared_skipped_{unit}': shared,
      f'identity_only_skipped_{unit}': identity_only,
      f'hadamard_only_skipped_{unit}': hadamard_only,
      f'union_skipped_{unit}': union,
      f'jaccard_{unit}': shared / union if union else None,
  }


def _mse_summary(identity, hadamard):
  positive = identity > 0
  ratio = hadamard[positive].astype(np.float64) / identity[positive]
  ratio_quantiles = np.quantile(ratio, (0.05, 0.5, 0.95)) if len(ratio) else (None,) * 3
  return dict(
      tiles=len(identity), mse_down=int((hadamard < identity).sum()),
      mse_up=int((hadamard > identity).sum()), mse_tied=int((hadamard == identity).sum()),
      identity_median_mse=float(np.median(identity)),
      hadamard_median_mse=float(np.median(hadamard)),
      ratio_undefined=int((~positive).sum()),
      paired_mse_ratio_p05=ratio_quantiles[0], paired_mse_ratio_median=ratio_quantiles[1],
      paired_mse_ratio_p95=ratio_quantiles[2],
  )


def _check_marginals(profiles, context, policy, row):
  name, direction, operand = (context[field] for field in ('input', 'direction', 'operand'))
  for rotation in ROTATIONS:
    profile = profiles[rotation]
    score_counts = profile['score_counts'][name]
    counts = profile['policies'][policy]['counts']['by_input'][name]
    if direction != 'all':
      score_counts = score_counts['by_direction'][direction]
    tile_count = score_counts[f'{operand.lower()}_tiles']
    dots = counts['total' if direction == 'all' else direction]
    skipped = dots['main'] - dots[operand.lower()]
    if (row[f'{rotation}_skipped_dots'] != skipped or row['eligible_dots'] != dots['main']
        or row['eligible_tiles'] != tile_count):
      raise ValueError(f'{rotation} score/dot marginal mismatch for {context}/{policy}')


def _summarize(chunks, profiles):
  overlaps, score_rows = [], []
  for name in verify.RUNS:
    for operand in OPERANDS:
      for direction in (*verify.DIRECTIONS, 'all'):
        selected = (
            tuple(item for d in verify.DIRECTIONS for item in chunks[name, d, operand])
            if direction == 'all' else chunks[name, direction, operand]
        )
        values = calibration._concatenate(selected)
        identity, hadamard = _skip_flags(profiles, name, operand, values)
        context = dict(input=name, direction=direction, operand=operand)
        score_rows.append(dict(**context, **_mse_summary(*values[:2])))
        for policy, left, right in zip(POLICIES, identity, hadamard, strict=True):
          row = dict(
              **context, policy=policy,
              **_overlap_counts(left, right, np.ones_like(values[2]), 'tiles'),
              **_overlap_counts(left, right, values[2], 'dots'),
          )
          _check_marginals(profiles, context, policy, row)
          overlaps.append(row)
  return overlaps, score_rows


def _write_csv(path, rows):
  with path.open('x', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def run(paths, output):
  root = verify.DEFAULT_CAPTURE_ROOT
  frozen = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())['source_hashes']
  profiles = _read_profiles(paths, frozen)
  events, _ = verify.discover(root, verify.RUNS, verify.DIRECTIONS)
  chunks, changes, source_hashes = defaultdict(list), [], {}
  for event in events:
    files = {
        event.path.relative_to(root).as_posix(): verify.sha256(event.path),
        event.path.with_suffix('.json').relative_to(root).as_posix(): event.record_digest,
    }
    if any(frozen.get(path) != digest for path, digest in files.items()):
      raise ValueError(f'Frozen input hash mismatch for {event.path.name}')
    source_hashes.update(files)
    meta = event.record['metadata']
    for operand, positions, values in _event_pairs(event, verify.load_event(event)):
      key = (meta['input_name'], meta['direction'], operand)
      chunks[key].append(values)
      changes.extend(_changed_tiles(event, operand, positions, values, profiles))

  i_count = sum(len(event.indices) for event in events)
  if len(events) != 30 or i_count != 1300 or source_hashes != frozen:
    raise ValueError('Frozen capture coverage mismatch')
  overlaps, scores = _summarize(chunks, profiles)
  output.mkdir(parents=True, exist_ok=False)
  _write_csv(output / 'overlap.csv', overlaps)
  _write_csv(output / 'mse_summary.csv', scores)
  _write_csv(output / 'changed_tiles.csv', changes)
  coverage = dict(
      events=len(events), outer_i=i_count, changed_tiles=len(changes),
      residual_widths=[8, 4],
      tile_alignment='Same capture event, outer i, head, operand and zero-based tile index',
      compare='identity vs seed-0 signed Hadamard, each at its own input/operand pooled percentile',
      gate_rule='Skip iff primary INT8 reconstruction MSE is at most the cutoff',
      dot_weight='The number of eligible opposite-operand tiles at the same i/head',
      profile_sha256={rotation: verify.sha256(path)
                      for rotation, path in zip(ROTATIONS, paths, strict=True)},
      source_hashes=source_hashes,
  )
  (output / 'coverage.json').write_text(json.dumps(coverage, indent=2, allow_nan=False) + '\n')
  print(f'{len(events)} events, {i_count} outer i, {len(overlaps)} overlap groups, '
        f'{len(changes)} physical tiles change at least once')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--identity-profile', required=True, type=Path)
  parser.add_argument('--hadamard-profile', required=True, type=Path)
  parser.add_argument('--output-dir', required=True, type=Path)
  args = parser.parse_args()
  run((args.identity_profile, args.hadamard_profile), args.output_dir)


if __name__ == '__main__':
  main()
