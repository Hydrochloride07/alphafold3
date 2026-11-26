#!/usr/bin/env python3
"""Calibrate QuaRot residual tile MSE gates and count retained QK dots."""

import argparse
from collections import defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import verify

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_quarot as quarot
from mod.triattn import sageattention2pp_qk_quarot_gated as kernel


PERCENTILES = (1, 5, 20, 50, 80)
MIXED_POLICIES = {'theta': 'full', 'beta': 'p5', 'demo': 'p80'}
POLICIES = ('full', *(f'p{p}' for p in PERCENTILES), 'mixed')


@partial(jax.jit, static_argnames=('rotation', 'rotation_seed'))
def _scores(query, key, mask, *, rotation, rotation_seed):
  return kernel.tile_scores(
      jax.lax.bitcast_convert_type(query, jnp.bfloat16),
      jax.lax.bitcast_convert_type(key, jnp.bfloat16),
      mask, rotation=rotation, rotation_seed=rotation_seed,
  )


def _validate_scores(event, scores, keep, heads):
  length = event.token_count
  query_tile = min(length, base._QUERY_TILE)
  key_tile = base._KEY_TILE
  q_tiles = (length + query_tile - 1) // query_tile
  k_tiles = (length + key_tile - 1) // key_tile
  active = keep.any(axis=-1)
  key_active = np.pad(keep, ((0, 0), (0, -length % key_tile)))
  key_active = key_active.reshape(-1, k_tiles, key_tile).any(axis=-1)
  expected_shapes = ((len(event.indices), heads, q_tiles), (len(event.indices), heads, k_tiles))
  expected_valid = (active[:, None, None], key_active[:, None, :])
  for score, shape, valid in zip(scores, expected_shapes, expected_valid, strict=True):
    if score.shape != shape or score.dtype != np.float32:
      raise ValueError(f'Unexpected tile score shape or dtype in {event.path.name}')
    valid = np.broadcast_to(valid, shape)
    if (not np.isfinite(score[valid]).all() or np.any(score[valid] < 0)
        or not np.isnan(score[~valid]).all()):
      raise ValueError(f'Unexpected MSE scores or NaN sentinels in {event.path.name}')


def _gather_scores(root, frozen, *, rotation, rotation_seed):
  events, _ = verify.discover(root, verify.RUNS, verify.DIRECTIONS)
  observations = defaultdict(list)
  hashes = {}
  for event in events:
    source = {
        event.path.relative_to(root).as_posix(): verify.sha256(event.path),
        event.path.with_suffix('.json').relative_to(root).as_posix(): event.record_digest,
    }
    if any(frozen['source_hashes'].get(path) != digest for path, digest in source.items()):
      raise ValueError(f'Frozen capture hash mismatch for {event.path.name}')
    hashes.update(source)
    raw = verify.load_event(event)
    scores = tuple(map(np.asarray, _scores(
        raw['query'], raw['key'], raw['mask'], rotation=rotation, rotation_seed=rotation_seed,
    )))
    _validate_scores(event, scores, raw['mask'][:, 0, 0], raw['query'].shape[-2])
    meta = event.record['metadata']
    observations[meta['input_name'], meta['direction']].append(scores)
  if len(events) != 30 or sum(len(event.indices) for event in events) != 1300:
    raise ValueError('Expected 30 frozen events and 1,300 outer i')
  if len(hashes) != 2 * len(events) or hashes != frozen['source_hashes']:
    raise ValueError('Frozen source hash coverage mismatch')
  return observations, hashes


def _concatenate(chunks):
  return tuple(np.concatenate(parts, axis=0) for parts in zip(*chunks, strict=True))


def _score_counts(scores):
  q, k = scores
  valid_i = np.isfinite(k).any(axis=(1, 2))
  return dict(
      i=len(valid_i), valid_i=int(valid_i.sum()), all_masked_i=int((~valid_i).sum()),
      q_tiles=int(np.isfinite(q).sum()), k_tiles=int(np.isfinite(k).sum()),
      zero_q_tiles=int((q == 0).sum()), zero_k_tiles=int((k == 0).sum()),
  )


def _compute_cutoffs(pooled):
  scores = [score[np.isfinite(score)] for score in pooled]
  if any(not s.size for s in scores):
    raise ValueError('Expected eligible Q and K tile scores for each input')
  return {
      'full': dict(q_mse=None, k_mse=None),
      **{
          f'p{p}': dict(zip(
              ('q_mse', 'k_mse'),
              (float(np.float32(np.percentile(s, p, method='linear'))) for s in scores),
              strict=True,
          ))
          for p in PERCENTILES
      },
  }


def _summarize_dots(main, q, k):
  total = main + q + k
  full = 3 * main
  return dict(
      main=main, q=q, k=k, total=total, full_total=full,
      reduction=(full - total) / full if full else 0.0,
  )


def _dot_counts(scores, q_mse, k_mse):
  q, k = scores
  q_valid = np.isfinite(q)
  k_valid = np.isfinite(k)
  q_tiles = q_valid.sum(axis=-1)
  k_tiles = k_valid.sum(axis=-1)
  q_kept = q_tiles if q_mse is None else (q > q_mse).sum(axis=-1)
  k_kept = k_tiles if k_mse is None else (k > k_mse).sum(axis=-1)
  return _summarize_dots(
      int((q_tiles * k_tiles).sum()),
      int((q_kept * k_tiles).sum()),
      int((k_kept * q_tiles).sum()),
  )


def _sum_counts(counts):
  return _summarize_dots(*(sum(group[term] for group in counts) for term in ('main', 'q', 'k')))


def _profiles(observations, frozen):
  cutoffs, score_counts, direction_scores = {}, {}, {}
  valid_head_rows = {
      (group['input'], group['direction'], group['mask_group']): group['head_rows']
      for group in frozen['groups']
  }
  for name, info in verify.RUNS.items():
    directions = tuple(verify.DIRECTIONS)
    chunks = {direction: observations[name, direction] for direction in directions}
    scores_by_direction = {direction: _concatenate(chunks[direction]) for direction in directions}
    direction_scores[name] = scores_by_direction
    by_direction = {}
    for direction, scores in scores_by_direction.items():
      counts = _score_counts(scores)
      heads = scores[0].shape[1]
      for key, mask_group in (('valid_i', 'has_keys'), ('all_masked_i', 'all_masked')):
        if counts[key] * heads != valid_head_rows.get((name, direction, mask_group), 0):
          raise ValueError(f'Frozen {mask_group} coverage mismatch for {name}/{direction}')
      by_direction[direction] = dict(events=len(chunks[direction]), **counts)
    pooled = _concatenate(scores_by_direction.values())
    score_counts[name] = dict(
        length=info.tokens, events=sum(len(parts) for parts in chunks.values()),
        **_score_counts(pooled), by_direction=by_direction,
    )
    cuts = _compute_cutoffs(pooled)
    mixed = MIXED_POLICIES[name]
    if mixed == 'full':
      if score_counts[name]['zero_q_tiles'] or score_counts[name]['zero_k_tiles']:
        raise ValueError(f'Zero MSE tile makes a zero cutoff conditional for {name}')
      cuts['mixed'] = dict(q_mse=0.0, k_mse=0.0)
    else:
      cuts['mixed'] = cuts[mixed]
    cutoffs[name] = cuts
  return cutoffs, score_counts, direction_scores


def _policy_counts(cutoffs, direction_scores):
  policies = {}
  for policy in POLICIES:
    thresholds = {'q_mse': None, 'k_mse': None}
    if policy != 'full':
      thresholds = {
          term: {str(info.tokens): cutoffs[name][policy][term] for name, info in verify.RUNS.items()}
          for term in thresholds
      }
    by_input = {}
    for name, directions in direction_scores.items():
      counts = {direction: _dot_counts(scores, **cutoffs[name][policy])
                for direction, scores in directions.items()}
      by_input[name] = dict(total=_sum_counts(tuple(counts.values())), **counts)
    counts = dict(total=_sum_counts(tuple(row['total'] for row in by_input.values())),
                  by_input=by_input)
    policies[policy] = dict(**thresholds, counts=counts)
  return policies


def calibrate(output, *, rotation, rotation_seed):
  root = verify.DEFAULT_CAPTURE_ROOT
  frozen = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())
  observations, hashes = _gather_scores(root, frozen, rotation=rotation, rotation_seed=rotation_seed)
  cutoffs, score_counts, direction_scores = _profiles(observations, frozen)
  policies = _policy_counts(cutoffs, direction_scores)
  matrices = quarot.rotation_matrices(rotation, rotation_seed, dtype='<f4')
  profile = dict(
      rotation=rotation, rotation_seed=rotation_seed,
      matrix_sha256=hashlib.sha256(matrices.tobytes(order='C')).hexdigest(),
      cutoff_rule='Linear percentile of finite scores per input and operand, rounded to FP32, across both directions',
      gate_rule='When configured, retain the residual only if primary INT8 tile MSE exceeds its cutoff',
      count_rule='Per i/head, main = eligible Q tiles times eligible K tiles; Q/K residual = retained tiles times eligible tiles of the other operand',
      mixed=MIXED_POLICIES, cutoffs=cutoffs, score_counts=score_counts, policies=policies,
      source_hashes=hashes, jax_version=jax.__version__, numpy_version=np.__version__,
      code_sha256={
          path.name: verify.sha256(path) for path in map(Path, (
              __file__, kernel.__file__, quarot.__file__, base.__file__, verify.__file__,
          ))
      },
  )
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open('x') as handle:
    json.dump(profile, handle, indent=2, allow_nan=False)
    handle.write('\n')
  for name, record in policies.items():
    counts = record['counts']['total']
    print(f"{name}: {counts['total']:,} / {counts['full_total']:,} dots, "
          f"{counts['reduction']:.2%} reduction")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--rotation', choices=quarot.ROTATIONS, default='hadamard')
  parser.add_argument('--rotation-seed', type=int, default=0)
  args = parser.parse_args()
  if args.rotation_seed < 0:
    parser.error('--rotation-seed must be nonnegative')
  calibrate(args.output, rotation=args.rotation, rotation_seed=args.rotation_seed)


if __name__ == '__main__':
  main()
