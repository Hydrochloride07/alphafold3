#!/usr/bin/env python3
"""Calibrate per-thread quantization residuals and replay attention-tile gating."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import verify

from mod.triattn import sageattention2pp_qk_per_thread_gated as gated
from mod.triattn import sageattention2pp_tile_residual as tile


PERCENTILES = (20, 50, 80)
MAIN_LIMITS = {'int8': 127.0, 'int4': 7.0}
METHODS = tuple(
    f'{bits}_{order}' for bits in ('int8', 'int4', 'int8_int4')
    for order in ('corrected', 'first_order')
)
KERNEL_MODULE = 'mod.triattn.sageattention2pp_qk_per_thread_gated'


@jax.jit
def _scores(query, key, mask):
  q = jax.lax.bitcast_convert_type(query, jnp.bfloat16)
  k = jax.lax.bitcast_convert_type(key, jnp.bfloat16)
  return {bits: gated.tile_scores(q, k, mask, main_limit=limit)
          for bits, limit in MAIN_LIMITS.items()}


def _profile(q, k):
  q_valid, k_valid = np.isfinite(q), np.isfinite(k)
  if np.isinf(q).any() or np.isinf(k).any():
    raise ValueError('Got an infinite tile residual MSE')
  nq, nk = q_valid.sum(axis=-1), k_valid.sum(axis=-1)
  thresholds = {}
  for p in (0, *PERCENTILES):
    q_cut = np.float32(np.percentile(q[q_valid], p) if p else 0)
    k_cut = np.float32(np.percentile(k[k_valid], p) if p else 0)
    q_kept, k_kept = (q > q_cut).sum(axis=-1), (k > k_cut).sum(axis=-1)
    thresholds[p] = dict(
        q_mse=float(q_cut), k_mse=float(k_cut),
        q_tiles_retained=int(q_kept.sum()), k_tiles_retained=int(k_kept.sum()),
        q_residual_dots=int(np.sum(q_kept * nk)),
        k_residual_dots=int(np.sum(nq * k_kept)),
        second_order_dots=int(np.sum(q_kept * k_kept)),
    )
  return dict(q_tiles=int(nq.sum()), k_tiles=int(nk.sum()),
              main_dots=int(np.sum(nq * nk)), thresholds=thresholds)


def calibrate(output):
  root = verify.DEFAULT_CAPTURE_ROOT
  events, _ = verify.discover(root, verify.RUNS, verify.DIRECTIONS)
  observations, event_hashes = defaultdict(list), {}
  for event in events:
    raw = verify.load_event(event)
    for bits, terms in _scores(*(raw[name] for name in ('query', 'key', 'mask'))).items():
      observations[bits, event.record['metadata']['input_name']].append(
          tuple(np.asarray(term) for term in terms),
      )
    event_hashes[event.path.relative_to(root).as_posix()] = verify.sha256(event.path)
  profiles = {bits: {} for bits in MAIN_LIMITS}
  for (bits, name), items in observations.items():
    q, k = (np.concatenate(terms, axis=0) for terms in zip(*items, strict=True))
    profiles[bits][name] = dict(length=verify.RUNS[name].tokens, **_profile(q, k))
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open('x') as handle:
    json.dump(dict(profiles=profiles, event_sha256=event_hashes), handle, indent=2, allow_nan=False)
    handle.write('\n')


def replay(profile, percentile, method, output):
  profiles = json.loads(profile.read_text())['profiles'][method.split('_')[0]]
  cuts = {x['length']: x['thresholds'][str(percentile)] for x in profiles.values()}
  q_mse = {length: cut['q_mse'] for length, cut in cuts.items()}
  k_mse = {length: cut['k_mse'] for length, cut in cuts.items()}
  os.environ.update({tile.Q_THRESHOLD_ENV: json.dumps(q_mse), tile.K_THRESHOLD_ENV: json.dumps(k_mse)})
  status = verify.main([
      '--all', '--visualize', '--triangle_attention_kernel', f'{KERNEL_MODULE}:attention_{method}',
      '--output-dir', str(output),
  ])
  if (output / 'run_summary.json').is_file():
    (output / 'thresholds.json').write_text(json.dumps(dict(
        percentile=percentile, method=method, q_mse=q_mse, k_mse=k_mse,
        profile_sha256=verify.sha256(profile),
    ), indent=2) + '\n')
  return status


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  subparsers = parser.add_subparsers(dest='command', required=True)
  calibration = subparsers.add_parser('calibrate')
  calibration.add_argument('--output', type=Path, required=True)
  sweep = subparsers.add_parser('replay')
  sweep.add_argument('--profile', type=Path, required=True)
  sweep.add_argument('--percentile', type=int, choices=(0, *PERCENTILES), required=True)
  sweep.add_argument('--method', choices=METHODS, required=True)
  sweep.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  if args.command == 'calibrate':
    calibrate(args.output)
    return 0
  return replay(args.profile, args.percentile, args.method, args.output)


if __name__ == '__main__':
  raise SystemExit(main())
