#!/usr/bin/env python3
"""Calibrate independently scored Q/K tile thresholds and run the frozen gate."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import verify

from mod.triattn import sageattention2pp_tile_residual as kernel


PERCENTILES = (20, 50, 80)
LOW_PERCENTILES = (1, 5)
KERNEL = 'mod.triattn.sageattention2pp_tile_residual:attention'


@jax.jit
def _scores(query, key, mask):
  return kernel.tile_scores(
      jax.lax.bitcast_convert_type(query, jnp.bfloat16),
      jax.lax.bitcast_convert_type(key, jnp.bfloat16), mask,
  )


def calibrate(output):
  """Fits absolute thresholds for each input using both stored directions."""
  events, _ = verify.discover(verify.DEFAULT_CAPTURE_ROOT, verify.RUNS, verify.DIRECTIONS)
  observations = defaultdict(list)
  event_hashes = {}
  for event in events:
    captured = verify.load_event(event)
    scores = _scores(*(captured[name] for name in ('query', 'key', 'mask')))
    name = event.record['metadata']['input_name']
    observations[name].append(tuple(np.asarray(score) for score in scores))
    event_hashes[event.path.relative_to(verify.DEFAULT_CAPTURE_ROOT).as_posix()] = verify.sha256(event.path)

  profiles = {}
  for name, chunks in observations.items():
    q, k = (np.concatenate(parts, axis=0) for parts in zip(*chunks, strict=True))
    q_valid, k_valid = np.isfinite(q), np.isfinite(k)
    if any(np.isinf(scores).any() for scores in (q, k)):
      raise ValueError(f'{name}: nonfinite score on a populated tile')
    q_values, k_values = q[q_valid], k[k_valid]
    q_tiles, k_tiles = q_valid.sum(axis=-1), k_valid.sum(axis=-1)
    main_dots = int((q_tiles * k_tiles).sum())
    thresholds = {}
    for p in (*LOW_PERCENTILES, *PERCENTILES):
      q_mse = np.float32(np.percentile(q_values, p))
      k_mse = np.float32(np.percentile(k_values, p))
      q_keep, k_keep = q > q_mse, k > k_mse
      q_dots = int((q_keep.sum(axis=-1) * k_tiles).sum())
      k_dots = int((k_keep.sum(axis=-1) * q_tiles).sum())
      thresholds[p] = dict(
          q_mse=float(q_mse), k_mse=float(k_mse),
          q_tiles_retained=int(q_keep.sum()), k_tiles_retained=int(k_keep.sum()),
          q_residual_dots=q_dots, k_residual_dots=k_dots,
          int8_dots=main_dots + q_dots + k_dots,
      )
    profiles[name] = dict(
        length=verify.RUNS[name].tokens, events=len(chunks),
        q_tiles=int(q_values.size), k_tiles=int(k_values.size),
        main_dots=main_dots, thresholds=thresholds,
    )
  data = dict(profiles=profiles, source_hashes=event_hashes)
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open('x') as handle:
    json.dump(data, handle, indent=2, allow_nan=False)
    handle.write('\n')


def replay(profile, percentile, output):
  """Runs the unchanged verifier with independently configured Q/K cutoffs."""
  profiles = json.loads(profile.read_text())['profiles']
  if percentile == 0:
    q_threshold, k_threshold = '0', '0'
  else:
    cuts = [(row['length'], row['thresholds'][str(percentile)]) for row in profiles.values()]
    q_threshold = json.dumps({length: cut['q_mse'] for length, cut in cuts})
    k_threshold = json.dumps({length: cut['k_mse'] for length, cut in cuts})
  os.environ.update({kernel.Q_THRESHOLD_ENV: q_threshold, kernel.K_THRESHOLD_ENV: k_threshold})
  print(f'{kernel.Q_THRESHOLD_ENV}={q_threshold}\n{kernel.K_THRESHOLD_ENV}={k_threshold}', flush=True)
  status = verify.main([
      '--all', '--visualize', '--triangle_attention_kernel', KERNEL,
      '--output-dir', str(output),
  ])
  if output.is_dir():
    (output / 'thresholds.json').write_text(json.dumps({
        'percentile': percentile, 'q_mse': json.loads(q_threshold),
        'k_mse': json.loads(k_threshold), 'profile_sha256': verify.sha256(profile),
    }, indent=2) + '\n')
  return status


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest='command', required=True)
  calibration = commands.add_parser('calibrate')
  calibration.add_argument('--output', type=Path, required=True)
  sweep = commands.add_parser('replay')
  sweep.add_argument('--profile', type=Path, required=True)
  sweep.add_argument('--percentile', type=int, choices=(0, *LOW_PERCENTILES, *PERCENTILES), required=True)
  sweep.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  if args.command == 'calibrate':
    calibrate(args.output)
    return 0
  return replay(args.profile, args.percentile, args.output)


if __name__ == '__main__':
  raise SystemExit(main())
