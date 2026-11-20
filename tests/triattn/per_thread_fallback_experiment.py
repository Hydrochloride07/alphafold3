#!/usr/bin/env python3
"""Calibrate and replay per-thread QK with FP32 fallback on bad tiles."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import per_thread_residual_experiment as residual
import verify

from mod.triattn import sageattention2pp_tile_residual as tile


POLICIES = ((0, 0), (1, 1), (20, 20), (50, 50), (80, 80), (10, 50))
KERNEL_MODULE = 'mod.triattn.sageattention2pp_qk_per_thread_fallback'


def _profile(q, k):
  if np.isinf(q).any() or np.isinf(k).any():
    raise ValueError('Got an infinite tile residual MSE')
  q_valid, k_valid = np.isfinite(q), np.isfinite(k)
  qn, kn = q_valid.sum(axis=-1), k_valid.sum(axis=-1)
  total = int(np.sum(qn * kn))
  thresholds = {}
  for qp, kp in POLICIES:
    q_cut = np.float32(np.percentile(q[q_valid], qp) if qp else 0)
    k_cut = np.float32(np.percentile(k[k_valid], kp) if kp else 0)
    q_float, k_float = (q > q_cut).sum(axis=-1), (k > k_cut).sum(axis=-1)
    q_only = int(np.sum(q_float * (kn - k_float)))
    k_only = int(np.sum((qn - q_float) * k_float))
    both = int(np.sum(q_float * k_float))
    thresholds[f'q{qp}-k{kp}'] = dict(
        q_mse=float(q_cut), k_mse=float(k_cut),
        q_fp32_tiles=int(q_float.sum()), k_fp32_tiles=int(k_float.sum()),
        q_only_fp32_dots=q_only, k_only_fp32_dots=k_only,
        both_fp32_dots=both, integer_dots=total - q_only - k_only - both,
    )
  return dict(q_tiles=int(qn.sum()), k_tiles=int(kn.sum()), qk_dots=total, thresholds=thresholds)


def calibrate(output):
  root = verify.DEFAULT_CAPTURE_ROOT
  events, _ = verify.discover(root, verify.RUNS, verify.DIRECTIONS)
  frozen = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())['source_hashes']
  observations, event_hashes = defaultdict(list), {}
  for event in events:
    raw = verify.load_event(event)
    name = event.record['metadata']['input_name']
    for precision, terms in residual._scores(*(raw[key] for key in ('query', 'key', 'mask'))).items():
      observations[precision, name].append(tuple(np.asarray(term) for term in terms))
    path = event.path.relative_to(root).as_posix()
    digest = verify.sha256(event.path)
    if frozen.get(path) != digest:
      raise ValueError(f'Frozen capture hash differs for {path}')
    event_hashes[path] = digest

  profiles = {precision: {} for precision in residual.MAIN_LIMITS}
  for (precision, name), items in observations.items():
    q, k = (np.concatenate(terms, axis=0) for terms in zip(*items, strict=True))
    profiles[precision][name] = dict(length=verify.RUNS[name].tokens, **_profile(q, k))
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open('x') as handle:
    json.dump(dict(profiles=profiles, event_sha256=event_hashes), handle, indent=2, allow_nan=False)
    handle.write('\n')


def replay(profile, policy, precision, output):
  profiles = json.loads(profile.read_text())['profiles'][precision]
  cuts = {row['length']: row['thresholds'][policy] for row in profiles.values()}
  q_mse = {length: cut['q_mse'] for length, cut in cuts.items()}
  k_mse = {length: cut['k_mse'] for length, cut in cuts.items()}
  os.environ.update({tile.Q_THRESHOLD_ENV: json.dumps(q_mse), tile.K_THRESHOLD_ENV: json.dumps(k_mse)})
  status = verify.main([
      '--all', '--visualize', '--triangle_attention_kernel', f'{KERNEL_MODULE}:attention_{precision}',
      '--output-dir', str(output),
  ])
  if (output / 'run_summary.json').is_file():
    (output / 'thresholds.json').write_text(json.dumps(dict(
        policy=policy, precision=precision, q_mse=q_mse, k_mse=k_mse,
        profile_sha256=verify.sha256(profile),
    ), indent=2) + '\n')
  return status


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest='command', required=True)
  calibration = commands.add_parser('calibrate')
  calibration.add_argument('--output', type=Path, required=True)
  run = commands.add_parser('replay')
  run.add_argument('--profile', type=Path, required=True)
  run.add_argument('--policy', choices=tuple(f'q{qp}-k{kp}' for qp, kp in POLICIES), required=True)
  run.add_argument('--precision', choices=tuple(residual.MAIN_LIMITS), required=True)
  run.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  if args.command == 'calibrate':
    calibrate(args.output)
    return 0
  return replay(args.profile, args.policy, args.precision, args.output)


if __name__ == '__main__':
  raise SystemExit(main())
