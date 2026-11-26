"""Offline K residual rank diagnostic with frozen and development-only bases."""

from collections import defaultdict
import json
from pathlib import Path

import ml_dtypes
import numpy as np

import verify
from four_triattn_bias import write_csv
from reuse_basis_experiment import historical_events


RANKS = (4, 8, 16)
CHANNELS = 32
QUERY_TILE = 128


def quantize(x):
  scale = np.max(np.abs(x), axis=-1, keepdims=True) / np.float32(127.)
  scale = np.where(scale > 0, scale, np.float32(1.))
  codes = np.rint(np.clip(x / scale, -127., 127.)).astype(np.float32)
  return codes, scale


def terms(x):
  main, scale = quantize(x)
  delta, delta_scale = quantize(x - main * scale)
  return main, scale, delta, delta_scale


def key_terms(key, mask):
  valid = key[mask]
  centered = valid - valid.mean(axis=0)
  return centered, terms(centered)


def source_row(event, used, role):
  meta = event.record['metadata']
  return dict(
      role=role, input=meta['input_name'], direction=meta['direction'],
      recycle=meta['recycle'], block=meta['layer'] + 1,
      path=str(event.path), sha256=verify.sha256(event.path),
      indices=list(map(int, np.asarray(event.indices)[used])),
  )


def covariances(events, role):
  groups = defaultdict(lambda: np.zeros((4, CHANNELS, CHANNELS), np.float64))
  sources = []
  for event in events:
    raw = verify.load_event(event)
    key = verify.decode_bfloat16(raw['key'])
    mask = raw['mask'][:, 0, 0]
    meta = event.record['metadata']
    group = meta['input_name'], meta['direction']
    active = np.flatnonzero(mask.any(axis=1))
    for local in active:
      for head in range(4):
        _, (_, _, delta, ds) = key_terms(key[local, :, head], mask[local])
        k1 = (delta * ds).astype(np.float64)
        groups[group][head] += k1.T @ k1
    sources.append(source_row(event, active, role))
  return dict(groups), sources


def pca(moment):
  _, vectors = np.linalg.eigh(moment)
  return vectors[:, :, ::-1].astype(np.float32)


def channels(moment):
  order = np.argsort(-np.diagonal(moment, axis1=-2, axis2=-1), axis=-1, kind='stable')
  return np.eye(CHANNELS, dtype=np.float32)[order].transpose(0, 2, 1)


def chosen_indices(valid, sample):
  active = np.flatnonzero(valid)
  count = min(sample, len(active))
  return active[np.linspace(0, len(active) - 1, count, dtype=int)]


def softmax_value(logits, value):
  log = logits.astype(np.float64)
  log -= log.max(axis=-1, keepdims=True)
  np.exp(log, out=log)
  log /= log.sum(axis=-1, keepdims=True)
  return log @ value


def scale_dot(q, qs, k, ks):
  # All unprojected products here are float32 representations of INT8 codes;
  # a length-32 integer dot fits exactly in the float32 mantissa.
  return ((q @ k.T) * qs) * ks.T


def head_study(q, k, v, bias, keep, scale, bases):
  centered_k, (k0, k0s, k1, k1s) = key_terms(k, keep)
  v = v[keep].astype(np.float64)
  bias = bias[:, keep]
  k1_value = k1 * k1s
  energy = np.square(k1_value, dtype=np.float64).sum()
  prepared = {'drop-k-r0': (0, None, None, 0.), 'identity-r32': (32, None, None, 1.)}
  for label, basis in bases.items():
    kp = k1 @ basis
    projected_energy = np.square(kp * k1s, dtype=np.float64).sum()
    prepared[label] = basis.shape[1], basis, kp, float(projected_energy / energy) if energy else 1.
  ref = np.empty(q.shape, dtype=np.float64)
  outputs = {label: np.empty(q.shape, dtype=np.float64) for label in prepared}
  error_sums = dict.fromkeys(prepared, 0.)
  entries = len(q) * len(k0)
  for start in range(0, len(q), QUERY_TILE):
    selection = slice(start, start + QUERY_TILE)
    query = q[selection]
    mean = query.mean(axis=0, keepdims=True)
    q0, q0s, q1, q1s = terms(query - mean)
    main = scale_dot(q0, q0s, k0, k0s)
    kr = scale_dot(q0, q0s, k1, k1s)
    qr = scale_dot(q1, q1s, k0, k0s)
    correction = mean @ centered_k.T
    exact = (query.astype(np.float64) @ k[keep].astype(np.float64).T) * scale + bias[selection]
    ref[selection] = softmax_value(exact, v)
    for label, (rank, basis, kp, _) in prepared.items():
      if rank == 0:
        projected = 0.
      elif rank == CHANNELS:
        projected = kr
      else:
        projected = scale_dot(q0 @ basis, q0s, kp, k1s)
      error = (projected - kr) * np.float32(scale)
      error -= error.mean(axis=-1, keepdims=True)
      error_sums[label] += np.square(error, dtype=np.float64).sum()
      logits = (((main + projected) + qr) + correction) * np.float32(scale) + bias[selection]
      outputs[label][selection] = softmax_value(logits, v)

  for label, (rank, _, _, retained) in prepared.items():
    output = outputs[label]
    rounded = output.astype(ml_dtypes.bfloat16).astype(np.float32)
    metrics = verify.metrics(ref, rounded)
    yield dict(
        scheme=label, rank=rank, k1_energy_fraction=retained,
        centered_logit_rmse=float(np.sqrt(error_sums[label] / entries)),
        before_bf16_relative_l2=verify.metrics(ref, output)['relative_l2'], **metrics,
    )


def scan(args):
  output = args.output_dir
  output.mkdir(parents=True, exist_ok=True)
  names = (args.input,) if args.input else tuple(verify.RUNS)
  directions = (args.direction,) if args.direction else tuple(verify.DIRECTIONS)
  frozen, _ = verify.discover(args.capture_root, names, directions)
  development = historical_events('beta', {5}, 16)
  if len(development) != 8:
    raise ValueError('Incomplete beta development capture')
  dev_moments, dev_sources = covariances(development.values(), 'development PCA and channel selection')
  frozen_moments, frozen_sources = covariances(frozen, 'same-capture PCA diagnostic only')
  dev_pca = {direction: pca(dev_moments['beta', direction]) for direction in directions}
  dev_channels = {direction: channels(dev_moments['beta', direction]) for direction in directions}
  same_pca = {key: pca(moment) for key, moment in frozen_moments.items()}
  np.savez(output / 'bases.npz', **{
      **{f'fixed-pca-{d}': basis for d, basis in dev_pca.items()},
      **{f'fixed-channel-{d}': basis for d, basis in dev_channels.items()},
      **{f'same-pca-{n}-{d}': basis for (n, d), basis in same_pca.items()},
  })
  gate = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())
  limits = {
      (g['input'], g['direction']): (
          min(.01, 1.2 * g['capture_worst']['relative_l2']), 1.2 * g['capture_worst']['max_abs'],
      ) for g in gate['groups'] if g['mask_group'] == 'has_keys'
  }
  rows, sampled = [], []
  for event in frozen:
    raw = verify.load_event(event)
    meta = event.record['metadata']
    name, direction = meta['input_name'], meta['direction']
    q, k, v, bias = [verify.decode_bfloat16(raw[n]) for n in (*verify.QKV, 'bias')]
    mask = raw['mask'][:, 0, 0]
    indices = chosen_indices(mask.any(axis=1), args.sample)
    sampled.append(source_row(event, indices, 'offline scan'))
    if indices.size == 0:
      continue
    if verify.sha256(event.path) != next(
        x['sha256'] for x in frozen_sources if x['path'] == str(event.path)
    ):
      raise ValueError(f'Capture changed during rank study: {event.path}')
    relative, absolute = limits[name, direction]
    for local in indices:
      for head in range(4):
        at = (local, slice(None), head)
        bases = {
            f'{label}-r{rank}': basis[head, :, :rank]
            for label, basis in (
                ('same-pca', same_pca[name, direction]), ('fixed-pca', dev_pca[direction]),
                ('fixed-channel', dev_channels[direction]),
            )
            for rank in RANKS
        }
        for result in head_study(q[at], k[at], v[at], bias[0, head], mask[local], meta['scale'], bases):
          rows.append(dict(
              input=name, direction=direction, event=str(event.path),
              i=event.indices[local], head=head,
              relative_limit=relative, absolute_limit=absolute,
              exceeds_limit=result['relative_l2'] > relative or result['max_abs'] > absolute,
              **result,
          ))
    print(f'{name}/{direction}: {event.path.name}, {len(indices)} valid outer rows', flush=True)
  write_csv(output / 'positions.csv', rows)
  grouped = defaultdict(list)
  for row in rows:
    for key in ((row['input'], row['direction']), ('all', 'both')):
      grouped[(*key, row['scheme'])].append(row)
  summary = []
  for (name, direction, scheme), records in sorted(grouped.items()):
    summary.append(dict(
        input=name, direction=direction, scheme=scheme, rows=len(records),
        failed_records=sum(x['exceeds_limit'] for x in records),
        p95_relative_l2=float(np.percentile([x['relative_l2'] for x in records], 95)),
        worst_relative_l2=max(x['relative_l2'] for x in records),
        worst_max_abs=max(x['max_abs'] for x in records),
        median_centered_logit_rmse=float(np.median([x['centered_logit_rmse'] for x in records])),
        mean_k1_energy_fraction=float(np.mean([x['k1_energy_fraction'] for x in records])),
    ))
  write_csv(output / 'summary.csv', summary)
  (output / 'sources.json').write_text(json.dumps(dict(
      development=dev_sources, same_capture=frozen_sources, sampled=sampled,
  ), indent=2) + '\n')
  return 0


def sample_count(value):
  count = int(value)
  if count <= 0:
    raise ValueError('sample count must be positive')
  return count


def register(commands):
  parser = commands.add_parser('rank-scan', help='diagnose FP32 projections before candidate implementation')
  parser.add_argument('--input', choices=tuple(verify.RUNS))
  parser.add_argument('--direction', choices=tuple(verify.DIRECTIONS))
  parser.add_argument('--sample', type=sample_count, default=3)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--capture-root', type=Path, default=verify.DEFAULT_CAPTURE_ROOT)
  parser.set_defaults(action=scan)
