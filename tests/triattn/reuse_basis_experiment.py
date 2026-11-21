"""Replay historical quantized Q/K bases against the frozen precision gate."""

import argparse
import csv
import json
import os
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import verify
from mod.triattn import sageattention2pp_reuse_basis as kernel
from mod.triattn import sageattention2pp_tile_residual as tile
from tile_residual_token_replay import CAPTURES, RUNS

SPEC = 'mod.triattn.sageattention2pp_reuse_basis:attention'
MULTIPLIERS = (1.0, 1.2, 1.5, 2.0)


def historical_events(name, recycles, block):
  run = CAPTURES / RUNS[name]
  events = {}
  for line in (run / 'events.jsonl').read_text().splitlines():
    entry = json.loads(line)
    path = run / entry['npz']
    record = json.loads((run / entry['json']).read_text())
    meta = record['metadata']
    if (meta.get('stage'), meta.get('operator'), meta.get('layer')) != (
      'trunk',
      'attention',
      block - 1,
    ) or meta.get('recycle') not in recycles:
      continue
    if (meta['input_name'], meta['seed'], meta['layout']) != (name, 1, '...qhc'):
      raise ValueError(f'Unexpected capture: {path}')
    start, end = meta['chunk_start'], meta['chunk_end']
    if meta.get('sampled_i') is not None:
      raise ValueError('This historical replay requires dense chunks')
    key = (meta['recycle'], meta['direction'], start)
    if key in events:
      raise ValueError(f'Duplicate historical event {key}')
    events[key] = verify.Event(
      path,
      record,
      verify.sha256(run / entry['json']),
      tuple(range(start, end)),
      meta['chunk_total'],
    )
  return events


def bf16(bits):
  return jax.lax.bitcast_convert_type(bits, jnp.bfloat16)


@partial(jax.jit, static_argnames=('scale', 'residual_bits', 'cross', 'bound', 'fold'))
def run_reuse(
  query, key, value, bias, mask, basis, *, scale, residual_bits, cross, bound, fold=None
):
  token = kernel.replay_basis.set(
    {
      'basis': basis,
      'residual_bits': residual_bits,
      'cross': cross,
      'bound': bound,
      'fold': fold,
    }
  )
  try:
    return verify.triangle_attention.attention(
      bf16(query),
      bf16(key),
      bf16(value),
      bias=bf16(bias),
      mask=mask,
      scale=scale,
      implementation='xla',
      kernel_spec=SPEC,
    )
  finally:
    kernel.replay_basis.reset(token)


@jax.jit
def drift(query, key, mask, basis, scale):
  dq, dk = kernel.deltas(bf16(query), bf16(key), mask, basis)
  _, _, _, kp = kernel._geometry(query.shape[1])
  valid = kernel._keep(mask, kp)
  qmax = jnp.linalg.norm(dq, axis=-1).max(axis=-1)
  kmax = jnp.where(valid[:, None], jnp.linalg.norm(dk, axis=-1), 0.0).max(axis=-1)
  return scale * qmax * kmax


def write_csv(path, rows):
  with path.open('w', newline='') as output:
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def gate(args):
  previous = historical_events('beta', [args.source], 16)
  thresholds = json.loads(args.fallback.read_text())
  for key, env in [('q_mse', tile.Q_THRESHOLD_ENV), ('k_mse', tile.K_THRESHOLD_ENV)]:
    os.environ[env] = json.dumps(thresholds[key])
  replay = verify.replay
  counts, sources, bounds = [], {}, []

  def with_history(event, run):
    meta = event.record['metadata']
    if meta['input_name'] != 'beta':
      yield from replay(event, run)
      return
    direction, start = meta['direction'], meta['chunk_start']
    prior = previous[args.source, direction, start]
    if (
      prior.indices != event.indices
      or prior.token_count != event.token_count
      or prior.record['metadata']['scale'] != meta['scale']
    ):
      raise ValueError(f'Unaligned data for {event.path}')
    src = verify.load_event(prior)
    target = verify.load_event(event)
    if not np.array_equal(src['mask'], target['mask']):
      raise ValueError(f'Historical key mask mismatch for {event.path}')
    sources[str(prior.path)] = verify.sha256(prior.path)
    basis = kernel.prepare(
      bf16(src['query']),
      bf16(src['key']),
      src['mask'],
      cache_precision=args.cache,
      base_bits=args.base_bits,
    )
    scale = meta['scale']
    score = np.asarray(
      drift(target['query'], target['key'], target['mask'], basis, scale)
    )
    active = target['mask'][:, 0, 0].any(axis=-1)
    reuse = np.broadcast_to(active[:, None], score.shape)
    if args.bound is not None:
      reuse = reuse & (score <= args.bound)
    qt, kt, qp, kp = kernel._geometry(event.token_count)
    keys = np.pad(target['mask'][:, 0, 0], ((0, 0), (0, kp)))
    tile_dots = keys.reshape(len(active), -1, kt).any(axis=-1).sum(axis=-1)
    tile_dots = tile_dots * ((event.token_count + qp) // qt)
    reused = int((tile_dots[:, None] * reuse).sum())
    total = int(tile_dots.sum() * score.shape[1])
    fully_cached = int(basis[2].size * basis[2].dtype.itemsize)
    bytes_per_block = qt * kt * basis[2].dtype.itemsize
    counts.append(
      {
        'direction': direction,
        'start': start,
        'base_tiles': total,
        'reused_tiles': reused,
        'live_dots': (2 + args.cross) * reused + 3 * (total - reused),
        'full_cache_bytes': fully_cached,
        'active_cache_bytes': total * bytes_per_block,
        'read_cache_bytes': reused * bytes_per_block,
      }
    )
    for local, index in enumerate(event.indices):
      if active[local]:
        for head, value in enumerate(score[local]):
          bounds.append(
            {
              'direction': direction,
              'i': index,
              'head': head,
              'logit_bound': float(value),
              'reuse': bool(reuse[local, head]),
              'blocks': int(tile_dots[local]),
            }
          )
    yield from replay(
      event,
      partial(
        run_reuse,
        basis=basis,
        residual_bits=args.bits,
        cross=args.cross,
        bound=args.bound,
        fold=args.fold,
      ),
    )

  with patch.object(verify, 'replay', with_history):
    status = verify.main(
      ['--all', '--triangle_attention_kernel', SPEC, '--output-dir', str(args.output)]
    )
  write_csv(args.output / 'counts.csv', counts)
  write_csv(args.output / 'bounds.csv', bounds)
  meta = json.loads((args.output / 'run_summary.json').read_text())
  if (
    not meta['inputs_unchanged']
    or meta['failures']
    or (meta['event_count'], meta['metric_rows']) != (30, 10400)
  ):
    raise ValueError('Incomplete frozen replay')
  config = {
    'source': args.source,
    'residual_bits': args.bits,
    'base_bits': args.base_bits,
    'cache': args.cache,
    'cross': args.cross,
    'bound': args.bound,
    'fold': args.fold,
    'source_sha256': sources,
    'fallback_sha256': verify.sha256(args.fallback),
  }
  (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
  return status


def frozen_limits():
  baseline = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())
  return {
    (group['input'], group['direction'], group['mask_group']): {
      'relative_l2': min(0.01, 1.2 * group['capture_worst']['relative_l2']),
      'max_abs': 1.2 * group['capture_worst']['max_abs'],
    }
    for group in baseline['groups']
  }


def summarize(args):
  import int8_gate_sweep

  limits = frozen_limits()
  rows = []
  for folder in sorted(args.root.iterdir()):
    if not (folder / 'config.json').is_file():
      continue
    meta = json.loads((folder / 'run_summary.json').read_text())
    scores = int8_gate_sweep.assessed(
      folder, limits, meta['source_hashes_before'], verify.RUNS
    )
    with (folder / 'counts.csv').open() as handle:
      counts = list(csv.DictReader(handle))
    data = {
      'scheme': folder.name,
      'beta_worst_ratio': float(scores['beta'].max()),
      **{
        k: sum(int(row[k]) for row in counts)
        for k in (
          'base_tiles',
          'reused_tiles',
          'live_dots',
          'full_cache_bytes',
          'active_cache_bytes',
          'read_cache_bytes',
        )
      },
    }
    all_ratios = np.concatenate(list(scores.values()))
    for multiple in MULTIPLIERS:
      data[f'violations_{multiple:g}x'] = int((all_ratios > multiple).sum())
    rows.append(data)
  write_csv(args.root / 'comparison.csv', rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(required=True, dest='command')
  g = sub.add_parser('gate')
  g.add_argument('--source', type=int, choices=(0, 5), default=5)
  g.add_argument('--bits', type=int, choices=(4, 8), default=8)
  g.add_argument('--base-bits', type=int, choices=(4, 8), default=8)
  g.add_argument('--cache', choices=('fp32', 'fp16'), default='fp32')
  g.add_argument('--cross', action='store_true')
  g.add_argument('--fold', choices=('query', 'key'))
  g.add_argument('--bound', type=float)
  g.add_argument('--fallback', type=Path, required=True)
  g.add_argument('--output', type=Path, required=True)
  s = sub.add_parser('summarize')
  s.add_argument('--root', type=Path, required=True)
  args = p.parse_args()
  if args.command == 'gate' and args.cross and args.fold:
    p.error('--cross and --fold are mutually exclusive')
  return gate(args) if args.command == 'gate' else summarize(args)


if __name__ == '__main__':
  raise SystemExit(main())
