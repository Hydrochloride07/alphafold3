"""Calibrate per-token history on b1/4/8 and replay beta b16 through verify --all."""

import argparse
import csv
from functools import partial
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import verify

from mod.triattn import sageattention2pp_per_token_recycle as kernel
from mod.triattn import sageattention2pp_tile_residual as tile
from mod.triattn import sageattention2pp as base
from recycle_counterfactual import rounded
from recycle_policy import limits, save_csv
import recycle_sampled_mass as mass
from tile_residual_experiment import _scores
from tile_residual_token_replay import CAPTURES, _discover

SPEC = 'mod.triattn.sageattention2pp_per_token_recycle:attention'
DEV_BLOCKS = (1, 4, 8)
PERCENTILES = (10, 25, 50, 75, 100)
MODES = ('overlay', 'history-only')
KEY_TILE = base._KEY_TILE
tile_scores = jax.jit(tile.tile_scores)


@jax.jit
def key_mse(key, keep):
  blocks = tile._center_key(key, keep).reshape(-1, KEY_TILE, key.shape[-1])
  return jax.lax.map(lambda pair: tile._primary(*pair)[2], (blocks, keep.reshape(-1, KEY_TILE)))


def per_token_mass(q, k, bias, keep, scale, stride):
  """Early attention mass times the actual per-token INT8 K0 residual RMS."""
  if stride != 1:
    raise ValueError('Expected all query rows')
  qt, _, _ = tile._sizes(len(q))
  q_blocks = q.reshape(-1, qt, q.shape[-1])
  centered_q = q_blocks - q_blocks.mean(axis=1, keepdims=True)
  qnorm = np.linalg.norm(centered_q.reshape(q.shape), axis=-1)
  mse = np.asarray(key_mse(k, keep))
  logits = (q @ k.T) * scale + bias
  logits[:, ~keep] = -np.inf
  logits -= logits.max(axis=1, keepdims=True)
  np.exp(logits, out=logits)
  logits /= logits.sum(axis=1, keepdims=True)
  active = keep.reshape(-1, KEY_TILE).any(axis=-1)
  weight = logits.reshape(len(q), -1, KEY_TILE).sum(axis=-1)
  return np.where(active, scale * np.sqrt(mse) * (qnorm[:, None] * weight).max(axis=0), np.inf)


def collect_profiles(destination, blocks, recycles, sample_i):
  with patch.object(mass, 'sampled_score', per_token_mass):
    mass.collect(SimpleNamespace(
        output=destination, blocks=blocks, recycles=recycles, sample_i=sample_i, stride=1,
    ))


def write_json(path, value):
  with path.open('x') as handle:
    json.dump(value, handle, indent=2, allow_nan=False)
    handle.write('\n')


def beta_thresholds(fallback, mode):
  if mode == 'history-only':
    return (0., 0.)
  if mode != 'overlay':
    raise ValueError(mode)
  return tuple(fallback[field]['512'] for field in ('q_mse', 'k_mse'))


@partial(jax.jit, static_argnames=('scale',))
def replay_k(q, k, v, bias, keep, thresholds, *, scale):
  """All valid single-K omissions and the corresponding no-history output."""
  qt, qp, kp = tile._sizes(len(q))
  if qp or kp:
    raise ValueError('Counterfactuals require the frozen aligned beta length')
  q_valid = jnp.ones((len(q) // qt, qt), dtype=bool)

  def run(skip):
    return kernel.head(q, k, v, bias, keep, q_valid, thresholds, scale, skip)

  return jax.lax.map(run, jnp.arange(-1, len(k) // KEY_TILE))


def label_chunk(path, indices, scale, thresholds):
  """A no-history baseline and all single-K omissions, for exact joint scoring."""
  with np.load(path) as z:
    keep = z['mask'][indices, 0, 0]
    q, k, v = (verify.decode_bfloat16(z[name][indices]) for name in verify.QKV)
    bias = verify.decode_bfloat16(z['bias'][0])
  observations = []
  for i, mask in enumerate(keep):
    heads = []
    for h in range(q.shape[2]):
      operands = (q[i, :, h], k[i, :, h], v[i, :, h], bias[h], mask)
      ref = verify.reference_head(*operands, scale)
      pre = np.asarray(replay_k(*operands, thresholds, scale=scale))
      before, drops = pre[0], pre[1:]
      cast = rounded(pre)
      gap = cast - ref
      metrics = np.stack([
          np.linalg.norm(gap, axis=(1, 2)) / np.linalg.norm(ref), np.abs(gap).max(axis=(1, 2)),
      ], axis=-1)
      heads.append((metrics, np.abs(drops - before).max(axis=(1, 2))))
    observations.append(heads)
  metrics = np.stack([np.stack([item[0] for item in heads]) for heads in observations])
  changes = np.stack([np.stack([item[1] for item in heads]) for heads in observations])
  active = keep.reshape(len(keep), -1, KEY_TILE).any(axis=-1)
  mse = np.asarray(tile_scores(q, k, keep[:, None, None, :])[1])
  return dict(metrics=metrics, changes=changes, active=active, keep=mse > thresholds[1])


def evaluate(labels, skip, direction):
  """Counts only newly omitted residuals in the incremental compute budget."""
  limit = limits('beta', direction)
  before = labels['metrics'][:, :, 0]
  alternatives = labels['metrics'][:, :, 1:]
  gate_risk = ((alternatives > limit) & (before[:, :, None] <= limit)).any(axis=-1)
  rank = np.where(labels['active'][:, None], labels['changes'], -np.inf)
  peak = rank.max(axis=-1)
  peak_unique = (rank == peak[..., None]).sum(axis=-1) == 1
  i, h = np.indices(skip.shape)
  active = labels['active'][i, skip.clip(0)]
  requested = skip >= 0
  if (requested & ~active).any():
    raise ValueError('Earlier mask selected a tile with no keys in the target')
  incremental = requested & labels['keep'][i, h, skip.clip(0)]
  after = labels['metrics'][i, h, np.where(requested, skip + 1, 0)]
  new = (after > limit) & (before <= limit)
  return dict(
      rows=int(skip.size),
      requested=int(requested.sum()),
      duplicated=int((requested & ~incremental).sum()),
      additional_k=int(incremental.sum()),
      extra_dots=int(incremental.sum() * 4),
      risky=int(gate_risk.sum()),
      missed_risk=int(new.any(axis=-1).sum()),
      peak_labels=int(peak_unique.sum()),
      peak_misses=int((incremental & peak_unique & (rank[i, h, skip.clip(0)] == peak)).sum()),
      base_violations=int((before > limit).sum()),
      l2_violations=int((after[..., 0] > limit[0]).sum()),
      abs_violations=int((after[..., 1] > limit[1]).sum()),
      new_violations=int(new.sum()),
  )


def pick(profile, cap):
  score = profile['score']
  minimum = score.min(axis=-1)
  if not np.isfinite(minimum).all():
    raise ValueError('Every profile row must have an occupied K tile')
  use = minimum <= cap if cap is not None else np.ones(minimum.shape, bool)
  return np.where(use, score.argmin(axis=-1), -1)


def development_labels(destination, earlier, fallback):
  groups, _, _ = _discover('beta', CAPTURES)
  for block in DEV_BLOCKS:
    for direction in verify.DIRECTIONS:
      for recycle in (5, 10):
        source = earlier['beta', block, direction, recycle - 5]
        indices = source['i']
        paths = []
        for chunk in groups[recycle, block, direction]:
          picked = indices[np.isin(indices, chunk.indices)]
          if not len(picked):
            continue
          path = chunk.path
          meta = chunk.record['metadata']
          for mode in MODES:
            labels = label_chunk(
                path, picked - meta['chunk_start'], meta['scale'], beta_thresholds(fallback, mode),
            )
            name = f'{mode}-r{recycle:02}-b{block:02}-{direction}-{meta["chunk_start"]:04}.npz'
            target = destination / name
            with target.open('xb') as handle:
              np.savez_compressed(
                  handle, **labels, i=picked, recycle=recycle, block=block,
                  direction=direction, mode=mode,
                  source=str(path.relative_to(CAPTURES)), sha256=chunk.source_hash,
              )
          paths.extend(picked)
        if not np.array_equal(paths, indices):
          raise ValueError('Unaligned development target')
        print(f'b{block} {direction} r{recycle} labels', flush=True)


def load_labels(folder):
  groups = {}
  for path in sorted(folder.glob('*.npz')):
    with np.load(path) as z:
      key = (str(z['mode']), int(z['block']), str(z['direction']), int(z['recycle']))
      groups.setdefault(key, []).append({k: z[k] for k in z.files})
  return {
      key: dict(
          **{k: np.concatenate([z[k] for z in parts]) for k in (
              'metrics', 'changes', 'active', 'keep', 'i',
          )},
          sources={str(z['source']): str(z['sha256']) for z in parts},
      )
      for key, parts in groups.items()
  }


def select(destination, earlier, later, threshold_path):
  train = np.concatenate([
      z['score'].min(axis=-1).ravel() for (_, block, _, r), z in earlier.items()
      if block in DEV_BLOCKS and r == 0
  ])
  rows = []
  all_sources = {}
  for mode in MODES:
    candidates = []
    for pct in PERCENTILES:
      cap = float(np.percentile(train, pct)) if pct < 100 else None
      selected = []
      for block in DEV_BLOCKS:
        for direction in verify.DIRECTIONS:
          for prior in (0, 5):
            profile = earlier['beta', block, direction, prior]
            target = later[mode, block, direction, prior + 5]
            if not np.array_equal(profile['i'], target['i']):
              raise ValueError('Unaligned development pair')
            all_sources.update(profile['sources'])
            all_sources.update(target['sources'])
            result = evaluate(target, pick(profile, cap), direction)
            selected.append(dict(
                mode=mode, percentile=pct, cap=cap, block=block, direction=direction,
                prior=prior, target=prior + 5, **result,
            ))
      rows.extend(selected)
      if not sum(r['new_violations'] for r in selected):
        candidates.append(dict(
            percentile=pct, cap=cap, extra_dots=sum(r['extra_dots'] for r in selected),
        ))
    candidates.sort(key=lambda c: (c['extra_dots'], c['percentile']), reverse=True)
    write_json(destination / f'{mode}-choice.json', dict(
        mode=mode, quantization='per-token INT8', selection='beta b1/4/8 r0→r5 and r5→r10',
        eligible=candidates, sources=all_sources, thresholds_sha256=verify.sha256(threshold_path),
    ))
  save_csv(destination / 'development.csv', rows)


def freeze(prior, choice_path, output, rank):
  choice = json.loads(choice_path.read_text())
  candidate = choice['eligible'][rank]
  masks = {}
  sources = {}
  if set(prior) != {('beta', 16, d, 5) for d in verify.DIRECTIONS}:
    raise ValueError('Unexpected earlier b16 profiles')
  for (_, _, direction, _), profile in prior.items():
    skip = pick(profile, candidate['cap'])
    # The original locked beta gate requires the complete 394-row real prefix.
    if not np.array_equal(profile['i'], np.arange(394)) or skip.shape != (394, 4):
      raise ValueError('Missing real beta i/head coverage')
    masks[direction] = dict(
        i=profile['i'].tolist(), skip=skip.tolist(), tiles=profile['score'].shape[-1],
    )
    sources.update(profile['sources'])
  write_json(output, dict(
      mode=choice['mode'], quantization=choice['quantization'], **candidate,
      input='beta', seed=1, block=16, prior_recycle=5, target_recycle=10,
      source_sha256=sources, choice_sha256=verify.sha256(choice_path),
      thresholds_sha256=choice['thresholds_sha256'], masks=masks,
  ))


def _event_skips(event, policy):
  meta = event.record['metadata']
  identity = (meta['input_name'], meta['seed'], meta['layer'] + 1, meta['recycle'])
  if policy is None or identity != tuple(policy[k] for k in ('input', 'seed', 'block', 'target_recycle')):
    return None
  if policy['prior_recycle'] >= meta['recycle']:
    raise ValueError('Expected a strictly earlier mask')
  table = policy['masks'][meta['direction']]
  skips = dict(zip(table['i'], table['skip'], strict=True))
  if len(skips) != len(table['i']):
    raise ValueError('Duplicate i in policy')
  index = np.array([skips.get(i, (-1,) * 4) for i in event.indices], dtype=np.int32)
  if (index.shape != (len(event.indices), 4)
      or not ((-1 <= index) & (index < table['tiles'])).all()):
    raise ValueError('Invalid historical K indices')
  return index


def gate(args, fallback):
  policy = json.loads(args.policy.read_text()) if args.policy else None
  threshold_hash = verify.sha256(args.thresholds)
  if policy and policy['thresholds_sha256'] != threshold_hash:
    raise ValueError('Policy must be evaluated under its calibrated static thresholds')
  prior_mode = policy['mode'] if policy else None
  thresholds = [dict(fallback[k]) for k in ('q_mse', 'k_mse')]
  for setting, value in zip(thresholds, beta_thresholds(fallback, prior_mode or 'overlay'), strict=True):
    setting['512'] = value
  for env, threshold in zip((tile.Q_THRESHOLD_ENV, tile.K_THRESHOLD_ENV), thresholds, strict=True):
    os.environ[env] = json.dumps(threshold)
  replay = verify.replay
  compute = []

  def with_prior(event, run):
    skip = _event_skips(event, policy)
    raw = verify.load_event(event)
    q, k = (np.asarray(x) for x in _scores(*(raw[name] for name in ('query', 'key', 'mask'))))
    q_active = np.isfinite(q).sum(axis=-1)
    k_active = np.isfinite(k).sum(axis=-1)
    length = str(raw['query'].shape[1])
    q_keep, k_keep = q > thresholds[0][length], k > thresholds[1][length]
    main_dots = int((q_active * k_active).sum())
    static_dots = main_dots + int((q_keep.sum(axis=-1) * k_active).sum()) + int(
        (k_keep.sum(axis=-1) * q_active).sum()
    )
    chosen = duplicate = additional = extra = 0
    if skip is not None:
      i, h = np.indices(skip.shape)
      valid = np.isfinite(k[i, h, skip.clip(0)])
      if ((skip >= 0) & ~valid).any():
        raise ValueError('History chose a masked K tile')
      retained = k_keep[i, h, skip.clip(0)] & (skip >= 0)
      chosen, additional = int((skip >= 0).sum()), int(retained.sum())
      duplicate = chosen - additional
      extra = int(q_active[retained].sum())
    meta = event.record['metadata']
    compute.append(dict(
        input=meta['input_name'], direction=meta['direction'], start=meta['chunk_start'],
        main_dots=main_dots, static_dots=static_dots, chosen=chosen, duplicate=duplicate,
        additional=additional, extra_dots=extra, actual_dots=static_dots - extra,
    ))
    if skip is None:
      yield from replay(event, run)
    else:
      token = kernel.prior_key_skip.set(skip)
      try:
        # Fresh trace since this event has different immutable history.
        yield from replay(event, verify.make_replayer('xla', SPEC))
      finally:
        kernel.prior_key_skip.reset(token)

  with patch.object(verify, 'replay', with_prior):
    status = verify.main([
        '--all', '--visualize', '--triangle_attention_kernel', SPEC, '--output-dir', str(args.output),
    ])
  save_csv(args.output / 'dots.csv', compute)
  write_json(args.output / 'policy_provenance.json', dict(
      policy_sha256=verify.sha256(args.policy) if args.policy else None,
      thresholds_sha256=threshold_hash,
      q_mse=thresholds[0], k_mse=thresholds[1], mode=prior_mode or 'static',
  ))
  return status


def audit(args, fallback):
  """Score all active single-tile omissions only after the policy is frozen."""
  policy = json.loads(args.policy.read_text())
  mode = policy['mode']
  thresholds = beta_thresholds(fallback, mode)
  args.output.mkdir(parents=True)
  with (args.gate / 'errors.csv').open(newline='') as handle:
    gate_rows = {
        (row['direction'], int(row['i']), int(row['head'])): row
        for row in csv.DictReader(handle)
        if row['comparison'] == verify.CANDIDATE and row['input'] == 'beta'
        and row['mask_group'] == 'has_keys'
    }
  provenance = json.loads((args.gate / 'policy_provenance.json').read_text())
  if (provenance['policy_sha256'] != verify.sha256(args.policy)
      or provenance['thresholds_sha256'] != verify.sha256(args.thresholds)):
    raise ValueError('Audit policy or thresholds differ from the gate')
  if args.counterfactuals:
    basis = json.loads((args.counterfactuals / 'basis.json').read_text())
    if (basis['mode'], basis['thresholds_sha256']) != (mode, provenance['thresholds_sha256']):
      raise ValueError('Counterfactual basis differs from the gate')
  if len(gate_rows) != 394 * 4 * 2:
    raise ValueError('Original gate lacks complete beta coverage')
  events, _ = verify.discover(verify.DEFAULT_CAPTURE_ROOT, ('beta',), verify.DIRECTIONS)
  rows, diagnostic = [], {}
  for event in events:
    meta = event.record['metadata']
    keep = verify.load_event(event)['mask'][:, 0, 0]
    local = np.flatnonzero(keep.any(axis=-1))
    if not len(local):
      continue
    i_values = np.asarray(event.indices)[local]
    skip = _event_skips(event, policy)[local]
    direction = meta['direction']
    name = f'{direction}-{meta["chunk_start"]:04}.npz'
    source_hash = verify.sha256(event.path)
    if args.counterfactuals:
      path = args.counterfactuals / name
      if basis['files'][name] != verify.sha256(path):
        raise ValueError(f'Changed counterfactual basis: {path}')
      with np.load(path) as data:
        if not np.array_equal(data['i'], i_values) or str(data['sha256']) != source_hash:
          raise ValueError(f'Unaligned counterfactual basis: {path}')
        labels = {key: data[key] for key in ('metrics', 'changes', 'active', 'keep')}
    else:
      labels = label_chunk(event.path, local, meta['scale'], thresholds)
    i, h = np.indices(skip.shape)
    chosen = labels['metrics'][i, h, skip + 1]
    actual = np.array([
        [[float(gate_rows[direction, int(index), head][metric])
          for metric in ('relative_l2', 'max_abs')] for head in range(skip.shape[1])]
        for index in i_values
    ])
    if not np.allclose(chosen, actual, rtol=1e-12, atol=1e-14):
      raise ValueError(f'Counterfactual differs from original gate: {event.path}')
    dest = args.output / name
    np.savez_compressed(
        dest, **labels, i=i_values, skip=skip, source=event.path.name, sha256=source_hash,
    )
    rows.append(dict(
        direction=direction, chunk_start=meta['chunk_start'], **evaluate(labels, skip, direction),
    ))
    diagnostic.setdefault(direction, []).append((labels, skip))
    print(dest.name, flush=True)
  save_csv(args.output / 'risk.csv', rows)
  control = []
  for direction, parts in diagnostic.items():
    skip = np.concatenate([part[1] for part in parts])
    labels = {k: np.concatenate([part[0][k] for part in parts]) for k in parts[0][0]}
    gate_limit = limits('beta', direction)
    prior = labels['metrics'][:, :, 0]
    violations = (labels['metrics'] > gate_limit) & (prior[:, :, None] <= gate_limit)
    i, h = np.indices(skip.shape)
    for shift in range(len(skip)):
      shifted = np.roll(skip, shift, axis=0)
      active = shifted >= 0
      additional = active & labels['keep'][i, h, shifted.clip(0)]
      missed = violations[i, h, shifted + 1]
      control.append(dict(
          direction=direction, shift=shift, requested=int(active.sum()),
          additional_k=int(additional.sum()), new_violations=int(missed.sum()),
      ))
  save_csv(args.output / 'shift-control.csv', control)
  write_json(args.output / 'basis.json', dict(
      mode=mode, thresholds_sha256=provenance['thresholds_sha256'],
      files={path.name: verify.sha256(path) for path in sorted(args.output.glob('*.npz'))},
  ))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest='command', required=True)
  develop = commands.add_parser('develop')
  profiles = commands.add_parser('prior-profiles')
  select_cmd = commands.add_parser('select')
  select_cmd.add_argument('--profiles', type=Path, required=True)
  select_cmd.add_argument('--labels', type=Path, required=True)
  freeze_cmd = commands.add_parser('freeze')
  freeze_cmd.add_argument('--choice', type=Path, required=True)
  freeze_cmd.add_argument('--rank', type=int, default=0, choices=range(len(PERCENTILES)))
  freeze_cmd.add_argument('--profiles', type=Path, required=True)
  gate_cmd = commands.add_parser('gate')
  gate_cmd.add_argument('--policy', type=Path)
  audit_cmd = commands.add_parser('audit')
  audit_cmd.add_argument('--policy', type=Path, required=True)
  audit_cmd.add_argument('--gate', type=Path, required=True)
  audit_cmd.add_argument('--counterfactuals', type=Path)
  for command in (develop, select_cmd, gate_cmd, audit_cmd):
    command.add_argument('--thresholds', type=Path, required=True)
  for command in (develop, profiles, select_cmd, freeze_cmd, gate_cmd, audit_cmd):
    command.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  if args.command == 'prior-profiles':
    collect_profiles(args.output, (16,), (5,), 0)
    return 0
  if args.command == 'freeze':
    if not args.profiles.exists():
      collect_profiles(args.profiles, (16,), (5,), 0)
    freeze(mass.load(args.profiles), args.choice, args.output, args.rank)
    return 0
  fallback = json.loads(args.thresholds.read_text())
  if args.command == 'gate':
    return gate(args, fallback)
  if args.command == 'audit':
    audit(args, fallback)
    return 0
  if args.command == 'select':
    args.output.mkdir(parents=True)
    select(args.output, mass.load(args.profiles), load_labels(args.labels), args.thresholds)
    return 0
  args.output.mkdir(parents=True)
  source = args.output / 'profiles'
  target = args.output / 'labels'
  target.mkdir()
  collect_profiles(source, DEV_BLOCKS, (0, 5), 16)
  early = mass.load(source)
  development_labels(target, early, fallback)
  select(args.output, early, load_labels(target), args.thresholds)
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
