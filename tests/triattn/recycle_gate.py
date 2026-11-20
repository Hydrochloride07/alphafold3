"""Freeze a forward mask, then replay it using the unmodified verify --all gate."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import verify
from mod.triattn import sageattention2pp_recycle as kernel
from mod.triattn import sageattention2pp_tile_residual as tile
from recycle_policy import snapshots, prediction

SPEC = 'mod.triattn.sageattention2pp_recycle:attention'


def freeze(args):
  choice = json.loads(args.choice.read_text())
  mode, cap = args.mode or choice['mode'], args.cap if args.cap is not None else choice['cap']
  sources, masks = {}, {}
  data = snapshots(args.prior)
  if args.proxy:
    from recycle_proxy_policy import attach

    attach(data, args.proxy)
  for (name, block, direct, r), z in data.items():
    if (name, block, r) != ('beta', 16, 5) or direct in masks:
      raise ValueError('Expected complete earlier beta r5/b16 snapshots')
    if not np.array_equal(z['real'], z['i']):
      raise ValueError('Missing valid outer indices')
    idx = prediction(z, mode, cap)
    masks[direct] = dict(i=z['i'].tolist(), skip=idx.tolist(), tiles=z['k_mse'].shape[-1])
    sources.update(z['sources'])
  if set(masks) != set(verify.DIRECTIONS):
    raise ValueError('Missing direction')
  with args.output.open('x') as f:
    json.dump(
      dict(
        mode=mode,
        cap=cap,
        input='beta',
        seed=1,
        block=16,
        prior_recycle=5,
        target_recycle=10,
        source_sha256=sources,
        choice_sha256=verify.sha256(args.choice),
        masks=masks,
      ),
      f,
    )


def gate(args):
  policy = json.loads(args.policy.read_text())
  default = json.loads(args.fallback.read_text())
  for env, key in [(tile.Q_THRESHOLD_ENV, 'q_mse'), (tile.K_THRESHOLD_ENV, 'k_mse')]:
    os.environ[env] = json.dumps(default[key])
  replay = verify.replay

  def with_prior(event, run):
    meta = event.record['metadata']
    ident = (meta['input_name'], meta['seed'], meta['layer'] + 1, meta['recycle'])
    if ident != tuple(policy[k] for k in ('input', 'seed', 'block', 'target_recycle')):
      yield from replay(event, run)
      return
    if policy['prior_recycle'] >= meta['recycle']:
      raise ValueError('Mask must come from an earlier recycle')
    table = policy['masks'][meta['direction']]
    skips = dict(zip(table['i'], table['skip'], strict=True))
    mask = np.ones((len(event.indices), 4, table['tiles']), bool)
    for local, i in enumerate(event.indices):
      for h, ki in enumerate(skips.get(i, ())):
        if ki >= 0:
          mask[local, h, ki] = False
    token = kernel.prior_key_mask.set(mask)
    try:
      # Fresh trace for each distinct immutable mask; no mutable state inside JIT.
      yield from replay(event, verify.make_replayer('xla', SPEC))
    finally:
      kernel.prior_key_mask.reset(token)

  with patch.object(verify, 'replay', with_prior):
    status = verify.main(
      ['--all', '--triangle_attention_kernel', SPEC, '--output-dir', str(args.output)]
    )
  (args.output / 'policy_provenance.json').write_text(
    json.dumps(
      dict(
        policy_sha256=verify.sha256(args.policy),
        fallback_sha256=verify.sha256(args.fallback),
        mode=policy['mode'],
        cap=policy['cap'],
        q_mse=default['q_mse'],
        k_mse=default['k_mse'],
      ),
      indent=2,
    )
  )
  return status


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest='cmd', required=True)
  f = sub.add_parser('freeze')
  f.add_argument('--choice', type=Path, required=True)
  f.add_argument('--proxy', type=Path)
  f.add_argument('--prior', type=Path, required=True)
  f.add_argument('--mode', choices=['fixed', 'prior-impact', 'prior-mse', 'prior-mass-mse'])
  f.add_argument('--cap', type=float)
  g = sub.add_parser('gate')
  g.add_argument('--policy', type=Path, required=True)
  g.add_argument('--fallback', type=Path, required=True)
  for group in (f, g):
    group.add_argument('--output', type=Path, required=True)
  args = p.parse_args()
  raise SystemExit(freeze(args) if args.cmd == 'freeze' else gate(args))
