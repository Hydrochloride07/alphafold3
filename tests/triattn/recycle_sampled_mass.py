"""Build earlier-recycle masks from sparse query rows, without V or output labels."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
import verify
from mod.triattn import sageattention2pp_qk_per_thread_gated as gated
from mod.triattn import sageattention2pp_tile_residual as tile
from tile_residual_token_replay import CAPTURES, RUNS
from recycle_policy import save_csv, snapshots, evaluate


@jax.jit
def key_mse(key, keep):
  blocks = tile._center_key(key, keep).reshape(-1, 64, key.shape[-1])
  return jax.vmap(lambda x, m: gated._primary(x, m, gated._KEY_LAYOUT, 127.0)[2])(
    blocks, keep.reshape(-1, 64)
  )


def sampled_score(q, k, bias, keep, scale, stride):
  length, dim = q.shape
  rows = np.arange(stride // 2, length, stride)
  means = q.reshape(-1, 128, dim).mean(axis=1)
  qnorm = np.linalg.norm(q[rows] - means[rows // 128], axis=1)
  mse = np.asarray(key_mse(k, keep))
  logits = (q[rows] @ k.T) * scale + bias[rows]
  logits[:, ~keep] = -np.inf
  p = np.exp(logits - logits.max(axis=-1, keepdims=True))
  p /= p.sum(axis=-1, keepdims=True)
  mass = p.reshape(len(rows), -1, 64).sum(axis=-1)
  score = (scale * qnorm[:, None] * np.sqrt(mse) * mass).max(axis=0)
  return np.where(keep.reshape(-1, 64).any(axis=-1), score, np.inf)


def collect(args):
  run = CAPTURES / RUNS['beta']
  args.output.mkdir(parents=True, exist_ok=True)
  for line in (run / 'events.jsonl').read_text().splitlines():
    row = json.loads(line)
    m = json.loads((run / row['json']).read_text())['metadata']
    if (m.get('stage'), m.get('operator')) != ('trunk', 'attention'):
      continue
    b, d, r = m['layer'] + 1, m['direction'], m['recycle']
    if b not in args.blocks or r not in args.recycles:
      continue
    if m['seed'] != 1 or m['input_name'] != 'beta' or m['layout'] != '...qhc':
      raise ValueError('Unexpected source')
    path = run / row['npz']
    with np.load(path) as z:
      masks = z['mask'][:, 0, 0]
      real = np.flatnonzero(masks.any(axis=0))
      if not len(real):
        continue
      idx = (
        real
        if args.sample_i == 0
        else real[np.linspace(0, len(real) - 1, args.sample_i, dtype=int)]
      )
      idx = idx[(idx >= m['chunk_start']) & (idx < m['chunk_end'])]
      if not len(idx):
        continue
      local = idx - m['chunk_start']
      if not masks[local].any(axis=-1).all():
        raise ValueError('Invalid outer i')
      q, k = (verify.decode_bfloat16(z[n][local]) for n in ('query', 'key'))
      bias = verify.decode_bfloat16(z['bias'][0])
    proxy = np.stack(
      [
        [
          sampled_score(q[j, :, h], k[j, :, h], bias[h], masks[i], m['scale'], args.stride)
          for h in range(q.shape[2])
        ]
        for j, i in enumerate(local)
      ]
    )
    dest = args.output / f'beta-r{r:02}-b{b:02}-{d}-{m["chunk_start"]:04}.npz'
    with dest.open('xb') as f:
      np.savez_compressed(
        f,
        score=proxy,
        i=idx,
        direction=d,
        block=b,
        recycle=r,
        stride=args.stride,
        source=str(path.relative_to(CAPTURES)),
        sha256=verify.sha256(path),
      )
    print(dest.name, flush=True)


def load(folder):
  groups = {}
  for path in sorted(folder.glob('*.npz')):
    with np.load(path) as z:
      key = ('beta', int(z['block']), str(z['direction']), int(z['recycle']))
      groups.setdefault(key, []).append({k: z[k] for k in z.files})
  return {
    key: dict(
      i=np.concatenate([z['i'] for z in parts]),
      score=np.concatenate([z['score'] for z in parts]),
      sources={str(z['source']): str(z['sha256']) for z in parts},
      strides={int(z['stride']) for z in parts},
    )
    for key, parts in groups.items()
  }


def selection(args):
  early = load(args.profiles)
  beta = snapshots(args.results / 'beta')
  (stride,) = {s for z in early.values() for s in z['strides']}
  train = np.concatenate(
    [z['score'].min(axis=-1).ravel() for (_, b, d, r), z in early.items() if r == 0 and b != 16]
  )
  rows = []
  opts = []
  for pct in (10, 25, 50, 75, 100):
    cap = float(np.percentile(train, pct)) if pct != 100 else 1e6
    for key, profile in early.items():
      name, b, d, r = key
      if b == 16:
        continue
      z = beta[key]
      if not np.array_equal(z['i'], profile['i']) or z['sources'] != profile['sources']:
        raise ValueError('Source mismatch')
      z['proxy'] = np.repeat(profile['score'][..., None], 2, axis=-1)
      for t in (5, 10):
        if t <= r:
          continue
        res = evaluate(z, beta[name, b, d, t], d, 'softmax-mass', cap)
        rows.append(dict(percentile=pct, cap=cap, early=r, late=t, block=b, direction=d, **res))
    selected = [v for v in rows if v['percentile'] == pct and v['late'] - v['early'] == 5]
    if not sum(v['new_violations'] for v in selected) and not sum(
      v['missed_high_risk'] for v in selected if v['late'] == 10
    ):
      opts.append((sum(v['saved_dots'] for v in selected), pct, cap))
  label = 'sampled' if stride == 32 else 'full-mass'
  save_csv(args.results / f'{label}-forward.csv', rows)
  _, pct, cap = max(opts)
  args.output.write_text(
    json.dumps(
      dict(
        mode=label + '-mass' if stride == 32 else label,
        stride=stride,
        cap=cap,
        percentile=pct,
        selection='beta b1/4/8 r0 -> r5 and r5 -> r10, both directions',
        eligible=opts,
      ),
      indent=2,
    )
  )


def freeze(args):
  choice = json.loads(args.choice.read_text())
  masks, sources = {}, {}
  for (name, b, d, r), z in load(args.profiles).items():
    if (name, b, r) != ('beta', 16, 5) or z['strides'] != {choice['stride']}:
      raise ValueError('Unexpected prior')
    s = z['score']
    idx = np.where(s.min(axis=-1) <= choice['cap'], s.argmin(axis=-1), -1)
    masks[d] = dict(i=z['i'].tolist(), skip=idx.tolist(), tiles=s.shape[-1])
    sources.update(z['sources'])
  if set(masks) != set(verify.DIRECTIONS):
    raise ValueError('Missing direction')
  with args.output.open('x') as f:
    json.dump(
      dict(
        mode=choice['mode'],
        cap=choice['cap'],
        stride=choice['stride'],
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


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest='cmd', required=True)
  c = sub.add_parser('collect')
  c.add_argument('--blocks', nargs='+', type=int, required=True)
  c.add_argument('--recycles', nargs='+', type=int, required=True)
  c.add_argument('--sample-i', type=int, default=16)
  c.add_argument('--stride', type=int, choices=(1, 32), default=32)
  s = sub.add_parser('select')
  s.add_argument('--results', type=Path, required=True)
  f = sub.add_parser('freeze')
  f.add_argument('--choice', type=Path, required=True)
  for parser in (s, f):
    parser.add_argument('--profiles', type=Path, required=True)
  for parser in (s, c, f):
    parser.add_argument('--output', type=Path, required=True)
  a = p.parse_args()
  {'collect': collect, 'select': selection, 'freeze': freeze}[a.cmd](a)
