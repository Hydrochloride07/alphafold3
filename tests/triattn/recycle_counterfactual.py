"""Collect one-sided INT8 residual omissions on real, aligned attention captures."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import verify
from tile_residual_token_replay import CAPTURES, RUNS
from mod.triattn import sageattention2pp_recycle as kernel
from mod.triattn import sageattention2pp_qk_per_thread_gated as gated
from mod.triattn import sageattention2pp_tile_residual as tile


@jax.jit
def interventions(q, k, v, b, valid, scale):
  length = len(q)
  qt, qp, kp = tile._sizes(length)
  nq, nk = (length + qp) // qt, (length + kp) // 64
  qvalid = (jnp.arange(length + qp) < length).reshape(-1, qt)
  q, k, v = (jnp.pad(x, ((0, p), (0, 0))) for x, p in ((q, qp), (k, kp), (v, kp)))
  b = jnp.pad(b, ((0, qp), (0, kp)))
  valid = jnp.pad(valid, (0, kp))
  q_all, k_all = jnp.ones(nq, bool), jnp.ones(nk, bool)

  def run(qm, km):
    return kernel.head(q, k, v, b, valid, qvalid, qm, km, scale)[:length]

  full = run(q_all, k_all)
  # Different query tiles have disjoint output rows. Slice this single intervention below.
  no_q = run(~q_all, k_all)
  no_k = jax.lax.map(lambda j: run(q_all, jnp.arange(nk) != j), jnp.arange(nk))
  return full, no_q, no_k


scores = jax.jit(lambda q, k, m: gated.tile_scores(q, k, m, main_limit=127.0))


def rounded(x):
  return x.astype(ml_dtypes.bfloat16).astype(np.float32)


def summarize(full, no_q, no_k, ref, real):
  qt, qp, _ = tile._sizes(len(full))
  post = rounded(full)
  denom = np.linalg.norm(ref)
  data = dict(
    token_error=np.sqrt(np.mean((post - ref) ** 2, axis=1)),
    token_no_q=np.sqrt(np.mean((rounded(no_q) - ref) ** 2, axis=1)),
  )
  data['full_metrics'] = np.array([np.linalg.norm(post - ref) / denom, abs(post - ref).max()])
  for side, n in [('q', (len(full) + qp) // qt), ('k', len(no_k))]:
    rows = []
    for j in range(n):
      out = no_k[j] if side == 'k' else full.copy()
      if side == 'q':
        s = slice(j * qt, (j + 1) * qt)
        out[s] = no_q[s]
      delta = out - full
      cast = rounded(out)
      rows.append(
        [
          np.linalg.norm(delta) / denom,
          abs(delta).max(),
          np.linalg.norm(cast - post) / denom,
          abs(cast - post).max(),
          np.linalg.norm(cast - ref) / denom,
          abs(cast - ref).max(),
          np.linalg.norm(out - ref) / denom,
          abs(out - ref).max(),
          np.sqrt(np.mean(np.square(delta[real]))),
        ]
      )
    data[side + '_drop'] = np.asarray(rows)
  return data


METRICS = [
  'delta_l2_pre_rel',
  'delta_peak_pre',
  'delta_l2_post_rel',
  'delta_peak_post',
  'error_l2_post_rel',
  'error_peak_post',
  'error_l2_pre_rel',
  'error_peak_pre',
  'delta_real_pre_rms',
]


def collect(args):
  run = args.capture_root / RUNS[args.dataset]
  manifest = run / 'events.jsonl'
  args.output.mkdir(parents=True, exist_ok=True)
  for line in manifest.read_text().splitlines():
    row = json.loads(line)
    meta = json.loads((run / row['json']).read_text())['metadata']
    if (meta.get('stage'), meta.get('operator')) != ('trunk', 'attention'):
      continue
    rec, block, direct = meta['recycle'], meta['layer'] + 1, meta['direction']
    if rec not in args.recycles or block not in args.blocks:
      continue
    if args.exclude_gate and (rec, block) == (10, 16) and args.dataset == 'beta':
      continue
    path = run / row['npz']
    start = meta['chunk_start']
    with np.load(path) as z:
      m = z['mask'][:, 0, 0]
      real = np.flatnonzero(m.any(axis=0))
      if not len(real):
        continue
      # These dense square captures share a real-token prefix on both axes.
      if not np.all(m[m.any(axis=1)] == m.any(axis=0)) or not np.array_equal(
        np.flatnonzero(m.any(axis=1)) + start, real[(real >= start) & (real < meta['chunk_end'])]
      ):
        raise ValueError('Use explicit outer and query indices for this mask layout')
      picked = (
        real
        if args.sample_i == 0
        else real[np.linspace(0, len(real) - 1, args.sample_i, dtype=int)]
      )
      idx = picked[(picked >= start) & (picked < meta['chunk_end'])] - start
      if not len(idx):
        continue
      if meta['seed'] != 1 or meta['layout'] != '...qhc' or meta.get('sampled_i') is not None:
        raise ValueError('Unexpected source capture')
      q, k, v = (verify.decode_bfloat16(z[name][idx]) for name in verify.QKV)
      b = verify.decode_bfloat16(z['bias'][0])
    qs, ks = (np.asarray(x) for x in scores(q, k, m[idx, None, None, :]))
    observations = []
    for local, i in enumerate(idx):
      heads = []
      for h in range(q.shape[2]):
        operands = (q[local, :, h], k[local, :, h], v[local, :, h], b[h], m[i], meta['scale'])
        ref = verify.reference_head(*operands)
        outs = tuple(np.asarray(x) for x in interventions(*operands))
        heads.append(summarize(*outs, ref, real))
      observations.append({key: np.stack([item[key] for item in heads]) for key in heads[0]})
    arrays = {key: np.stack([item[key] for item in observations]) for key in observations[0]}
    target = args.output / f'{args.dataset}-r{rec:02}-b{block:02}-{direct}-{start:04}.npz'
    if not all(np.isfinite(x).all() for x in arrays.values()):
      raise ValueError('Nonfinite counterfactual')
    with target.open('xb') as handle:
      np.savez_compressed(
        handle,
        **arrays,
        q_mse=qs,
        k_mse=ks,
        i=idx + start,
        real=real,
        dataset=args.dataset,
        recycle=rec,
        block=block,
        direction=direct,
        source=str(path.relative_to(args.capture_root)),
        sha256=verify.sha256(path),
        drop_metrics=METRICS,
      )
    print(target.name, len(idx), flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--capture-root', type=Path, default=CAPTURES)
  parser.add_argument('--dataset', choices=['37aa_2JO9', 'beta'], required=True)
  parser.add_argument('--blocks', nargs='+', type=int, default=[1, 4, 8, 16])
  parser.add_argument('--recycles', nargs='+', type=int, required=True)
  parser.add_argument('--sample-i', type=int, default=16)
  parser.add_argument('--exclude-gate', action='store_true')
  parser.add_argument('--output', type=Path, required=True)
  collect(parser.parse_args())
