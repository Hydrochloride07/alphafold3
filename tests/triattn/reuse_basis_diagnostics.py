"""Separate omitted-delta error from the integer quantization and BF16 rounding."""

import argparse
from pathlib import Path

import numpy as np
import verify
from mod.triattn import sageattention2pp_reuse_basis as kernel
from reuse_basis_experiment import bf16, drift, historical_events, run_reuse, write_csv


def weighted_value(logits, values):
  weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
  return (weights / weights.sum(axis=-1, keepdims=True)) @ values


def exact_replay(q0, k0, q, k, v, bias, scale, keep):
  """Historical operands and the three retained terms computed in FP64."""
  q0, q = [a.astype(np.float64) for a in (q0, q)]
  k0, k, v = [a[keep].astype(np.float64) for a in (k0, k, v)]
  # Key centering changes logits by a row-wise constant only.
  k0 -= k0.mean(axis=0)
  k -= k.mean(axis=0)
  q_delta, k_delta = q - q0, k - k0
  lost = (q_delta @ k_delta.T) * scale
  logits = (q @ k.T) * scale + bias[:, keep]
  return weighted_value(logits - lost, v), np.abs(lost).max()


def diagnostics(args):
  rows = []
  for block in args.blocks:
    earlier = historical_events(
      args.dataset, {r for pair in args.pair for r in pair}, block
    )
    hashes = {str(event.path): verify.sha256(event.path) for event in earlier.values()}
    for source, target in args.pair:
      for (recycle, direction, start), event in earlier.items():
        if recycle != target:
          continue
        prior = earlier[source, direction, start]
        if prior.indices != event.indices:
          raise ValueError(f'Mismatched outer indices: {event.path}')
        old, now = verify.load_event(prior), verify.load_event(event)
        if not np.array_equal(old['mask'], now['mask']):
          raise ValueError('A matched pair has different masks')
        valid = np.flatnonzero(now['mask'].reshape(len(event.indices), -1).any(axis=1))
        if not valid.size:
          continue
        loc = valid[
          np.linspace(0, len(valid) - 1, min(len(valid), args.sample), dtype=int)
        ]
        raw = {
          k: now[k] if k == 'bias' else now[k][loc]
          for k in ('query', 'key', 'value', 'bias', 'mask')
        }
        scale = event.record['metadata']['scale']
        q, k, v, b = [
          verify.decode_bfloat16(raw[n]) for n in ('query', 'key', 'value', 'bias')
        ]
        oq, ok = [verify.decode_bfloat16(old[n][loc]) for n in ('query', 'key')]
        basis = kernel.prepare(
          bf16(old['query'][loc]), bf16(old['key'][loc]), raw['mask']
        )
        fresh = kernel.prepare(bf16(raw['query']), bf16(raw['key']), raw['mask'])
        bound = np.asarray(drift(raw['query'], raw['key'], raw['mask'], basis, scale))
        outputs = {
          label: np.asarray(
            run_reuse(
              **raw, basis=state, scale=scale, residual_bits=8, cross=cross, bound=None
            ),
            np.float32,
          )
          for label, state, cross in [
            ('reuse2', basis, False),
            ('reuse3', basis, True),
            ('fresh2', fresh, False),
          ]
        }
        for local, i in enumerate(loc):
          keep = raw['mask'][local, 0, 0]
          for head in range(q.shape[2]):
            at = local, slice(None), head
            exact = verify.reference_head(q[at], k[at], v[at], b[0, head], keep, scale)
            dropped, lost = exact_replay(
              oq[at], ok[at], q[at], k[at], v[at], b[0, head], scale, keep
            )
            for label, output in [
              ('fp64-omit', dropped),
              *((name, out[at]) for name, out in outputs.items()),
            ]:
              metrics = verify.metrics(exact, output)
              rows.append(
                dict(
                  dataset=args.dataset,
                  block=block,
                  source=source,
                  target=target,
                  direction=direction,
                  i=event.indices[i],
                  head=head,
                  scheme=label,
                  drift_bound=float(bound[local, head]),
                  omitted_peak=float(lost),
                  source_sha256=hashes[str(prior.path)],
                  target_sha256=hashes[str(event.path)],
                  **metrics,
                )
              )
  write_csv(args.output, rows)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--dataset', choices=('beta', '37aa_2JO9'), required=True)
  parser.add_argument('--blocks', type=int, nargs='+', default=[1, 4, 8])
  parser.add_argument('--pair', type=int, nargs=2, action='append', required=True)
  parser.add_argument('--sample', type=int, default=8)
  parser.add_argument('--output', type=Path, required=True)
  diagnostics(parser.parse_args())
