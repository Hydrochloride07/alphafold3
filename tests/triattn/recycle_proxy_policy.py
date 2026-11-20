"""Calibrate earlier softmax-proxy cutoffs and score an untouched later recycle."""

import argparse
import json
from pathlib import Path
import numpy as np
from recycle_policy import evaluate, save_csv, snapshots


def attach(data, folder):
  records = {}
  for p in folder.glob('*.npz'):
    with np.load(p) as z:
      records[str(z['source'])] = str(z['sha256']), z['i'], z['proxy']
  for key, z in data.items():
    if key[-1] == 10:
      continue
    rows = {}
    for source, digest in z['sources'].items():
      recorded, idx, values = records[source]
      if recorded != digest:
        raise ValueError('Proxy source mismatch')
      rows.update(zip(idx, values, strict=True))
    z['proxy'] = np.stack([rows[i] for i in z['i']])
  return data


def screen(out):
  beta = attach(snapshots(out / 'beta'), out / 'proxy-beta')
  rows = []
  opts = []
  for ch, mode in enumerate(('softmax-v', 'softmax-mass')):
    training = np.concatenate(
      [
        np.nanmin(z['proxy'][..., ch], axis=-1).ravel()
        for (_, b, _, r), z in beta.items()
        if r == 0 and b != 16
      ]
    )
    for pct in (10, 25, 50, 75, 100):
      cap = float(np.percentile(training, pct)) if pct != 100 else 1e6
      for (name, b, d, t), later in beta.items():
        if t == 0 or b == 16:
          continue
        for e in (0, 5):
          if e >= t:
            continue
          res = evaluate(beta[name, b, d, e], later, d, mode, cap)
          rows.append(
            dict(mode=mode, percentile=pct, cap=cap, early=e, late=t, block=b, direction=d, **res)
          )
      sel = [r for r in rows if (r['late'], r['mode'], r['cap']) == (5, mode, cap)]
      if sum(r['new_violations'] for r in sel) == 0:
        opts.append((sum(r['saved_dots'] for r in sel), mode, cap, pct))
  save_csv(out / 'proxy-forward.csv', rows)
  # Separate low-cost finalist: discard the V moment, require zero missed
  # top-1 peak tiles and zero new metric failures on the development holdout.
  finalists = []
  for saved, mode, cap, pct in opts:
    if mode != 'softmax-mass':
      continue
    audit = [r for r in rows if (r['early'], r['late'], r['mode'], r['cap']) == (5, 10, mode, cap)]
    if not sum(r['missed_high_risk'] + r['new_violations'] for r in audit):
      finalists.append((sum(r['saved_dots'] for r in audit), cap, pct))
  _, cap, pct = max(finalists)
  (out / 'mass-choice.json').write_text(
    json.dumps(
      dict(
        mode='softmax-mass',
        cap=cap,
        percentile=pct,
        selection='beta b1/4/8 r0 -> r5 and r5 -> r10; b16 excluded',
      ),
      indent=2,
    )
  )
  best = max(opts, key=lambda x: x[0])
  (out / 'proxy-choice.json').write_text(
    json.dumps(
      dict(
        mode=best[1],
        cap=best[2],
        percentile=best[3],
        selection='r0 -> r5, b1/4/8 only',
        eligible=opts,
      ),
      indent=2,
    )
  )


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('out', type=Path)
  screen(p.parse_args().out)
