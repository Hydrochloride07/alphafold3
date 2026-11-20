"""Forward-only K residual experiments. One skipped tile makes validation exact."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import verify


def snapshots(folder):
  chunks = defaultdict(list)
  for path in sorted(folder.glob('*.npz')):
    with np.load(path) as z:
      ident = (str(z['dataset']), int(z['block']), str(z['direction']), int(z['recycle']))
      chunks[ident].append({k: z[k] for k in z.files})
  result = {}
  for ident, parts in chunks.items():
    parts.sort(key=lambda z: z['i'][0])
    data = {
      key: np.concatenate([z[key] for z in parts])
      for key in (
        'i',
        'q_mse',
        'k_mse',
        'q_drop',
        'k_drop',
        'token_error',
        'token_no_q',
        'full_metrics',
      )
    }
    if len(np.unique(data['i'])) != len(data['i']) or any(
      not np.array_equal(z['real'], parts[0]['real']) for z in parts
    ):
      raise ValueError(f'Inconsistent chunks: {ident}')
    data['real'] = parts[0]['real']
    data['sources'] = {str(z['source']): str(z['sha256']) for z in parts}
    result[ident] = data
  return result


def save_csv(path, rows):
  with path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)


def limits(name, direction):
  groups = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())['groups']
  (group,) = (
    x['capture_worst']
    for x in groups
    if (x['input'], x['direction'], x['mask_group']) == (name, direction, 'has_keys')
  )
  return np.array([min(0.01, 1.2 * group['relative_l2']), 1.2 * group['max_abs']])


def prediction(source, mode, cap, *, transfer=None):
  """Returns a key-tile index per i/head, or -1 (retain every compensation)."""
  real = source['real']
  occupied, count = np.unique(real // 64, return_counts=True)
  peak = source['k_drop'][:, :, occupied, 1]
  mse = source['k_mse'][:, :, occupied]
  if mode == 'prior-impact':
    score = peak
  elif mode == 'prior-mse':
    score = mse
  elif mode == 'prior-mass-mse':
    score = mse * count**2
  elif mode in ('softmax-v', 'softmax-mass'):
    channel = 0 if mode == 'softmax-v' else 1
    score = source['proxy'][:, :, occupied, channel]
    idx = np.argmin(score, axis=-1)
    return np.where(score.min(axis=-1) <= cap, occupied[idx], -1)
  elif mode == 'fixed':
    score = np.broadcast_to(np.mean(peak, axis=0), peak.shape)
  elif mode in ('transfer-head', 'local-head'):
    if mode == 'local-head':
      transfer = source
    # Coordinates are unaligned between proteins. Transfer only head preference.
    head = np.argmin(transfer['k_drop'][:, :, (transfer['real'][-1] // 64), 1].mean(axis=0))
    index = np.full(mse.shape[:2], -1, int)
    index[:, head] = occupied[-1]
    return index
  else:
    raise ValueError(mode)
  idx = np.argmin(score, axis=-1)
  # A fixed block/head lookup can amortize calibration over later outer rows.
  # Only the impact oracle reads the prior per-row counterfactual at inference.
  if mode == 'prior-impact':
    guard = np.take_along_axis(peak, idx[..., None], axis=2)[..., 0]
  else:
    envelope = np.percentile(peak, 95, axis=0)
    guard = envelope[np.arange(peak.shape[1]), idx]
  return np.where(guard <= cap, occupied[idx], -1)


def evaluate(early, late, direct, mode, cap, transfer=None):
  if not np.array_equal(early['i'], late['i']) or not np.array_equal(early['real'], late['real']):
    raise ValueError('Unaligned pair')
  idx = prediction(early, mode, cap, transfer=transfer)
  occ = np.unique(late['real'] // 64)
  ii, hh = np.indices(idx.shape)
  chosen = late['k_drop'][ii, hh, idx.clip(0)]
  before = late['full_metrics']
  after = np.where(idx[..., None] >= 0, chosen[..., 4:6], before)
  lim = limits('beta', direct)
  rank = late['k_drop'][:, :, occ, 1]
  # A unique largest peak is the prospective high-risk label. Exclude tied maxima.
  maximum = rank.max(axis=-1)
  unique = (rank == maximum[..., None]).sum(axis=-1) == 1
  dropped = idx >= 0
  hits = dropped & (chosen[..., 1] == maximum) & unique
  nquery = late['q_mse'].shape[-1]
  risky = ((late['k_drop'][:, :, occ, 4:6] > lim) & (before[:, :, None, :] <= lim)).any(axis=-1)
  missed_risky = ((after > lim) & (before <= lim)).any(axis=-1)
  return dict(
    gate_risk_tiles=int(risky.sum()),
    missed_gate_risk_tiles=int(missed_risky.sum()),
    rows=idx.size,
    skipped=int(dropped.sum()),
    saved_dots=int(dropped.sum() * nquery),
    total_dots=3 * idx.size * len(occ) * nquery,
    high_risk=int(unique.sum()),
    missed_high_risk=int(hits.sum()),
    base_violations=int((before > lim).sum()),
    l2_violations=int((after[..., 0] > lim[0]).sum()),
    abs_violations=int((after[..., 1] > lim[1]).sum()),
    new_violations=int(((after > lim) & (before <= lim)).sum()),
    new_bf16_only=int(
      ((after > lim) & (before <= lim) & (chosen[..., 6:8] <= lim) & dropped[..., None]).sum()
    ),
  )


MODES = ('prior-impact', 'prior-mse', 'prior-mass-mse', 'fixed', 'transfer-head', 'local-head')
CAPS = (0.001, 0.004, 0.016, 1e6)


def screening(beta, short, out):
  rows = []
  for (name, block, direct, target), late in beta.items():
    if target == 0:
      continue
    for prev in (0, 5):
      if prev >= target:
        continue
      early = beta[name, block, direct, prev]
      for mode in MODES:
        for cap in CAPS[-1:] if mode in ('transfer-head', 'local-head') else CAPS:
          result = evaluate(early, late, direct, mode, cap, short['37aa_2JO9', block, direct, prev])
          rows.append(
            dict(
              split='selection' if target == 5 and block != 16 else 'holdout',
              block=block,
              direction=direct,
              early=prev,
              late=target,
              mode=mode,
              cap=cap,
              **result,
            )
          )
  save_csv(out / 'forward.csv', rows)
  # Select on r0 -> r5, b1/4/8 only. Break ties in favor of the less expensive
  # persistent table, then smaller caps. Evaluate B16 only after selection.
  configs = []
  for mode in ('fixed', 'prior-mass-mse', 'prior-mse', 'prior-impact'):
    for cap in CAPS:
      subset = [
        r for r in rows if r['split'] == 'selection' and (r['mode'], r['cap']) == (mode, cap)
      ]
      if sum(r['new_violations'] for r in subset) == 0:
        configs.append((sum(r['saved_dots'] for r in subset), mode, cap))
  if not configs:
    raise ValueError('No policy passed selection')
  # Separate feasibility of an oracle from the cheaper deployable strategies.
  practical = [c for c in configs if c[1] != 'prior-impact']
  choice = max(practical, key=lambda c: c[0])
  (out / 'choice.json').write_text(
    json.dumps(
      dict(
        mode=choice[1],
        cap=choice[2],
        saved_dots=choice[0],
        selection='beta b1/4/8 r0 -> r5, both directions, 16 outer indices',
        eligible=configs,
      ),
      indent=2,
    )
  )


if __name__ == '__main__':
  import argparse

  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('results', type=Path)
  a = p.parse_args()
  screening(snapshots(a.results / 'beta'), snapshots(a.results / 'short'), a.results)
