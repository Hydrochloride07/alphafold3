"""Summarize matched snapshots and independently audit prospective mask predictions."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from recycle_policy import limits, save_csv, snapshots


def rank_summary(out):
  with (out / 'stability.csv').open() as f:
    rows = list(csv.DictReader(f))
  result = []
  for group in ([], ['gap'], ['direction'], ['head'], ['block']):
    groups = defaultdict(list)
    for row in rows:
      keys = ('dataset', 'axis', 'field', 'exclude_last', *group)
      groups[tuple(row[k] for k in keys)].append(row)
    for key, items in groups.items():
      z = dict.fromkeys(('gap', 'direction', 'head', 'block'), 'all')
      z.update(zip(keys, key, strict=True))
      z['rank_rows'] = sum(int(r['rank_rows']) for r in items)
      z['hot_rows'] = sum(int(r['hot_rows']) for r in items)
      for metric in (
        'rho',
        'recall',
        'shift_recall',
        'near',
        'shift_near',
        'distance',
        'shift_distance',
      ):
        weight = 'rank_rows' if metric == 'rho' else 'hot_rows'
        z[metric] = (
          sum(float(r[metric]) * int(r[weight]) for r in items if r[metric]) / z[weight]
          if z[weight]
          else None
        )
      result.append(z)
  save_csv(out / 'stability-summary.csv', result)


def query_screen(out):
  data = snapshots(out / 'beta')
  rows = []
  for (name, b, d, t), late in data.items():
    if t == 0:
      continue
    for early in [0, 5]:
      if early >= t:
        continue
      source = data[name, b, d, early]
      ii, hh = np.indices(source['q_mse'].shape[:2])
      for side, width in [('q', 128), ('k', 64)]:
        pos = np.unique(late['real'] // width)
        for method in ['mse', 'impact', 'fixed']:
          if method == 'mse':
            score = source[side + '_mse'][:, :, pos]
          else:
            score = source[side + '_drop'][:, :, pos, 1]
            if method == 'fixed':
              score = np.broadcast_to(score.mean(axis=0), score.shape)
          idx = pos[score.argmin(axis=-1)]
          dropped = late[side + '_drop'][ii, hh, idx]
          after = dropped[..., 4:6]
          lim = limits(name, d)
          newly = (after > lim) & (late['full_metrics'] <= lim)
          risk = late[side + '_drop'][:, :, pos, 1]
          unique = (risk == risk.max(axis=-1, keepdims=True)).sum(axis=-1) == 1
          cost = late['q_mse'].shape[-1] if side == 'k' else len(np.unique(late['real'] // 64))
          rows.append(
            dict(
              block=b,
              direction=d,
              early=early,
              late=t,
              side=side,
              score=method,
              rows=idx.size,
              unique_high_risk=int(unique.sum()),
              missed_top=int((unique & (dropped[..., 1] == risk.max(axis=-1))).sum()),
              new_l2=int(newly[..., 0].sum()),
              new_abs=int(newly[..., 1].sum()),
              post_only=int((newly & (dropped[..., 6:8] <= lim)).sum()),
              saved_dots=idx.size * cost,
            )
          )
  save_csv(out / 'one-drop.csv', rows)


def audit(out):
  data = snapshots(out / 'target-audit')
  if len(data) != 2 or any(len(z['i']) != 394 for z in data.values()):
    raise ValueError('Incomplete target audit')
  results = []
  controls = []
  frozen = []
  for folder in sorted(out.glob('gate-*')):
    if not folder.is_dir():
      continue
    label = folder.name[5:]
    policy = json.loads((out / f'{label}.json').read_text())
    s = json.loads((folder / 'run_summary.json').read_text())
    assert (s['event_count'], s['i_count'], s['metric_rows']) == (30, 1300, 10400)
    with (folder / 'errors.csv').open() as f:
      rr = [r for r in csv.DictReader(f) if r['comparison'] == 'candidate_vs_fp64']
    assert len(rr) == 5200
    total_skip = 0
    for (_, _, d, _), z in data.items():
      tab = policy['masks'][d]
      assert tab['i'] == z['i'].tolist()
      idx = np.array(tab['skip'])
      ii, hh = np.indices(idx.shape)
      drop = idx >= 0
      total_skip += int(drop.sum())
      actual = z['k_drop'][ii, hh, np.maximum(idx, 0)]
      base = z['full_metrics']
      expected = np.where(drop[..., None], actual[..., 4:6], base)
      measured = {
        (int(r['i']), int(r['head'])): [float(r['relative_l2']), float(r['max_abs'])]
        for r in rr
        if r['input'] == 'beta' and r['direction'] == d
      }
      official = np.array([[measured[i, h] for h in range(4)] for i in z['i']])
      lim = limits('beta', d)
      occ = np.unique(z['real'] // 64)
      peak = z['k_drop'][:, :, occ, 1]
      largest = peak.max(axis=-1)
      unique = (peak == largest[..., None]).sum(axis=-1) == 1
      gate_risk = ((z['k_drop'][:, :, occ, 4:6] > lim) & (base[:, :, None, :] <= lim)).any(axis=-1)
      wrong_side = (expected > lim) != (official > lim)
      # Both controls preserve the exact number of skips per head/direction.
      # Outer-i rotation also preserves the histogram of physical tile IDs.
      for control, shifts in [('tile', len(occ)), ('outer_i', len(idx))]:
        trial = []
        for shift in range(1, shifts):
          if control == 'tile':
            ii_shift = np.where(drop, (idx + shift) % len(occ), -1)
          else:
            ii_shift = np.roll(idx, shift, axis=0)
          omitted = ii_shift >= 0
          at = z['k_drop'][ii, hh, np.maximum(ii_shift, 0)]
          new = (at[..., 4:6] > lim) & (base <= lim) & omitted[..., None]
          trial.append([int(new.sum()), int((omitted & unique & (at[..., 1] == largest)).sum())])
        trial = np.array(trial)
        controls.append(
          dict(
            policy=label,
            direction=d,
            control=control,
            shifts=len(trial),
            skips=int(drop.sum()),
            mean_new_metrics=trial[:, 0].mean(),
            min_new_metrics=trial[:, 0].min(),
            max_new_metrics=trial[:, 0].max(),
            mean_missed_top=trial[:, 1].mean(),
          )
        )

      for h in range(idx.shape[1]):
        off = official[:, h] > lim
        results.append(
          dict(
            policy=label,
            direction=d,
            head=h,
            rows=len(idx),
            skip=int(drop[:, h].sum()),
            unique_high_risk=int(unique[:, h].sum()),
            missed_high_risk=int(
              (drop[:, h] & unique[:, h] & (actual[:, h, 1] == largest[:, h])).sum()
            ),
            gate_risk_tiles=int(gate_risk[:, h].sum()),
            missed_gate_risk=int(
              (drop[:, h] & gate_risk[np.arange(len(idx)), h, np.maximum(idx[:, h], 0)]).sum()
            ),
            official_l2=int(off[:, 0].sum()),
            official_abs=int(off[:, 1].sum()),
            before_cast_within=int((off & (actual[:, h, 6:8] <= lim) & drop[:, h, None]).sum()),
            gate_disagreements=int(wrong_side[:, h].sum()),
            max_metric_delta=float(np.max(abs(expected[:, h] - official[:, h]))),
          )
        )
    active = [r for r in rr if r['mask_group'] == 'has_keys']
    frozen.append(
      dict(
        policy=label,
        scope=s['accuracy_gate']['scope'],
        events=30,
        outer_i=1300,
        metric_rows=10400,
        violations=s['accuracy_gate']['violation_count'],
        active_count=len(active),
        relative_p95=np.percentile([float(r['relative_l2']) for r in active], 95),
        max_abs=max(float(r['max_abs']) for r in active),
        beta_skipped=total_skip,
        beta_saved_dots=4 * total_skip,
        executed_dots=455328 - 62400 - 4 * total_skip,
        full_saved_fraction=(62400 + 4 * total_skip) / 455328,
      )
    )
  save_csv(out / 'frozen.csv', frozen)
  save_csv(out / 'target-audit.csv', results)
  save_csv(out / 'matched-controls.csv', controls)


def matched_proxy_ablation(out):
  """Apply two prior rankings with identical row eligibility on the final audit."""
  if not (out / 'proxy-prior-full').is_dir():
    return
  from recycle_proxy_policy import attach

  prior = attach(snapshots(out / 'prior-full'), out / 'proxy-prior-full')
  targets = snapshots(out / 'target-audit')
  policy = json.loads((out / 'mass.json').read_text())
  rows = []
  for (name, block, direction, r), earlier in prior.items():
    later = targets[name, block, direction, 10]
    eligible = np.asarray(policy['masks'][direction]['skip']) >= 0
    for channel, label in enumerate(('mass-v-o', 'mass')):
      idx = np.nanargmin(earlier['proxy'][..., channel], axis=-1)
      ii, hh = np.indices(idx.shape)
      drop = later['k_drop'][ii, hh, idx]
      for mask, use in [('all', np.ones_like(eligible)), ('mass-p75', eligible)]:
        after = np.where(use[..., None], drop[..., 4:6], later['full_metrics'])
        excess = after > limits(name, direction)
        rows.append(
          dict(
            score=label,
            row_mask=mask,
            direction=direction,
            skipped=int(use.sum()),
            l2=int(excess[..., 0].sum()),
            max_abs=int(excess[..., 1].sum()),
          )
        )
  save_csv(out / 'matched-proxies.csv', rows)


def manifest(out):
  rows = []
  for folder in ('short', 'beta', 'prior-full', 'target-audit'):
    for path in sorted((out / folder).glob('*.npz')):
      with np.load(path) as z:
        b, r = int(z['block']), int(z['recycle'])
        if folder == 'short':
          role = 'stability; earlier r0/r5 head transfer source when matched'
        elif folder == 'prior-full':
          role = 'frozen mask source'
        elif folder == 'target-audit':
          role = 'post-freeze counterfactual audit only'
        elif b == 16:
          role = 'stability/forward check only'
        elif r == 0:
          role = 'development predictor / threshold calibration'
        elif r == 5:
          role = 'development outcome; later predictor'
        else:
          role = 'forward validation; mass/sampled abstention selection'
        rows.append(
          dict(
            role=role,
            collection=folder,
            source=str(z['source']),
            sha256=str(z['sha256']),
            block=b,
            recycle=r,
            direction=str(z['direction']),
            indices=' '.join(map(str, z['i'])),
          )
        )
  save_csv(out / 'captures.csv', rows)


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('out', type=Path)
  a = p.parse_args()
  rank_summary(a.out)
  query_screen(a.out)
  manifest(a.out)
  audit(a.out)
  matched_proxy_ablation(a.out)
