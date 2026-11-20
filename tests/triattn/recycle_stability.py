"""Same-block rank stability and exact nonzero circular-shift controls."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from recycle_policy import snapshots, save_csv


def compare(earlier, later, radius, fraction):
  """Forward retrieval of later hotspots. Rows have an aligned contiguous axis."""
  n = earlier.shape[-1]
  if n < 2:
    return None
  a, b = (x.reshape(-1, n) for x in (earlier, later))
  u, v = (rankdata(x, axis=-1) for x in (a, b))
  u -= u.mean(axis=1, keepdims=True)
  v -= v.mean(axis=1, keepdims=True)
  denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
  valid = denom > 0
  rho = ((u[valid] * v[valid]).sum(axis=1) / denom[valid]).mean() if valid.any() else None
  m = max(1, int(np.ceil(n * fraction)))
  hot, target = (np.argsort(-x, axis=1, kind='stable')[:, :m] for x in (a, b))

  # Remove ambiguous choices at the top-k boundary, not just flat rows.
  def unambiguous(x):
    ordered = np.sort(x, axis=1)
    return ordered[:, -m] > ordered[:, -m - 1]

  ok = unambiguous(a) & unambiguous(b)
  out = dict(
    rank_rows=int(valid.sum()), rho=rho, hot_rows=int(ok.sum()), axis_length=n, hot_count=m
  )
  if not ok.any():
    return out | dict.fromkeys(
      ['recall', 'shift_recall', 'near', 'shift_near', 'distance', 'shift_distance']
    )
  hot, target = hot[ok], target[ok]
  d = np.abs(target[:, :, None] - hot[:, None, :]).min(axis=-1)
  recall, near, dist = (d == 0).mean(), (d <= radius).mean(), d.mean()
  # Enumerate the distribution algebraically: for any later position, a window
  # of width w avoids all shifted early hotspots in sum(max(gap-w,0)) shifts.
  # Linear distance clips the window at the ends, while the control wraps.
  s = np.sort(hot, axis=1)
  gaps = np.diff(np.concatenate((s, s[:, :1] + n), axis=1), axis=1)
  # One table per row. A histogram yields every window width in O(n) per row.
  hist = np.zeros((len(hot), n + 1), int)
  np.add.at(hist, (np.arange(len(hot))[:, None], gaps), 1)
  larger = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1] - hist
  misses = np.maximum(
    0, n - np.cumsum(np.column_stack((np.zeros(len(hot), int), larger[:, :-1])), axis=1)
  )

  def probability(r):
    width = np.minimum(n - 1, target + r) - np.maximum(0, target - r) + 1
    return misses[np.arange(len(hot))[:, None], width] / n

  mean_near = 1 - probability(radius).mean()
  # Maximum possible linear nearest-neighbor distance is bounded by largest gap.
  # Sum over target positions using prefix sums of miss probabilities. Before
  # the closest boundary w=2r+1, then w=r+1+min(t,n-1-t).
  edge = np.minimum(target, n - 1 - target)
  odd = np.cumsum(misses[:, 1::2], axis=1)
  pref = np.cumsum(misses, axis=1)
  row = np.arange(len(hot))[:, None]
  large = np.minimum(n, 2 * edge + 1)
  mean_dist = ((odd[row, edge] + pref[:, -1, None] - pref[row, large]) / n).mean()
  return out | dict(
    recall=recall,
    shift_recall=(m - recall) / (n - 1),
    near=near,
    shift_near=(n * mean_near - near) / (n - 1),
    distance=dist,
    shift_distance=(n * mean_dist - dist) / (n - 1),
  )


def analyze(dataset, folder, additional=None):
  data = snapshots(folder)
  if additional is not None:
    data.update(snapshots(additional))
  groups = sorted({(b, d) for name, b, d, r in data})
  rows = []
  for block, direct in groups:
    rec = sorted(r for name, b, d, r in data if (b, d) == (block, direct))
    for early, late in combinations(rec, 2):
      pair = [data[dataset, block, direct, r] for r in (early, late)]
      first, second = pair
      if not np.array_equal(first['real'], second['real']) or not np.array_equal(
        first['i'], second['i']
      ):
        raise ValueError('Unaligned snapshots')
      for trim in (False, True):
        real = first['real']
        query_real = real[real // 128 != real[-1] // 128] if trim else real
        for field in (
          'q_mse',
          'k_mse',
          'q_impact',
          'k_impact',
          'q_post',
          'k_post',
          'q_peak',
          'k_peak',
          'q_mse_to_peak',
          'k_mse_to_peak',
          'q_token_to_peak',
          'token_error',
          'token_no_q',
        ):
          side = field[0]
          token = field.startswith('token')
          if token:
            pos = query_real
          else:
            width = 128 if side == 'q' else 64
            pos = np.unique(real // width)
            if trim:
              pos = pos[:-1]
          if not len(pos):
            continue
          if field.endswith('_to_peak'):
            y = second[side + '_drop'][:, :, :, 1][:, :, pos]
            if field == 'q_token_to_peak':
              x = np.stack(
                [first['token_no_q'][:, :, real[real // 128 == j]].max(axis=-1) for j in pos],
                axis=-1,
              )
            else:
              x = first[side + '_mse'][:, :, pos]
          elif field.endswith(('_impact', '_post', '_peak')):
            key = side + '_drop'
            metric = {'impact': 0, 'peak': 1, 'post': 2}[field.split('_')[1]]
            x, y = [z[key][:, :, :, metric][:, :, pos] for z in pair]
          else:
            x, y = [z[field][:, :, pos] for z in pair]
          for h in range(x.shape[1]):
            for axis in ('position',) if token else ('position', 'outer_i'):
              a, b = x[:, h], y[:, h]
              radius = 4 if token else 0
              if axis == 'outer_i':
                a, b = a.T, b.T
                radius = 0
              stats = compare(a, b, radius, 0.05 if token else 0.2)
              if stats is not None:
                rows.append(
                  dict(
                    dataset=dataset,
                    direction=direct,
                    head=h,
                    block=block,
                    early=early,
                    late=late,
                    gap=late - early,
                    exclude_last=trim,
                    field=field,
                    axis=axis,
                    radius=radius,
                    **stats,
                  )
                )
  return rows


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('results', type=Path)
  a = p.parse_args()
  rows = analyze('beta', a.results / 'beta') + analyze('37aa_2JO9', a.results / 'short')
  save_csv(a.results / 'stability.csv', rows)
  if (a.results / 'target-audit').is_dir():
    save_csv(
      a.results / 'stability-b16.csv',
      analyze('beta', a.results / 'prior-full', a.results / 'target-audit'),
    )
