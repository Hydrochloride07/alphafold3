"""Summarize replay CSVs and render the sparse-attention experiment figures."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SHAPES = ((128, 64), (32, 64), (128, 32))
INPUTS = ('37aa_2JO9', 'theta', 'beta', 'demo')
STYLES = {
  'oracle': 'Current, mass bound',
  'oracle_budget': 'Current, history budget',
  'history': 'History',
  'shift_matched': 'Shift along i, history budget',
  'random': 'Random',
  'distance': 'Same-chain distance',
}


def csv_rows(path):
  with path.open(newline='') as handle:
    return list(csv.DictReader(handle))


def write_csv(path, rows):
  with path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)


def number(row, key):
  return float(row[key]) if row[key] else np.nan


def summarize(rows, split):
  keys = ('input', 'block', 'prior', 'target', 'gap', 'q_tile', 'k_tile', 'epsilon', 'strategy')
  if split:
    keys = (*keys, 'direction')
  group = defaultdict(list)
  for row in rows:
    group[tuple(row[k] for k in keys)].append(row)
  result = []
  for key, records in sorted(group.items()):
    fields = dict(zip(keys, key, strict=True))
    skipped = sum(int(r['skipped']) for r in records)
    effective = sum(int(r['valid_tiles']) for r in records)
    dense = sum(int(r['executed_dense']) for r in records)
    valid_work = sum(int(r['dense_valid_pairs']) for r in records)
    saved_work = sum(int(r['saved_valid_pairs']) for r in records)
    bf16 = [int(r['bf16_violations']) for r in records if r['bf16_violations']]
    historical_by_head = {
      (r['direction'], r['i'], r['head']): int(r['skipped'])
      for r in group.get((*key[:8], 'history', *key[9:]), ())
    }
    budget_deltas = (
      [
        abs(int(r['skipped']) - historical_by_head[r['direction'], r['i'], r['head']])
        for r in records
      ]
      if historical_by_head
      else []
    )
    combined = {
      'records': len(records),
      'skipped': skipped,
      'effective_tiles': effective,
      'dense_executed_tiles': dense,
      'effective_skip_fraction': skipped / effective,
      'executed_skip_fraction': skipped / dense,
      'saved_valid_pairs': saved_work,
      'valid_pairs': valid_work,
      'saved_valid_pair_fraction': saved_work / valid_work,
      'bf16_failed_records': sum(v > 0 for v in bf16) if bf16 else '',
      'bf16_violations': sum(bf16) if bf16 else '',
      'mean_abs_head_budget_delta': float(np.mean(budget_deltas)) if budget_deltas else '',
      'q_tile_budget_mismatches': (
        sum(int(r['q_tile_budget_mismatches']) for r in records)
        if 'q_tile_budget_mismatches' in records[0]
        else ''
      ),
      'max_abs_q_tile_budget_delta': (
        max(int(r['max_abs_q_tile_budget_delta']) for r in records)
        if 'max_abs_q_tile_budget_delta' in records[0]
        else ''
      ),
      'drift_rows': sum(int(r['mask_drift_rows']) for r in records),
      'shifted_self': sum(int(r['shifted_self_q_tiles']) for r in records),
      'same_chain_mass_lost': sum(number(r, 'same_chain_mass_lost') for r in records),
      'cross_chain_mass_lost': sum(number(r, 'cross_chain_mass_lost') for r in records),
    }
    for metric in ('floating_l2', 'floating_max_abs', 'bf16_l2', 'bf16_max_abs'):
      a = [number(r, metric) for r in records]
      if np.isfinite(a).any():
        combined.update(
          {
            metric + '_mean': float(np.nanmean(a)),
            metric + '_p95': float(np.nanpercentile(a, 95)),
            metric + '_worst': float(np.nanmax(a)),
          }
        )
      else:
        combined.update({metric + '_mean': '', metric + '_p95': '', metric + '_worst': ''})
    result.append(dict(**fields, **combined))
  return result


def matched_budget(rows):
  group = defaultdict(dict)
  for row in rows:
    key = tuple(
      row[k]
      for k in (
        'input',
        'block',
        'prior',
        'target',
        'gap',
        'direction',
        'q_tile',
        'k_tile',
        'epsilon',
      )
    )
    group[key][row['strategy']] = row
  matched = []
  keys = ('input', 'block', 'prior', 'target', 'gap', 'direction', 'q_tile', 'k_tile', 'epsilon')
  for identity, runs in sorted(group.items()):
    if 'history' not in runs:
      continue
    historical = runs['history']
    for method, row in runs.items():
      if method == 'oracle':
        continue
      fields = dict(zip(keys, identity, strict=True))
      matched.append(
        dict(
          **fields,
          strategy=method,
          historical_budget=historical['skipped'],
          actual_budget=row['skipped'],
          signed_budget_delta=row['skipped'] - historical['skipped'],
          mean_abs_head_budget_delta=row.get('mean_abs_head_budget_delta', ''),
          q_tile_budget_mismatches=row.get('q_tile_budget_mismatches', ''),
          max_abs_q_tile_budget_delta=row.get('max_abs_q_tile_budget_delta', ''),
          effective_tiles=row['effective_tiles'],
          evaluated_i_heads=row['records'],
          floating_l2_p95=row['floating_l2_p95'],
          floating_l2_worst=row['floating_l2_worst'],
          floating_max_abs_worst=row['floating_max_abs_worst'],
          bf16_failed_records=row['bf16_failed_records'],
          bf16_violations=row['bf16_violations'],
          shifted_self_q_tiles=row['shifted_self'],
          history_rows_crossing_epsilon=row['drift_rows'],
        )
      )
  return matched


def work_summary(rows):
  group = defaultdict(list)
  cols = ('input', 'block', 'direction', 'target', 'q_tile', 'k_tile', 'epsilon')
  for row in rows:
    group[tuple(row[k] for k in cols)].append(row)
  out = []
  for key, parts in sorted(group.items()):
    fields = dict(zip(cols, key, strict=True))
    sums = {
      k: sum(int(r[k]) for r in parts)
      for k in (
        'valid_pairs',
        'per_query_key_tiles',
        'shared_tiles',
        'arbitrary_keys_retained',
        'per_query_tiles_skipped',
        'shared_skipped',
        'exact_skipped',
        'dense_executed_tiles',
        'dense_tail_wasted_pairs',
        'exact_tested_q_tiles',
      )
    }
    out.append(
      dict(
        **fields,
        **sums,
        arbitrary_key_skip_fraction=1 - sums['arbitrary_keys_retained'] / sums['valid_pairs'],
        per_query_tile_skip_fraction=sums['per_query_tiles_skipped'] / sums['per_query_key_tiles'],
        shared_skip_fraction=sums['shared_skipped'] / sums['shared_tiles'],
        dense_tail_waste_fraction=sums['dense_tail_wasted_pairs']
        / (sums['dense_executed_tiles'] * int(fields['q_tile']) * int(fields['k_tile'])),
      )
    )
  return out


def save(fig, dest):
  fig.savefig(dest, dpi=165, bbox_inches='tight')
  plt.close(fig)


def sample_figure(paths, out):
  rows = len(paths)
  fig, axes = plt.subplots(rows, 2, figsize=(11, 3.9 * rows), squeeze=False, layout='constrained')
  for axs, path in zip(axes, paths, strict=True):
    title = json.loads(path.with_suffix('.json').read_text())
    with np.load(path) as archive:
      p, qs, ks = (archive[k] for k in ('p', 'query', 'keys'))
    heat = axs[0].imshow(
      np.log10(np.clip(p, 1e-8, None)),
      cmap='magma',
      aspect='auto',
      interpolation='nearest',
      extent=(ks[0] - 0.5, ks[-1] + 0.5, qs[-1] + 0.5, qs[0] - 0.5),
      vmin=-8,
      vmax=0,
    )
    fig.colorbar(heat, ax=axs[0], label=r'$\log_{10}$ probability')
    label = path.stem.split('-')[-1]
    if path.stem == 'worst-history':
      label = f"Worst history error at query {title['query']}"
      for k in title['dropped_tiles']:
        axs[0].axvspan(k * 64 - 0.5, (k + 1) * 64 - 0.5, color='cyan', alpha=0.25)
      axs[0].axhline(title['query'], color='cyan', lw=0.8)
    axs[0].set(
      title=f"{title['input']} · {label} · {title['direction']}\n"
      f"r{title['target']}/b{title['block']}, i={title['i']}, head={title['head']}",
      xlabel='Key token index (k)',
      ylabel='Query token index (j)',
    )
    ordered = np.sort(p, axis=1)[:, ::-1].cumsum(axis=1, dtype=np.float64)
    rank = np.arange(1, len(ks) + 1)
    p05, p50, p95 = np.percentile(ordered, [5, 50, 95], axis=0)
    axs[1].fill_between(rank, p05, p95, color='#73a6c6', alpha=0.4, label='Query P5–P95')
    axs[1].plot(rank, p50, color='#21618c', label='Median query')
    if path.stem == 'worst-history':
      row = np.flatnonzero(qs == title['query'])[0]
      axs[1].plot(rank, ordered[row], color='#c15522', label='Worst query')
    axs[1].axhline(0.99, color='0.5', linestyle=':', lw=0.8)
    axs[1].set(
      xscale='log',
      ylim=(0, 1.02),
      xlabel='Keys in descending probability order',
      ylabel='Cumulative probability',
    )
    axs[1].legend(loc='lower right', fontsize=8)
  save(fig, out)


def oracle_curve(rows, dest):
  fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
  for ax, name in zip(axes.flat, INPUTS, strict=True):
    for q, k in SHAPES:
      selected = [
        r for r in rows if r['input'] == name and (int(r['q_tile']), int(r['k_tile'])) == (q, k)
      ]
      selected.sort(key=lambda r: float(r['epsilon']))
      x = [100 * r['effective_skip_fraction'] for r in selected]
      y = [100 * r['floating_l2_p95'] for r in selected]
      worst = [100 * r['floating_l2_worst'] for r in selected]
      (line,) = ax.plot(x, y, marker='o', label=f'Q{q} × K{k}')
      ax.plot(x, worst, '--', color=line.get_color(), alpha=0.6)
    ax.set(
      title=name,
      xlabel='Skipped nonempty tiles with valid queries (%)',
      ylabel='Relative L2 error (%)',
    )
    ax.grid(alpha=0.2)
  axes[0, 0].legend(fontsize=8)
  fig.suptitle('Current-recycle oracle · error P95 (solid) and worst i/head (dashed)')
  save(fig, dest)


def history_curve(rows, dest):
  fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout='constrained')
  for strategy, name in STYLES.items():
    selected = sorted(
      [r for r in rows if r['strategy'] == strategy], key=lambda r: float(r['epsilon'])
    )
    x = [100 * r['effective_skip_fraction'] for r in selected]
    axes[0].plot(x, [100 * r['floating_l2_p95'] for r in selected], '-o', ms=3, label=name)
    axes[1].plot(x, [r['bf16_violations'] for r in selected], '-o', ms=3)
  axes[0].legend(fontsize=8)
  for ax, label in zip(
    axes,
    ('FP64 deletion error, relative L2 P95 (%)', 'BF16 metric violations vs. unpruned FP64'),
    strict=True,
  ):
    ax.set(xlabel='Skipped nonempty tiles with valid queries (%)', ylabel=label, yscale='symlog')
    ax.grid(alpha=0.2)
  fig.suptitle('beta b16 · r5 → r10 · Q128 × K64')
  save(fig, dest)


def scatter_figure(path, dest):
  rows = csv_rows(path)
  eps = sorted({float(r['epsilon']) for r in rows})
  fig, axes = plt.subplots(
    1,
    len(eps),
    figsize=(3.25 * len(eps), 3.2),
    layout='constrained',
    squeeze=False,
    sharex=True,
    sharey=True,
  )
  for e, ax in zip(eps, axes.flat, strict=True):
    group = [
      (float(r['prior_mass']), float(r['target_mass'])) for r in rows if float(r['epsilon']) == e
    ]
    x, y = np.asarray(group).T
    minimum = 1e-10
    ax.scatter(np.maximum(x, minimum), np.maximum(y, minimum), s=2, alpha=0.2, linewidths=0)
    ax.plot([minimum, 1.0], [minimum, 1.0], color='0.6', lw=0.7)
    ax.axhline(e, color='#c15522', ls='--', lw=0.75)
    ax.set(
      title=f'ε = {e:g}',
      xscale='log',
      yscale='log',
      xlabel='Earlier deleted mass',
      xlim=(minimum, 1.0),
      ylim=(minimum, 1.0),
    )
  axes[0, 0].set_ylabel('Target deleted mass')
  fig.suptitle('beta b16, r5 → r10 · every 32nd valid query within selected Q blocks')
  save(fig, dest)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  directory = parser.parse_args().root
  plots = directory / 'figures'
  plots.mkdir(exist_ok=True)
  maps, work, captures = [], [], []
  for name, folder in zip(INPUTS, ('37aa', 'theta', 'beta', 'demo'), strict=True):
    source = directory / f'map-{folder}'
    maps.extend(csv_rows(source / 'heads.csv'))
    captures.extend(dict(case=source.name, **row) for row in csv_rows(source / 'captures.csv'))
    work.extend(csv_rows(source / 'block-work.csv'))
    sample_figure(
      [source / f'{name}-{label}.npz' for label in ('concentrated', 'diffuse')],
      plots / f'{folder}-attention.png',
    )
  oracle_curve(summarize(maps, False), plots / 'oracle-error.png')
  write_csv(directory / 'oracle-curve.csv', summarize(maps, True))
  write_csv(directory / 'block-work.csv', work_summary(work))
  cases = ('development', 'transfer', 'final-beta', 'short-r0', 'short-r4', 'short-r9')
  all_cases = []
  for case in cases:
    source = directory / case
    rows = csv_rows(source / 'heads.csv')
    captures.extend(dict(case=case, **row) for row in csv_rows(source / 'captures.csv'))
    grouped = summarize(rows, True)
    for row in grouped:
      row['case'] = case
    all_cases.extend(grouped)
    if case == 'final-beta':
      history_curve(summarize(rows, False), plots / 'history-error.png')
      scatter_figure(source / 'history-scatter.csv', plots / 'history-mass-scatter.png')
      sample_figure([source / 'worst-history.npz'], plots / 'worst-history.png')
  write_csv(directory / 'history-curve.csv', all_cases)
  write_csv(directory / 'matched-budget.csv', matched_budget(all_cases))
  write_csv(directory / 'captures.csv', captures)


if __name__ == '__main__':
  main()
