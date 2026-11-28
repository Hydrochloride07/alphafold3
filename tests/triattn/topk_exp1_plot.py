#!/usr/bin/env python3
"""Plot experiment-1 curves from the CSV outputs (analysis venv or AF3 venv)."""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', 'alphafold3/tmp/topk-exp1/mplcache')

import matplotlib
matplotlib.use('Agg', force=True)
import matplotlib.pyplot as plt  # noqa: E402


def _float(text):
  return None if text in ('', None) else float(text)


def load(path, fields):
  if not Path(path).exists():
    return []
  with Path(path).open(newline='') as handle:
    return [
        {key: (float(row[key]) if row[key] not in ('', None) else None)
         for key in fields}
        | {key: row[key] for key in row if key not in fields}
        for row in csv.DictReader(handle)
    ]


def plot_all(output):
  output = Path(output)
  rows = load(output / 'row_overlap.csv', ('k', 'jaccard', 'recall', 'precision'))

  # 1) Jaccard / recall vs K for the main epsilon, one line per comparison.
  series = defaultdict(list)
  for row in rows:
    if _float(row['epsilon']) != 0.5:
      continue
    key = (row['input'], row['direction'], row['transfer'], int(row['from_b']),
           int(row['from_r']), int(row['to_b']), int(row['to_r']))
    series[key].append(row)
  fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
  for metric, ax in zip(('jaccard', 'recall', 'precision'), axes):
    for key, items in sorted(series.items()):
      items = sorted(items, key=lambda r: int(r['k']))
      xs = [int(r['k']) for r in items]
      ys = [_float(r[metric]) for r in items]
      label = (f"{key[0]}/{key[1]} b{key[3]}r{key[4]}->b{key[5]}r{key[6]}")
      ax.plot(xs, ys, marker='o', label=label)
    ax.set_xscale('log', base=2)
    ax.set_xlabel('K (top-k keys)')
    ax.set_ylabel(metric)
    ax.set_title(f'{metric} vs K (eps>0.5)')
    ax.grid(True, alpha=0.3)
  axes[0].legend(fontsize=6, loc='best')
  fig.suptitle('Experiment 1: bad-row identity transfer (eps > 0.5)')
  fig.savefig(output / 'identity_vs_k.png', dpi=150)
  plt.close(fig)

  # 2) Main vs sensitive threshold, grouped bars per comparison.
  fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
  labels, main_vals, sens_vals = [], [], []
  seen = {}
  for row in rows:
    key = (row['input'], row['direction'], row['transfer'], int(row['from_b']),
           int(row['from_r']), int(row['to_b']), int(row['to_r']), int(row['k']))
    seen.setdefault(key, {})[_float(row['epsilon'])] = _float(row['jaccard'])
  for key in sorted(seen, key=lambda k: (k[0], k[1], k[3], k[4], k[7])):
    labels.append(f'{key[0][:4]}/{key[1][:3]} b{key[3]}r{key[4]}\nK{key[7]}')
    main_vals.append(seen[key].get(0.5) or 0.0)
    sens_vals.append(seen[key].get(0.1) or 0.0)
  xs = range(len(labels))
  ax.bar([x - 0.2 for x in xs], main_vals, width=0.4, label='eps>0.5 (main)')
  ax.bar([x + 0.2 for x in xs], sens_vals, width=0.4, label='eps>0.1 (sens)')
  ax.set_xticks(list(xs))
  ax.set_xticklabels(labels, rotation=90, fontsize=5)
  ax.set_ylabel('Jaccard')
  ax.set_title('Experiment 1: threshold identity, main vs sensitivity')
  ax.legend()
  ax.grid(True, axis='y', alpha=0.3)
  fig.savefig(output / 'threshold_sensitivity.png', dpi=150)
  plt.close(fig)

  # 3) Permutation control: observed vs null for main Ks.
  perm = load(output / 'permutation.csv',
              ('k', 'jaccard', 'null_jaccard_median', 'null_jaccard_low',
               'null_jaccard_high', 'p_value_jaccard', 'epsilon'))
  fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
  xs, obs, low, high, canvas = [], [], [], [], []
  for row in perm:
    if _float(row['epsilon']) != 0.5 or row['stratum'] != 'per_head':
      continue
    xs.append(len(xs))
    obs.append(_float(row['jaccard']) or 0.0)
    low.append(_float(row['null_jaccard_low']) or 0.0)
    high.append(_float(row['null_jaccard_high']) or 0.0)
    canvas.append(f"{row['input'][:4]}/{row['direction'][:3]} "
                  f"b{row['from_b']}r{row['from_r']}\nK{row['k']}")
  ax.errorbar(range(len(xs)), obs,
              yerr=[[max(0.0, o - l) for o, l in zip(obs, low)],
                    [max(0.0, h - o) for o, h in zip(obs, high)]],
              fmt='o', capsize=3, label='observed (95% perm. interval)')
  ax.set_xticks(range(len(xs)))
  ax.set_xticklabels(canvas, rotation=90, fontsize=5)
  ax.set_ylabel('Jaccard')
  ax.set_title('Experiment 1: observed overlap vs frequency-matched permutation '
               'control (eps>0.5, per-head)')
  ax.grid(True, axis='y', alpha=0.3)
  fig.savefig(output / 'permutation_control.png', dpi=150)
  plt.close(fig)

  # 4) Worst ceil(1%) overlap and Spearman summary.
  worst = load(output / 'worst_fraction_overlap.csv', ('k', 'jaccard'))
  spear = load(output / 'spearman.csv', ('k', 'rho'))
  fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
  agg = defaultdict(list)
  for row in worst:
    agg[int(row['k'])].append(_float(row['jaccard']) or 0.0)
  ks = sorted(agg)
  axes[0].errorbar(ks, [sum(agg[k]) / len(agg[k]) for k in ks],
                   yerr=[_std(agg[k]) for k in ks], fmt='o-', capsize=3)
  axes[0].set_xscale('log', base=2)
  axes[0].set_xlabel('K')
  axes[0].set_ylabel('worst-1% Jaccard (mean +/- sd over comparisons)')
  axes[0].set_title('Worst ceil(1%) row overlap')
  axes[0].grid(True, alpha=0.3)
  agg2 = defaultdict(list)
  for row in spear:
    if row['rho'] is not None and row['stratum'] == 'all':
      agg2[int(row['k'])].append(_float(row['rho']))
  ks2 = sorted(agg2)
  axes[1].errorbar(ks2, [sum(agg2[k]) / len(agg2[k]) for k in ks2],
                   yerr=[_std(agg2[k]) for k in ks2], fmt='s-', capsize=3,
                   color='tab:red')
  axes[1].set_xscale('log', base=2)
  axes[1].set_xlabel('K')
  axes[1].set_ylabel('Spearman rho(eps_source, eps_target), pooled')
  axes[1].set_title('Ranking transfer (continuous eps)')
  axes[1].grid(True, alpha=0.3)
  fig.savefig(output / 'worst_and_spearman.png', dpi=150)
  plt.close(fig)
  return [
      output / 'identity_vs_k.png', output / 'threshold_sensitivity.png',
      output / 'permutation_control.png', output / 'worst_and_spearman.png',
  ]


def _std(values):
  if len(values) < 2:
    return 0.0
  mean = sum(values) / len(values)
  return (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5


if __name__ == '__main__':
  target = Path(sys.argv[1])
  for path in plot_all(target):
    print(path)
