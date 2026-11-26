#!/usr/bin/env python3
"""Command-line replay and ablation entry points for the four triattn studies."""

import argparse
import csv
from dataclasses import asdict
import gzip
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import verify
from mod.triattn import coarse_qk_gate
from mod.triattn import centered_pv


def replay_args(parser):
  scope = parser.add_mutually_exclusive_group(required=True)
  scope.add_argument('--all', action='store_true')
  scope.add_argument('--input', choices=tuple(verify.RUNS))
  parser.add_argument('--direction', choices=tuple(verify.DIRECTIONS))
  parser.add_argument('--i', type=int)
  parser.add_argument('--capture-root', type=Path)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--visualize', action='store_true')


def run_gate(args, kernel):
  command = ['--triangle_attention_kernel', kernel, '--output-dir', str(args.output_dir)]
  if args.all:
    command.append('--all')
  for option in ('input', 'direction', 'i', 'capture_root'):
    value = getattr(args, option)
    if value is not None:
      command += ['--' + option.replace('_', '-'), str(value)]
  if args.visualize:
    command.append('--visualize')
  return verify.main(command)


def save_configuration(output_dir, config):
  if output_dir.is_dir():
    (output_dir / 'configuration.json').write_text(
        json.dumps(asdict(config), indent=2) + '\n', encoding='utf-8',
    )


def pv_replay(args):
  config = centered_pv.Config(args.center, args.quantize_p, args.quantize_v,
                              args.accumulator, args.qk)
  os.environ[centered_pv.CONFIG_ENV] = json.dumps(asdict(config))
  result = run_gate(args, 'mod.triattn.centered_pv:attention')
  save_configuration(args.output_dir, config)
  return result


def coarse_replay(args):
  if args.profile:
    profile = json.loads(args.profile.read_text())
    case = profile['cells'][args.cell]
    config = coarse_qk_gate.Config(**case['config'])
  else:
    case = None
    config = coarse_qk_gate.Config(args.mode, args.order, args.q_threshold, args.k_threshold)
  os.environ[coarse_qk_gate.CONFIG_ENV] = json.dumps(asdict(config))
  result = run_gate(args, 'mod.triattn.coarse_qk_gate:attention')
  save_configuration(args.output_dir, config)
  if case and args.output_dir.is_dir():
    (args.output_dir / 'tile_census.json').write_text(json.dumps(case, indent=2) + '\n')
  return result


def pv_identity():
  generator = np.random.default_rng(43)
  keep = np.array([True, False, True, True, False, True])
  values = generator.normal(size=(len(keep), 4))
  logits = generator.normal(size=(3, len(keep)))
  p = np.exp(logits[:, keep] - logits[:, keep].max(axis=1, keepdims=True))
  p /= p.sum(axis=1, keepdims=True)
  error = {}
  for name, v in [('partial-mask', values), ('constant-v', np.broadcast_to(values[0], values.shape))]:
    valid = v[keep]
    center = valid.mean(axis=0)
    centered = p @ (valid - center) + center
    expected = p @ valid
    np.testing.assert_allclose(centered, expected, rtol=0, atol=1e-14)
    error[name] = float(np.abs(centered - expected).max())
  return error


def matrix_summary(root, labels):
  rows = []
  for label in labels:
    directory = root / label
    status_path = root / f'{label}.exit'
    report_path = directory / 'run_summary.json'
    if not status_path.exists():
      continue
    row = dict(cell=label, exit_code=int(status_path.read_text()))
    if report_path.exists():
      report = json.loads(report_path.read_text())
      gate = report['accuracy_gate']
      row['gate_status'] = gate['status']
      with (directory / 'errors.csv').open(newline='') as source:
        metrics = [r for r in csv.DictReader(source) if r['comparison'] == verify.CANDIDATE]
      row['candidate_records'] = len(metrics)
      row['all_masked_records'] = sum(r['mask_group'] == 'all_masked' for r in metrics)
      has_keys = [float(r['relative_l2']) for r in metrics
                  if r['mask_group'] == 'has_keys' and r['relative_l2']]
      if has_keys:
        row['p95_valid_relative_l2'] = float(np.percentile(has_keys, 95))
        row['worst_valid_relative_l2'] = max(has_keys)
      groups = gate.get('groups', [])
      row['failure_type'] = (
          '' if gate.get('passed') else 'numeric' if groups else 'integrity_or_execution'
      )
      row['failed_unique_records'] = len({
          (v['row']['source_event'], v['row']['i'], v['row']['head'])
          for group in groups for v in group['violations']
      }) if groups else None
    else:
      row['gate_status'] = 'execution_error'
      row['failure_type'] = 'execution'
    rows.append(row)
  if rows:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / 'comparison.csv.tmp').open('w', newline='') as handle:
      writer = csv.DictWriter(handle, fields)
      writer.writeheader()
      writer.writerows(rows)
    (root / 'comparison.csv.tmp').replace(root / 'comparison.csv')


def run_matrix(args, cases):
  root = args.output_dir.resolve()
  root.mkdir(parents=True, exist_ok=True)
  labels = list(cases)
  for label, arguments in cases.items():
    output = root / label
    status = root / f'{label}.exit'
    if status.exists():
      continue
    command = [
        sys.executable, '-B', '-u', str(Path(__file__).resolve()), *arguments,
        '--all', '--output-dir', str(output),
    ]
    if args.visualize:
      command.append('--visualize')
    if args.capture_root:
      command += ['--capture-root', str(args.capture_root)]
    print(f'Running {label}', flush=True)
    with (root / f'{label}.log').open('x') as log:
      result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    status.write_text(f'{result.returncode}\n')
    if len(labels) > 1:
      matrix_summary(root, labels)
  matrix_summary(root, labels)
  return 0


def pv_matrix(args):
  root = args.output_dir.resolve()
  root.mkdir(parents=True, exist_ok=True)
  (root / 'identity.json').write_text(json.dumps(pv_identity(), indent=2) + '\n')
  cases = {}
  for accumulator, (center, p, v) in product(('fp16', 'fp32'), product((False, True), repeat=3)):
    label = f'{accumulator}-c{int(center)}-p{int(p)}-v{int(v)}'
    options = [flag for enabled, flag in (
        (center, '--center'), (p, '--quantize-p'), (v, '--quantize-v'),
    ) if enabled]
    cases[label] = ['pv-replay', '--accumulator', accumulator, *options]
  return run_matrix(args, cases)


def coarse_matrix(args):
  profile = args.profile.resolve()
  cells = json.loads(profile.read_text())['cells']
  labels = args.cells or list(cells)
  if extra := set(labels) - cells.keys():
    raise ValueError(f'Unknown cells: {sorted(extra)}')
  return run_matrix(args, {label: ['coarse-replay', '--profile', str(profile), '--cell', label]
                           for label in labels})


def matrix_options(parser):
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--capture-root', type=Path)
  parser.add_argument('--visualize', action='store_true')


POSITION_KEY = ('input', 'direction', 'source_event', 'i', 'head')


def candidate_rows(folder):
  report = json.loads((folder / 'run_summary.json').read_text())
  if not (report['inputs_unchanged'] and report['event_count'] == 30 and report['i_count'] == 1300
          and report['metric_rows'] == 10400 and not report['failures']):
    raise ValueError(f'Incomplete or changed frozen captures in {folder}')
  with (folder / 'errors.csv').open(newline='') as handle:
    rows = {}
    seen = set()
    for row in csv.DictReader(handle):
      key = tuple(row[x] for x in POSITION_KEY)
      unique = (*key, row['comparison'])
      if unique in seen:
        raise ValueError(f'Duplicate frozen comparison {unique} in {folder}')
      seen.add(unique)
      if row['comparison'] == verify.CANDIDATE:
        rows[key] = row
  if len(rows) != 5200 or sum(r['mask_group'] == 'all_masked' for r in rows.values()) != 1408:
    raise ValueError(f'Incorrect mask partition in {folder}')
  return rows, report['source_hashes_before']


def paired_positions(args):
  cells = [path.stem for path in sorted(args.matrix.glob('*.exit'))
           if (args.matrix / path.stem / 'run_summary.json').is_file()]
  if not cells:
    raise ValueError(f'No completed cells in {args.matrix}')
  metrics = ('relative_l2', 'max_abs')
  columns = ['cell', 'control', *POSITION_KEY, 'mask_group', 'worst_query', 'worst_channel']
  for metric in metrics:
    columns += [f'candidate_{metric}', f'control_{metric}', f'delta_{metric}']
  cache = {}
  with gzip.open(args.output, 'wt', newline='') as handle:
    writer = csv.DictWriter(handle, columns)
    writer.writeheader()
    for cell in cells:
      if args.pv_center:
        if '-c1-' not in cell:
          continue
        control = args.matrix / cell.replace('-c1-', '-c0-')
      else:
        control = args.reference
      if control not in cache:
        cache[control] = candidate_rows(control)
      reference, hashes = cache[control]
      candidate, observed = candidate_rows(args.matrix / cell)
      if hashes != observed or candidate.keys() != reference.keys():
        raise ValueError(f'Unpaired inputs for {cell} and {control}')
      for position, row in candidate.items():
        prev = reference[position]
        result = dict(cell=cell, control=control.name, **dict(zip(POSITION_KEY, position)))
        for field in ('mask_group', 'worst_query', 'worst_channel'):
          result[field] = row[field]
        for metric in metrics:
          a, b = row[metric], prev[metric]
          result.update({f'candidate_{metric}': a, f'control_{metric}': b,
                         f'delta_{metric}': float(a) - float(b) if a and b else None})
        writer.writerow(result)
  return 0


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest='command', required=True)
  pv = commands.add_parser('pv-replay', help='replay one PV ablation')
  replay_args(pv)
  pv.add_argument('--center', action='store_true')
  pv.add_argument('--quantize-p', action='store_true')
  pv.add_argument('--quantize-v', action='store_true')
  pv.add_argument('--accumulator', choices=('fp16', 'fp32'), default='fp16')
  pv.add_argument('--qk', choices=('fp32', 'int8-first-order'), default='fp32')
  pv.set_defaults(action=pv_replay)
  matrix = commands.add_parser('pv-matrix', help='run all 16 frozen PV cells')
  matrix_options(matrix)
  matrix.set_defaults(action=pv_matrix)
  coarse = commands.add_parser('coarse-replay', help='replay an online QK compensation gate')
  replay_args(coarse)
  coarse.add_argument('--profile', type=Path)
  coarse.add_argument('--cell')
  coarse.add_argument('--mode', choices=('full', 'mse', 'mass', 'risk', 'oracle'), default='full')
  coarse.add_argument('--order', choices=('natural', 'bias'), default='natural')
  coarse.add_argument('--q-threshold', type=float)
  coarse.add_argument('--k-threshold', type=float)
  coarse.set_defaults(action=coarse_replay)
  sweep = commands.add_parser('coarse-matrix', help='run frozen cells with the locked profile')
  matrix_options(sweep)
  sweep.add_argument('--profile', type=Path, required=True)
  sweep.add_argument('--cells', nargs='+')
  sweep.set_defaults(action=coarse_matrix)
  paired = commands.add_parser('paired-positions', help='compare per-position gate errors with paired controls')
  paired.add_argument('--matrix', type=Path, required=True)
  control = paired.add_mutually_exclusive_group(required=True)
  control.add_argument('--reference', type=Path)
  control.add_argument('--pv-center', action='store_true', help='pair each centered PV cell with its uncentered cell')
  paired.add_argument('--output', type=Path, required=True)
  paired.set_defaults(action=paired_positions)
  import four_triattn_bias
  import four_triattn_online
  import four_triattn_pv_diagnostics
  import four_triattn_rank
  four_triattn_bias.register(commands)
  four_triattn_online.register(commands)
  four_triattn_pv_diagnostics.register(commands)
  four_triattn_rank.register(commands)
  args = parser.parse_args()
  if args.command == 'coarse-replay' and bool(args.profile) != bool(args.cell):
    coarse.error('--profile and --cell must be set together')
  return args.action(args)


if __name__ == '__main__':
  raise SystemExit(main())
