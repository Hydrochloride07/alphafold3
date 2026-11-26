#!/usr/bin/env python3
"""Run the frozen QuaRot grid and summarize pairwise threshold transitions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import accuracy_gate


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FROZEN = HERE / 'data' / 'accuracy_baseline.json'
BASELINE_ENTRY = (
    'mod.triattn.sageattention2pp_qk_residual_ablation:attention_first_order'
)
DOTS = {'both': 3, 'k': 2, 'q': 2, 'none': 1}
EXPECTED_COVERAGE = {
    f'{name}/{direction}': count
    for name, count in (('theta', 1), ('beta', 4), ('demo', 10))
    for direction in ('starting', 'ending')
}
METRICS = accuracy_gate.METRICS


@dataclass(frozen=True)
class Arm:
  rotation: str
  compensation: str
  seed: int = 0

  @property
  def name(self):
    if self.rotation == 'baseline':
      return 'baseline'
    if self.rotation == 'identity':
      return f'identity-{self.compensation}'
    return f'hadamard-s{self.seed}-{self.compensation}'

  def command(self, output):
    if self.rotation == 'baseline':
      args = [
          str(HERE / 'verify.py'), '--triangle_attention_kernel', BASELINE_ENTRY,
      ]
    else:
      args = [
          str(HERE / 'quarot_replay.py'), '--rotation', self.rotation,
          '--rotation-seed', str(self.seed), '--compensation', self.compensation,
      ]
    return [sys.executable, '-B', *args, '--all', '--visualize', '--output-dir', str(output)]


BASELINE = Arm('baseline', 'both')
MAIN_GRID = tuple(Arm(rotation, comp) for rotation in ('identity', 'hadamard') for comp in DOTS)


def load_json(path):
  return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
  path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows, fields=None):
  with path.open('w', encoding='utf-8', newline='') as handle:
    writer = csv.DictWriter(
        handle, fieldnames=fields or tuple(rows[0]), lineterminator='\n'
    )
    writer.writeheader()
    writer.writerows(rows)


def run_arm(raw, arm):
  output = raw / arm.name
  log_path = raw / f'{arm.name}.log'
  exit_path = raw / f'{arm.name}.exit_code'
  if not exit_path.exists():
    command = arm.command(output)
    env = {
        **os.environ, 'JAX_PLATFORMS': 'cpu',
        'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
    }
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(REPO), env.get('PYTHONPATH')]))
    with log_path.open('x', encoding='utf-8') as log:
      result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=log, check=False)
    exit_path.write_text(f'{result.returncode}\n', encoding='utf-8')
  checked = load_arm(raw, arm)
  status = checked[0]['accuracy_gate']['status']
  print(f'{arm.name}: {status}, {len(checked[2])} unique threshold violations', flush=True)
  return checked


def read_rows(path):
  index = defaultdict(dict)
  with path.open(encoding='utf-8', newline='') as handle:
    for row in csv.DictReader(handle):
      for key in ('i', 'head', 'key_count', 'nonfinite_count'):
        row[key] = int(row[key])
      for key in METRICS:
        row[key] = None if row[key] == '' else float(row[key])
        if row[key] is not None and not math.isfinite(row[key]):
          raise ValueError(f'{path}: nonfinite {key}')
      key = accuracy_gate.row_key(row)
      comparison = row['comparison']
      if key in index[comparison]:
        raise ValueError(f'{path}: duplicate row {key}/{comparison}')
      index[comparison][key] = row
  return dict(index)


def group_key(row):
  return row['input'], row['direction'], row['mask_group']


def load_arm(raw, arm):
  output = raw / arm.name
  exit_code = int((raw / f'{arm.name}.exit_code').read_text(encoding='utf-8'))
  summary_path = output / 'run_summary.json'
  if exit_code not in (0, 1) or not summary_path.is_file():
    raise RuntimeError(f'{arm.name}: verifier execution failed (exit {exit_code}); see {raw}')
  summary = load_json(summary_path)
  gate = summary['accuracy_gate']
  if (summary['failures'] or not summary['inputs_unchanged']
      or summary['source_hashes_before'] != summary['source_hashes_after']
      or summary['coverage'] != EXPECTED_COVERAGE
      or (summary['event_count'], summary['i_count'], summary['metric_rows'])
      != (30, 1300, 10400)
      or gate['scope'] != 'full' or 'reasons' in gate
      or Path(gate['baseline']).resolve() != FROZEN
      or gate['status'] != ('passed' if gate['passed'] else 'failed')
      or exit_code != (0 if gate['passed'] else 1)
      or not (output / 'accuracy_report.html').is_file()):
    raise RuntimeError(f'{arm.name}: invalid full replay; see {summary_path}')
  rows = read_rows(output / 'errors.csv')
  cap, cand = rows[accuracy_gate.CAPTURE], rows[accuracy_gate.CANDIDATE]
  if (len(rows) != 2 or len(cap) != 5200 or set(cap) != set(cand)
      or len({key[:3] for key in cand}) != 30
      or len({key[:4] for key in cand}) != 1300
      or any(row['nonfinite_count'] for comparison in rows.values() for row in comparison.values())
      or any(group_key(cand[key]) != group_key(cap[key]) for key in cap)
      or Counter(row['mask_group'] for row in cand.values())
      != {'has_keys': 3792, 'all_masked': 1408}):
    raise RuntimeError(f'{arm.name}: incomplete replay rows or nonfinite output')
  limits = {group_key(group): group['thresholds'] for group in gate['groups']}
  violations = {}
  for key, row in cand.items():
    group_limits = limits[group_key(row)]
    exceeded = tuple(metric for metric in METRICS
                     if row[metric] is not None and row[metric] > group_limits[metric])
    if exceeded:
      violations[key] = exceeded
  reported = {
      (accuracy_gate.row_key(item['row']), item['metric'])
      for group in gate['groups'] for item in group['violations']
  }
  counted = {(key, metric) for key, exceeded in violations.items() for metric in exceeded}
  if counted != reported or len(counted) != gate['violation_count'] or bool(counted) == gate['passed']:
    raise RuntimeError(f'{arm.name}: could not reproduce verifier threshold decisions')
  return summary, rows, violations, limits


def best_sensitivity(checked):
  low = [arm for arm in checked if arm.rotation == 'hadamard' and DOTS[arm.compensation] < 3]
  passing = [arm for arm in low if checked[arm][0]['accuracy_gate']['passed']]
  if passing:
    minimum = min(DOTS[arm.compensation] for arm in passing)
    return 'lowest_passing', [arm for arm in passing if DOTS[arm.compensation] == minimum]
  return 'posthoc_fewest_failing_rows', [min(low, key=lambda arm: len(checked[arm][2]))]


def describe(items, failures, limits=None):
  result = {'candidate_rows': len(items)}
  for metric in METRICS:
    values = [row[metric] for row in items if row[metric] is not None]
    result[f'{metric}_median'] = float(np.median(values)) if values else None
    result[f'{metric}_p95'] = float(np.percentile(values, 95)) if values else None
    result[f'{metric}_max'] = max(values, default=None)
    result[f'{metric}_violations'] = sum(metric in bad for bad in failures)
    if limits is not None:
      limit = limits[metric]
      result[f'{metric}_threshold'] = limit
      result[f'{metric}_max_over_threshold'] = (
          max(values) / limit if values and limit else None
      )
  result['unique_failing_rows'] = len(failures)
  return result


def matrix_reports(checked, output):
  baseline_summary, baseline_rows, _, baseline_limits = checked[BASELINE]
  grid, groups = [], []
  for arm, (summary, rows, failures, limits) in checked.items():
    if (summary['source_hashes_before'] != baseline_summary['source_hashes_before']
        or rows[accuracy_gate.CAPTURE] != baseline_rows[accuracy_gate.CAPTURE]
        or limits != baseline_limits):
      raise RuntimeError(f'{arm.name}: frozen hashes, capture rows or gate limits differ')
    candidate = rows[accuracy_gate.CANDIDATE]
    by_group = defaultdict(list)
    for key, row in candidate.items():
      ref_row = baseline_rows[accuracy_gate.CANDIDATE][key]
      if group_key(row) != group_key(ref_row) or row['key_count'] != ref_row['key_count']:
        raise RuntimeError(f'{arm.name}: inconsistent mask coverage')
      by_group[group_key(row)].append(row)
    for mask_group in ('has_keys', 'all_masked'):
      items = [row for row in candidate.values() if row['mask_group'] == mask_group]
      grid.append(dict(
          arm=arm.name, rotation=arm.rotation, seed=arm.seed,
          compensation=arm.compensation, int8_qk_dots=DOTS[arm.compensation],
          mask_group=mask_group, accuracy_gate=summary['accuracy_gate']['status'],
          events=summary['event_count'], outer_i=summary['i_count'], metric_rows=summary['metric_rows'],
          **describe(items, [failures[key] for key in map(accuracy_gate.row_key, items)
                             if key in failures]),
          original_report=f'raw/{arm.name}/run_summary.json',
      ))
    for group, items in sorted(by_group.items()):
      groups.append(dict(
          arm=arm.name, input=group[0], direction=group[1], mask_group=group[2],
          **describe(items, [failures[key] for key in map(accuracy_gate.row_key, items)
                             if key in failures], limits[group]),
      ))
  if checked[Arm('identity', 'both')][1] != baseline_rows:
    raise RuntimeError('identity/both did not match original replay metric rows exactly')
  write_csv(output / 'experiment_matrix.csv', grid)
  write_csv(output / 'group_metrics.csv', groups)


PAIR_FIELDS = (
    'rotation_arm', 'identity_arm', 'change', 'input', 'direction', 'source_event',
    'i', 'head', 'mask_group', 'identity_violations', 'rotated_violations',
    'identity_relative_l2', 'rotated_relative_l2', 'relative_l2_threshold',
    'identity_max_abs', 'rotated_max_abs', 'max_abs_threshold',
)


def paired_reports(checked, output):
  details, summary = [], []
  fields = ('rescued', 'introduced', 'still_fails', 'both_pass')
  for arm in checked:
    if arm.rotation != 'hadamard':
      continue
    match = Arm('identity', arm.compensation)
    _, before, bad_before, limits = checked[match]
    _, after, bad_after, _ = checked[arm]
    previous, rotated = before[accuracy_gate.CANDIDATE], after[accuracy_gate.CANDIDATE]
    grouped = defaultdict(Counter)
    for key, row in rotated.items():
      source = previous[key]
      a, b = bad_before.get(key, ()), bad_after.get(key, ())
      state = {
          (True, False): 'rescued', (False, True): 'introduced',
          (True, True): 'still_fails', (False, False): 'both_pass',
      }[bool(a), bool(b)]
      group = group_key(row)
      grouped[group][state] += 1
      if a or b:
        details.append(dict(
            rotation_arm=arm.name, identity_arm=match.name, change=state,
            input=key[0], direction=key[1], source_event=Path(key[2]).name,
            i=key[3], head=key[4], mask_group=group[2],
            identity_violations=' '.join(a), rotated_violations=' '.join(b),
            identity_relative_l2=source['relative_l2'],
            rotated_relative_l2=row['relative_l2'],
            relative_l2_threshold=limits[group]['relative_l2'],
            identity_max_abs=source['max_abs'], rotated_max_abs=row['max_abs'],
            max_abs_threshold=limits[group]['max_abs'],
        ))
    for group, counts in sorted(grouped.items()):
      summary.append(dict(
          rotation_arm=arm.name, identity_arm=match.name, input=group[0],
          direction=group[1], mask_group=group[2],
          **{field: counts[field] for field in fields},
      ))
  write_csv(output / 'paired_gate.csv', details, PAIR_FIELDS)
  write_csv(output / 'paired_gate_summary.csv', summary)


def sha256(path):
  with path.open('rb') as handle:
    return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--jobs', type=int, default=3)
  args = parser.parse_args()
  if args.jobs < 1:
    parser.error('--jobs must be at least 1')
  output = args.output_dir.resolve()
  raw = output / 'raw'
  raw.mkdir(parents=True, exist_ok=True)
  checked = {BASELINE: run_arm(raw, BASELINE)}
  if not checked[BASELINE][0]['accuracy_gate']['passed']:
    raise RuntimeError('original baseline did not pass')
  baseline = checked[BASELINE][1][accuracy_gate.CANDIDATE]
  p95 = float(np.percentile(
      [row['relative_l2'] for row in baseline.values() if row['mask_group'] == 'has_keys'], 95
  ))
  if format(p95 * 100, '.6f') != '0.181410':
    raise RuntimeError(f'original baseline differs from reported 0.181410% P95: {p95:.10%}')
  with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    checked.update(zip(MAIN_GRID, pool.map(lambda arm: run_arm(raw, arm), MAIN_GRID)))
    selection, selected = best_sensitivity(checked)
    print(f'Sensitivity: {selection} ({", ".join(arm.name for arm in selected)})', flush=True)
    arms = [Arm(arm.rotation, arm.compensation, seed) for arm in selected for seed in (1, 2)]
    checked.update(zip(arms, pool.map(lambda arm: run_arm(raw, arm), arms)))
  matrix_reports(checked, output)
  paired_reports(checked, output)
  source_paths = [
      Path(__file__), HERE / 'quarot_replay.py', HERE / 'verify.py',
      HERE / 'accuracy_gate.py', FROZEN,
      *(REPO / 'mod' / 'triattn' / filename for filename in (
          'sageattention2pp_qk_quarot.py',
          'sageattention2pp_qk_residual_ablation.py', 'sageattention2pp.py',
      )),
  ]
  write_json(output / 'experiment_config.json', dict(
      repo_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
      source_sha256={str(path.relative_to(REPO)): sha256(path) for path in source_paths},
      verifier_environment=checked[BASELINE][0]['environment'],
      baseline_has_keys_p95=p95, original_matches_identity_both_metrics=True,
      sensitivity_selection=selection, sensitivity_arms=[arm.name for arm in arms],
      main_grid=[arm.name for arm in MAIN_GRID],
      primary_seed=0, sensitivity_seeds=[1, 2],
      input_coverage=EXPECTED_COVERAGE,
      candidate_rows_per_arm=5200, captured_rows_per_arm=5200,
  ))


if __name__ == '__main__':
  main()
