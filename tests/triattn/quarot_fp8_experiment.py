#!/usr/bin/env python3
"""Run one-term FP8 QK and compare the frozen scores with prior INT8 controls."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import sys

import accuracy_gate
from quarot_experiment import (
    Arm, BASELINE, FROZEN, HERE, METRICS, REPO, describe, group_key, load_arm,
    load_json, run_arm, sha256, write_csv, write_json,
)


KERNEL = REPO / 'mod' / 'triattn' / 'sageattention2pp_qk_quarot_fp8.py'
WRAPPER = HERE / 'quarot_fp8_replay.py'
DEFAULT_INT8_RAW = (
    REPO.parent / 'analysis' / 'triattn' / 'results' / 'quarot-qk' / 'raw'
)


@dataclass(frozen=True)
class FP8Trial:
  rotation: str

  @property
  def name(self):
    return f'fp8-{self.rotation}'

  def command(self, path):
    return [
        sys.executable, '-B', str(WRAPPER), '--all', '--visualize',
        '--rotation', self.rotation, '--rotation-seed', '0', '--output-dir', str(path),
    ]


@dataclass(frozen=True)
class Result:
  format: str
  rotation: str
  residual_terms: int
  name: str
  raw: Path
  replay: tuple

  @property
  def summary(self):
    return self.replay[0]

  @property
  def rows(self):
    return self.replay[1][accuracy_gate.CANDIDATE]

  @property
  def violations(self):
    return self.replay[2]

  @property
  def limits(self):
    return self.replay[3]


def stats(result, items, limits=None):
  failures = [
      result.violations[key] for key in map(accuracy_gate.row_key, items)
      if key in result.violations
  ]
  return describe(items, failures, limits)


def write_metrics(results, output):
  matrix, groups = [], []
  reference = results[-1]
  for result in results:
    if (result.summary['source_hashes_before'] != reference.summary['source_hashes_before']
        or result.replay[1][accuracy_gate.CAPTURE] != reference.replay[1][accuracy_gate.CAPTURE]
        or result.limits != reference.limits):
      raise RuntimeError(f'{result.name}: different frozen captures or gate limits')
    row_base = dict(
        arm=result.name, qk_format=result.format, rotation=result.rotation,
        residual_qk_terms=result.residual_terms, qk_dots_per_valid_tile=1 + result.residual_terms,
        gate=result.summary['accuracy_gate']['status'],
        report=os.path.relpath(result.raw / 'accuracy_report.html', output),
    )
    partitions = defaultdict(list)
    for key, row in result.rows.items():
      group = group_key(row)
      ref_row = reference.rows[key]
      if group != group_key(ref_row) or row['key_count'] != ref_row['key_count']:
        raise RuntimeError(f'{result.name}: mask coverage changed at {key}')
      if group[2] == 'all_masked' and row != ref_row:
        raise RuntimeError(f'{result.name}: all-masked metrics changed at {key}')
      partitions[group].append(row)
    for mask in ('has_keys', 'all_masked'):
      items = [row for group, rows in partitions.items() if group[2] == mask for row in rows]
      matrix.append(dict(**row_base, mask_group=mask, **stats(result, items)))
    for group, items in sorted(partitions.items()):
      groups.append(dict(
          **row_base, input=group[0], direction=group[1], mask_group=group[2],
          **stats(result, items, result.limits[group]),
      ))
  write_csv(output / 'matrix.csv', matrix)
  write_csv(output / 'groups.csv', groups)


def write_pairs(pairs, output):
  summary, detail = [], []
  labels = ('both_pass', 'rescued', 'introduced', 'still_fails')
  for label, before, after in pairs:
    grouped = defaultdict(lambda: dict.fromkeys(labels, 0))
    for key, row in after.rows.items():
      original = before.rows[key]
      a, b = before.violations.get(key, ()), after.violations.get(key, ())
      change = labels[bool(a) + 2 * bool(b)]
      group = group_key(row)
      grouped[group][change] += 1
      if a or b:
        detail.append(dict(
            comparison=label, before=before.name, after=after.name, change=change,
            input=group[0], direction=group[1], mask_group=group[2],
            source_event=Path(key[2]).name, i=key[3], head=key[4],
            before_violations=' '.join(a), after_violations=' '.join(b),
            **{f'{metric}_{suffix}': source[metric] for metric in METRICS
               for suffix, source in (
                   ('before', original), ('after', row), ('threshold', after.limits[group]),
               )},
        ))
    for group, counts in sorted(grouped.items()):
      summary.append(dict(
          comparison=label, before=before.name, after=after.name,
          input=group[0], direction=group[1], mask_group=group[2], **counts,
      ))
  write_csv(output / 'paired_summary.csv', summary)
  fields = (
      'comparison', 'before', 'after', 'change', 'input', 'direction', 'mask_group',
      'source_event', 'i', 'head', 'before_violations', 'after_violations',
      *(f'{metric}_{suffix}' for metric in METRICS for suffix in ('before', 'after', 'threshold')),
  )
  write_csv(output / 'paired_violations.csv', detail, fields)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--int8-raw-dir', type=Path, default=DEFAULT_INT8_RAW,
                      help='Previous QuaRot INT8 experiment raw directory')
  args = parser.parse_args()
  output = args.output_dir.resolve()
  int8_raw = args.int8_raw_dir.resolve()
  trials = [FP8Trial('identity'), FP8Trial('hadamard')]
  controls = [
      Result('int8', rotation, 0, f'int8-{rotation}', int8_raw / arm.name, load_arm(int8_raw, arm))
      for rotation in ('identity', 'hadamard') for arm in (Arm(rotation, 'none'),)
  ]
  baseline = Result('int8', 'identity', 2, 'int8-baseline-three-term', int8_raw / BASELINE.name,
                    load_arm(int8_raw, BASELINE))
  raw = output / 'raw'
  raw.mkdir(parents=True, exist_ok=True)
  with ThreadPoolExecutor(max_workers=len(trials)) as pool:
    checked = list(pool.map(lambda trial: run_arm(raw, trial), trials))
  fp8 = []
  for trial, result in zip(trials, checked, strict=True):
    config = load_json(raw / trial.name / 'config.json')
    if (config['rotation'], config['rotation_seed'], config['compensation']) != (
        trial.rotation, 0, 'none',
    ):
      raise RuntimeError(f'{trial.name}: mismatched rotation or compensation')
    fp8.append(Result('float8_e4m3fn', trial.rotation, 0, trial.name, raw / trial.name, result))
  write_metrics([*fp8, *controls, baseline], output)
  write_pairs([
      ('rotate_fp8', fp8[0], fp8[1]),
      ('fp8_minus_int8_identity', controls[0], fp8[0]),
      ('fp8_minus_int8_hadamard', controls[1], fp8[1]),
  ], output)
  write_json(output / 'experiment_config.json', dict(
      repo_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
      source_sha256={str(path.relative_to(REPO)): sha256(path) for path in (
          KERNEL, WRAPPER, Path(__file__), HERE / 'quarot_experiment.py',
          HERE / 'verify.py', HERE / 'accuracy_gate.py', FROZEN,
          KERNEL.with_name('sageattention2pp_qk_quarot.py'),
          KERNEL.with_name('sageattention2pp.py'),
      )},
      environment=fp8[0].summary['environment'],
      trials=[trial.name for trial in trials], int8_raw=os.path.relpath(int8_raw, output),
      qk_format='float8_e4m3fn', dot_accumulation='float32', qk_residual_terms=0,
      rotation_seed=0, events=30, outer_i=1300, metrics_per_replay=10400,
  ))


if __name__ == '__main__':
  main()
