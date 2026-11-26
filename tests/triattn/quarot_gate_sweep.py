#!/usr/bin/env python3
"""Replay and compare the QuaRot residual-width and MSE-gate sweep."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import accuracy_gate
from quarot_experiment import (
    FROZEN, HERE, REPO, describe, group_key, load_json, read_rows, run_arm,
    sha256, write_csv, write_json,
)


POLICIES = ('full', 'p1', 'p5', 'p20', 'p50', 'p80', 'mixed')
COMBINED = 'best-by-input'
WIDTHS = (8, 4)
WRAPPER = HERE / 'quarot_gated_replay.py'
KERNEL = REPO / 'mod' / 'triattn' / 'sageattention2pp_qk_quarot_gated.py'
PRIOR_QUAROT = (
    REPO.parent / 'analysis' / 'triattn' / 'results' / 'quarot-qk'
    / 'raw' / 'hadamard-s0-both' / 'errors.csv'
)


@dataclass(frozen=True)
class Trial:
  residual_bits: int
  policy: str
  rotation: str
  seed: int
  q_mse: dict | None
  k_mse: dict | None

  @property
  def name(self):
    return f'int8-int{self.residual_bits}-{self.policy}'

  def command(self, output):
    command = [
        sys.executable, '-B', str(WRAPPER), '--all', '--visualize',
        '--rotation', self.rotation, '--rotation-seed', str(self.seed),
        '--residual-bits', str(self.residual_bits), '--output-dir', str(output),
    ]
    if self.q_mse is not None:
      command.extend(('--q-mse', json.dumps(self.q_mse)))
    if self.k_mse is not None:
      command.extend(('--k-mse', json.dumps(self.k_mse)))
    return command


def select_combined(profile, completed):
  """Chooses the smallest 8-bit dot budget independently for each frozen input."""
  candidates = {
      trial.policy: checked[0]['accuracy_gate']['groups']
      for trial, checked in completed
      if trial.residual_bits == 8 and trial.policy != 'mixed'
  }
  selected, by_input, q_mse, k_mse = {}, {}, {}, {}
  for name, scores in profile['score_counts'].items():
    passing = [
        policy for policy, groups in candidates.items()
        if all(group['passed'] for group in groups if group['input'] == name)
    ]
    policy = min(passing, key=lambda policy: (
        profile['policies'][policy]['counts']['by_input'][name]['total']['total']
    ))
    selected[name] = policy
    by_input[name] = profile['policies'][policy]['counts']['by_input'][name]
    cutoffs = profile['cutoffs'][name][policy]
    length = str(scores['length'])
    if policy == 'full' and (scores['zero_q_tiles'] or scores['zero_k_tiles']):
      raise RuntimeError(f'{name}: cannot represent unconditional residuals with cutoff 0')
    q_mse[length] = cutoffs['q_mse'] if policy != 'full' else 0.0
    k_mse[length] = cutoffs['k_mse'] if policy != 'full' else 0.0
  total = {
      key: sum(counts['total'][key] for counts in by_input.values())
      for key in ('main', 'q', 'k', 'total', 'full_total')
  }
  total['reduction'] = 1 - total['total'] / total['full_total']
  return dict(
      selection='Most aggressive passing 8-bit policy per input on the frozen replay',
      selected_by_input=selected, q_mse=q_mse, k_mse=k_mse,
      counts=dict(total=total, by_input=by_input),
  )


def summarize(output, completed, profile):
  ref_summary, ref_rows, _, ref_limits = completed[0][1]
  source_hashes = ref_summary['source_hashes_before']
  capture_root = FROZEN.parent
  replay_hashes = {
      Path(path).relative_to(capture_root).as_posix(): digest
      for path, digest in source_hashes.items() if Path(path).suffix in ('.json', '.npz')
  }
  if replay_hashes != profile['source_hashes']:
    raise RuntimeError('threshold calibration and replay use different capture hashes')
  matrix, groups = [], []
  for trial, (summary, rows, violations, limits) in completed:
    captured = rows[accuracy_gate.CAPTURE]
    candidates = rows[accuracy_gate.CANDIDATE]
    if (summary['source_hashes_before'] != source_hashes
        or captured != ref_rows[accuracy_gate.CAPTURE] or limits != ref_limits):
      raise RuntimeError(f'{trial.name}: input hashes, capture rows or gate limits differ')
    config_path = output / 'raw' / trial.name / 'config.json'
    config = load_json(config_path)
    if (config['residual_bits'] != trial.residual_bits
        or config['rotation'] != trial.rotation
        or config['rotation_seed'] != trial.seed
        or config['q_mse'] != trial.q_mse or config['k_mse'] != trial.k_mse):
      raise RuntimeError(f'{trial.name}: mismatched replay config')
    policy = profile['policies'][trial.policy]
    counts = policy['counts']['total']
    by_group = defaultdict(list)
    for key, row in candidates.items():
      if group_key(row) != group_key(captured[key]):
        raise RuntimeError(f'{trial.name}: mask coverage changed at {key}')
      by_group[group_key(row)].append(row)

    def stats(items, thresholds=None):
      failures = [
          violations[key] for key in map(accuracy_gate.row_key, items) if key in violations
      ]
      return describe(items, failures, thresholds)

    report = f'raw/{trial.name}/run_summary.json'
    masked = [row for row in candidates.values() if row['mask_group'] == 'all_masked']
    if any(row != ref_rows[accuracy_gate.CANDIDATE][accuracy_gate.row_key(row)] for row in masked):
      raise RuntimeError(f'{trial.name}: all-masked rows changed')
    valid = [row for row in candidates.values() if row['mask_group'] == 'has_keys']
    matrix.append(dict(
        arm=trial.name, main_bits=8, residual_bits=trial.residual_bits,
        mse_gate=trial.policy, accuracy_gate=summary['accuracy_gate']['status'],
        **stats(valid),
        all_masked_rows=len(masked),
        all_masked_unique_failing_rows=stats(masked)['unique_failing_rows'],
        main_dots=counts['main'], q_residual_dots=counts['q'], k_residual_dots=counts['k'],
        qk_dots=counts['total'], full_qk_dots=counts['full_total'],
        qk_reduction=counts['reduction'], report=report,
    ))
    frozen_lengths = {'theta': '128', 'beta': '512', 'demo': '2560'}
    for (name, direction, mask), items in sorted(by_group.items()):
      length = frozen_lengths[name]
      counts = policy['counts']['by_input'][name][direction]
      groups.append(dict(
          arm=trial.name, residual_bits=trial.residual_bits, mse_gate=trial.policy,
          input=name, direction=direction, mask_group=mask,
          q_mse=None if trial.q_mse is None else trial.q_mse[length],
          k_mse=None if trial.k_mse is None else trial.k_mse[length],
          **stats(items, limits[(name, direction, mask)]),
          main_dots=counts['main'] if mask == 'has_keys' else 0,
          q_residual_dots=counts['q'] if mask == 'has_keys' else 0,
          k_residual_dots=counts['k'] if mask == 'has_keys' else 0,
          qk_dots=counts['total'] if mask == 'has_keys' else 0,
          qk_reduction=counts['reduction'] if mask == 'has_keys' else None,
          report=report,
      ))
  write_csv(output / 'matrix.csv', matrix)
  write_csv(output / 'groups.csv', groups)
  best = {}
  for width in WIDTHS:
    passing = [row for row in matrix if row['residual_bits'] == width
               and row['accuracy_gate'] == 'passed']
    best[str(width)] = min(passing, key=lambda row: row['qk_dots']) if passing else None
  source_files = (
      HERE / 'quarot_gate_profile.py', Path(__file__), WRAPPER, KERNEL,
      HERE / 'quarot_experiment.py', HERE / 'verify.py', HERE / 'accuracy_gate.py', FROZEN,
      REPO / 'mod/triattn/sageattention2pp_qk_quarot.py',
      REPO / 'mod/triattn/sageattention2pp_tile_residual.py',
      REPO / 'mod/triattn/sageattention2pp.py',
  )
  same_as_previous = None
  if (profile['rotation'], profile['rotation_seed']) == ('hadamard', 0) and PRIOR_QUAROT.is_file():
    same_as_previous = ref_rows == read_rows(PRIOR_QUAROT)
  write_json(output / 'sweep_config.json', dict(
      repo_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
      source_sha256={str(path.relative_to(REPO)): sha256(path) for path in source_files},
      verifier_environment=ref_summary['environment'], profile_sha256=sha256(output / 'profile.json'),
      rotation=profile['rotation'], rotation_seed=profile['rotation_seed'],
      main_policies=list(POLICIES), followup_policy=COMBINED,
      main_trial_count=len(POLICIES) * len(WIDTHS), trial_count=len(completed),
      residual_bits=list(WIDTHS),
      ungated_int8_matches_prior_quarot_three_term_metric_rows=same_as_previous,
      best_passing_by_residual_bits=best,
  ))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir', type=Path, required=True,
                      help='Directory containing profile.json from quarot_gate_profile.py')
  parser.add_argument('--jobs', type=int, default=3)
  args = parser.parse_args()
  if args.jobs < 1:
    parser.error('--jobs must be positive')
  output = args.output_dir.resolve()
  profile = load_json(output / 'profile.json')
  if profile['source_hashes'] != load_json(FROZEN)['source_hashes']:
    raise RuntimeError('calibration source hashes do not match the frozen accuracy baseline')
  raw = output / 'raw'
  raw.mkdir(exist_ok=True)
  trials = [
      Trial(bits, name, profile['rotation'], profile['rotation_seed'],
            profile['policies'][name]['q_mse'], profile['policies'][name]['k_mse'])
      for name in POLICIES for bits in WIDTHS
  ]
  with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    completed = list(zip(trials, pool.map(lambda trial: run_arm(raw, trial), trials), strict=True))
    if not completed[0][1][0]['accuracy_gate']['passed']:
      raise RuntimeError('ungated INT8 / INT8 reference failed frozen accuracy')
    combined = select_combined(profile, completed)
    write_json(output / 'combined_policy.json', combined)
    profile['policies'][COMBINED] = combined
    print(f'{COMBINED}: {combined["selected_by_input"]}', flush=True)
    extra = [
        Trial(bits, COMBINED, profile['rotation'], profile['rotation_seed'],
              combined['q_mse'], combined['k_mse'])
        for bits in WIDTHS
    ]
    completed.extend(zip(extra, pool.map(lambda trial: run_arm(raw, trial), extra), strict=True))
  summarize(output, completed, profile)


if __name__ == '__main__':
  main()
