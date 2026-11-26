#!/usr/bin/env python3
"""Pair the identity and signed-Hadamard residual-width/MSE replays."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import os

import accuracy_gate
from quarot_experiment import (
    FROZEN, METRICS, describe, group_key, load_arm, load_json, sha256, write_csv,
    write_json,
)
from quarot_gate_sweep import COMBINED, POLICIES, WIDTHS, Trial, select_combined


_LENGTHS = {'theta': '128', 'beta': '512', 'demo': '2560'}
_DIRECTIONS = ('starting', 'ending')
_TERMS = {'main': 'main_dots', 'q': 'q_residual_dots', 'k': 'k_residual_dots',
          'total': 'qk_dots', 'full_total': 'full_qk_dots', 'reduction': 'qk_reduction'}
_CHANGES = {
    (True, False): 'rescued', (False, True): 'introduced',
    (True, True): 'still_fails', (False, False): 'both_pass',
}
_DETAIL_FIELDS = (
    'policy', 'residual_bits', 'change', 'input', 'direction', 'source_event', 'i', 'head',
    'mask_group', 'key_count', 'identity_violations', 'hadamard_violations',
    'identity_relative_l2', 'hadamard_relative_l2', 'relative_l2_threshold',
    'identity_max_abs', 'hadamard_max_abs', 'max_abs_threshold',
    'identity_worst_query', 'hadamard_worst_query',
    'identity_worst_channel', 'hadamard_worst_channel',
)
_ROW_METADATA = (
    'input', 'direction', 'capture_backend', 'source_event', 'chunk_start', 'chunk_end',
    'i', 'i_local', 'head', 'key_count', 'mask_group', 'boundary', 'nonfinite_count',
)


@dataclass(frozen=True)
class Sweep:
  root: Path
  rotation: str
  profile: dict
  combined: dict

  @classmethod
  def read(cls, root, rotation):
    profile = load_json(root / 'profile.json')
    combined = load_json(root / 'combined_policy.json')
    config = load_json(root / 'sweep_config.json')
    if (profile['rotation'], config['rotation'], profile['rotation_seed'],
        config['rotation_seed']) != (rotation, rotation, 0, 0):
      raise ValueError(f'{root}: unexpected rotation or seed')
    if (set(profile['policies']) != set(POLICIES)
        or config['main_policies'] != list(POLICIES)
        or config['followup_policy'] != COMBINED
        or config['residual_bits'] != list(WIDTHS)
        or config['trial_count'] != (len(POLICIES) + 1) * len(WIDTHS)
        or config['profile_sha256'] != sha256(root / 'profile.json')):
      raise ValueError(f'{root}: incomplete or mismatched sweep configuration')
    for policy in (*POLICIES, COMBINED):
      counts = (combined if policy == COMBINED else profile['policies'][policy])['counts']
      for name, length in _LENGTHS.items():
        per_input = counts['by_input'][name]
        groups = [per_input[direction] for direction in _DIRECTIONS]
        query_tiles = (int(length) + 127) // 128
        for direction, group in zip(_DIRECTIONS, groups, strict=True):
          _check_budget(group)
          eligible = profile['score_counts'][name]['by_direction'][direction]
          if (group['main'] != query_tiles * eligible['k_tiles']
              or (policy == 'full' and group['total'] != group['full_total'])):
            raise ValueError(f'{root}/{policy}/{name}/{direction}: unexpected valid tile budget')
        _check_budget(per_input['total'], groups)
      _check_budget(counts['total'], [row['total'] for row in counts['by_input'].values()])
    return cls(root, rotation, profile, combined)

  def policy(self, name):
    return self.combined if name == COMBINED else self.profile['policies'][name]

  def read_trial(self, policy, bits):
    record = self.policy(policy)
    trial = Trial(bits, policy, self.rotation, 0, record['q_mse'], record['k_mse'])
    raw = self.root / 'raw'
    config = load_json(raw / trial.name / 'config.json')
    limit = 7 if bits == 4 else 127
    expected = dict(
        rotation=self.rotation, rotation_seed=0, compensation='both', head_order=list(range(4)),
        head_dim=32, matrix_sha256=self.profile['matrix_sha256'], main_bits=8,
        residual_bits=bits, residual_codes=[-limit, limit], residual_carrier_dtype='int8',
        accumulator_dtype='int32', q_mse=trial.q_mse, k_mse=trial.k_mse,
        max_qk_dots_per_valid_tile=3,
    )
    if any(config[key] != value for key, value in expected.items()):
      raise ValueError(f'{self.rotation}/{trial.name}: inconsistent raw replay config')
    checked = load_arm(raw, trial)
    kernel = checked[0]['candidate']
    if (kernel['name'] != 'mod.triattn.sageattention2pp_qk_quarot_gated:replay_attention'
        or kernel['source_sha256'] != config['source_sha256']['sageattention2pp_qk_quarot_gated.py']):
      raise ValueError(f'{self.rotation}/{trial.name}: unexpected replay kernel')
    return trial, checked, config['source_sha256']


def _check_budget(actual, parts=None):
  main, q, k, total, full = (actual[name] for name in ('main', 'q', 'k', 'total', 'full_total'))
  if (not 0 <= q <= main or not 0 <= k <= main or total != main + q + k
      or full != 3 * main or abs(actual['reduction'] - ((full - total) / full if full else 0)) > 1e-15
      or (parts and any(actual[key] != sum(part[key] for part in parts)
                        for key in _TERMS if key != 'reduction'))):
    raise ValueError(f'Inconsistent QK budget: {actual}')


def _verify_trial(side, trial, checked, source_sha256, anchor):
  summary, rows, _, limits = checked
  frozen_root = FROZEN.parent
  hashes = summary['source_hashes_before']
  relative_hashes = {Path(path).relative_to(frozen_root).as_posix(): digest
                     for path, digest in hashes.items() if Path(path).suffix in ('.json', '.npz')}
  if relative_hashes != side.profile['source_hashes']:
    raise ValueError(f'{trial.name}: calibration and replay capture hashes differ')
  capture, candidate = (rows[key] for key in (accuracy_gate.CAPTURE, accuracy_gate.CANDIDATE))
  masked = {key: row for key, row in candidate.items() if row['mask_group'] == 'all_masked'}
  signature = dict(capture=capture, masked=masked, limits=limits, hashes=hashes,
                   source_sha256=source_sha256, environment=summary['environment'])
  if anchor is not None and signature != anchor:
    raise ValueError(f'{trial.rotation}/{trial.name}: sources, captures, all-masked outputs, '
                     'environment or frozen gate limits diverge')
  for key, row in candidate.items():
    if any(row[field] != capture[key][field] for field in _ROW_METADATA):
      raise ValueError(f'{trial.rotation}/{trial.name}: candidate metadata changed at {key}')
  coverage = Counter(map(group_key, candidate.values()))
  for name, length in _LENGTHS.items():
    score_counts = side.profile['score_counts'][name]
    if score_counts['length'] != int(length):
      raise ValueError(f'{trial.rotation}/{name}: recorded replay length changed')
    for direction in _DIRECTIONS:
      scores = score_counts['by_direction'][direction]
      for mask_group, score_field in (('has_keys', 'valid_i'), ('all_masked', 'all_masked_i')):
        kept = coverage[name, direction, mask_group]
        if kept != 4 * scores[score_field]:
          raise ValueError(f'{trial.rotation}/{name}/{direction}: profile mask coverage differs')
  return signature if anchor is None else anchor


def _paired_stats(keys, group, arms, state, limits):
  result = {'candidate_rows': len(keys)}
  for rotation, (_, rows, failures, _) in arms.items():
    items = [rows[accuracy_gate.CANDIDATE][key] for key in keys]
    stats = describe(items, [failures[key] for key in keys if key in failures],
                     limits[group] if group else None)
    del stats['candidate_rows']
    for metric in METRICS:
      if not group:
        ratios = (row[metric] / limits[group_key(row)][metric] for row in items
                  if row[metric] is not None and limits[group_key(row)][metric] > 0)
        stats[f'{metric}_max_over_threshold'] = max(ratios, default=None)
    result.update({f'{rotation}_{field}': value for field, value in stats.items()})
  for metric in METRICS:
    for label in ('p95', 'max', 'violations', 'max_over_threshold'):
      field = f'{metric}_{label}'
      a, b = result[f'identity_{field}'], result[f'hadamard_{field}']
      result[f'{field}_delta'] = b - a if a is not None and b is not None else None
  transitions = Counter(state[key] for key in keys)
  return {**result, **{change: transitions[change] for change in _CHANGES.values()}}


def _budget_columns(policy, sides, group=None):
  paired = {}
  for rotation, side in sides.items():
    counts = side.policy(policy)['counts']
    if group is None:
      budget = counts['total']
    else:
      name, direction, mask_group = group
      budget = counts['by_input'][name][direction] if mask_group == 'has_keys' else dict.fromkeys(_TERMS, 0)
    paired[rotation] = budget
  before, after = (paired[rotation] for rotation in ('identity', 'hadamard'))
  if before['main'] != after['main'] or before['full_total'] != after['full_total']:
    raise ValueError(f'{policy}/{group}: eligible tile budget differs')
  return {
      **{f'{rotation}_{label}': budget[field] for rotation, budget in paired.items()
         for field, label in _TERMS.items()},
      **{f'{label}_delta': after[field] - before[field] for field, label in _TERMS.items()},
      'total_dot_budget_equal': before['total'] == after['total'],
      'term_dot_budgets_equal': before == after,
  }


def _pair(policy, bits, sides, arms, output):
  basis = dict(policy=policy, residual_bits=bits)
  identity, hadamard = (arms[name] for name in ('identity', 'hadamard'))
  previous, rotated = (arm[1][accuracy_gate.CANDIDATE] for arm in (identity, hadamard))
  limits = identity[3]
  grouped, details, state = defaultdict(list), [], {}
  for key, row in rotated.items():
    group = group_key(row)
    grouped[group].append(key)
    was, now = identity[2].get(key, ()), hadamard[2].get(key, ())
    change = _CHANGES[bool(was), bool(now)]
    state[key] = change
    if not (was or now):
      continue
    before = previous[key]
    details.append(dict(
        **basis, change=change, input=key[0], direction=key[1], source_event=Path(key[2]).name,
        i=key[3], head=key[4], mask_group=group[2], key_count=row['key_count'],
        identity_violations=' '.join(was), hadamard_violations=' '.join(now),
        **{f'{side}_{metric}': observation[metric]
           for side, observation in (('identity', before), ('hadamard', row))
           for metric in (*METRICS, 'worst_query', 'worst_channel')},
        **{f'{metric}_threshold': limits[group][metric] for metric in METRICS},
    ))
  groups = []
  for group, keys in sorted(grouped.items()):
    name, direction, mask = group
    cutoffs = {}
    for rotation, side in sides.items():
      for term in ('q_mse', 'k_mse'):
        values = side.policy(policy)[term]
        cutoffs[f'{rotation}_{term}'] = values[_LENGTHS[name]] if values is not None else None
    groups.append(dict(
        **basis, input=name, direction=direction, mask_group=mask, **cutoffs,
        **_paired_stats(keys, group, arms, state, limits), **_budget_columns(policy, sides, group),
    ))
  valid = [key for group, keys in grouped.items() if group[2] == 'has_keys' for key in keys]
  masked = [key for group, keys in grouped.items() if group[2] == 'all_masked' for key in keys]
  masked_stats = _paired_stats(masked, None, arms, state, limits)
  whole = dict(
      **basis, **_paired_stats(valid, None, arms, state, limits),
      **{f'all_masked_{key}': value for key, value in masked_stats.items()},
      **_budget_columns(policy, sides),
      input_direction_term_budget_differences=sum(not group['term_dot_budgets_equal'] for group in groups),
  )
  for rotation, side in sides.items():
    candidate = Trial(bits, policy, rotation, 0, None, None)
    whole[f'{rotation}_accuracy_gate'] = arms[rotation][0]['accuracy_gate']['status']
    whole[f'{rotation}_report'] = os.path.relpath(
        side.root / 'raw' / candidate.name / 'accuracy_report.html', output,
    )
  return whole, groups, details


def _best(matrix):
  best = {}
  for rotation in ('identity', 'hadamard'):
    best[rotation] = {}
    for bits in WIDTHS:
      passing = [row for row in matrix if row['residual_bits'] == bits
                 and row[f'{rotation}_accuracy_gate'] == 'passed']
      budget = min((row[f'{rotation}_qk_dots'] for row in passing), default=None)
      best[rotation][str(bits)] = [
          dict(policy=row['policy'], qk_dots=budget, full_qk_dots=row[f'{rotation}_full_qk_dots'],
               qk_reduction=row[f'{rotation}_qk_reduction'],
               relative_l2_p95=row[f'{rotation}_relative_l2_p95'],
               report=row[f'{rotation}_report'])
          for row in passing if row[f'{rotation}_qk_dots'] == budget
      ]
  return best


def compare(identity_root, hadamard_root, output):
  sides = {name: Sweep.read(path, name) for name, path in (
      ('identity', identity_root), ('hadamard', hadamard_root),
  )}
  identity, hadamard = sides.values()
  frozen_hashes = load_json(FROZEN)['source_hashes']
  if (any(side.profile['source_hashes'] != frozen_hashes for side in sides.values())
      or any(identity.profile[field] != hadamard.profile[field] for field in (
          'cutoff_rule', 'gate_rule', 'count_rule', 'mixed', 'code_sha256',
          'jax_version', 'numpy_version',
      ))):
    raise ValueError('The two calibration profiles must use the same data and calibration method')
  matrix, groups, details, followups = [], [], [], []
  anchor = None
  selection_trials = defaultdict(list)
  for policy in (*POLICIES, COMBINED):
    if policy == COMBINED:
      for rotation, side in sides.items():
        if select_combined(side.profile, selection_trials[rotation]) != side.combined:
          raise ValueError(f'{rotation}: best-by-input rule does not reproduce selection')
    for bits in WIDTHS:
      arms = {}
      for rotation, side in sides.items():
        trial, checked, source = side.read_trial(policy, bits)
        anchor = _verify_trial(side, trial, checked, source, anchor)
        arms[rotation] = checked
        if policy != COMBINED and bits == 8:
          selection_trials[rotation].append((trial, (checked[0],)))
      row, grouped, coordinates = _pair(policy, bits, sides, arms, output)
      if policy == COMBINED:
        followups.append(dict(matrix=row, groups=grouped, violations=coordinates))
      else:
        matrix.append(row)
        groups.extend(grouped)
        details.extend(coordinates)
  output.mkdir(parents=True, exist_ok=True)
  write_csv(output / 'paired_matrix.csv', matrix)
  write_csv(output / 'paired_groups.csv', groups)
  write_csv(output / 'paired_violations.csv', details, _DETAIL_FIELDS)
  write_json(output / 'selection.json', dict(
      semantics=dict(
          delta='Hadamard minus identity.',
          units='Relative L2, reduction, and threshold ratios are fractions.',
          budget='Eligible integer QK tile dot counts from each rotation-specific MSE profile. '
                 'Equal totals do not imply equal branch locations or elapsed time. '
                 'A fully masked group executes zero QK dots.',
          matching='Match the policy label and residual width. Each rotation calibrates its own '
                   'absolute MSE cutoffs on the same frozen eligible tile population.',
          transitions='Over either frozen threshold by i/head. Rescued means identity only, '
                      'introduced means Hadamard only, and still_fails means both.',
          combined='The post-hoc 8-bit selection is made independently per rotation and input. '
                   'The chosen policy is then replayed at both residual widths.',
          best='All minimum-dot full-gate passes are listed; an empty list means no pass.',
      ),
      sources={rotation: dict(
          sweep=os.path.relpath(side.root, output), rotation_seed=0,
          profile_sha256=sha256(side.root / 'profile.json'),
          matrix_sha256=side.profile['matrix_sha256'],
      ) for rotation, side in sides.items()},
      validation=dict(
          shared_policy_pairs=len(matrix), followup_pairs=len(followups), events=30, outer_i=1300,
          comparison_rows_per_arm=10400, candidate_rows=5200, captured_rows=5200,
          identical_all_masked_rows=1408, frozen_baseline_sha256=sha256(FROZEN),
          replay_source_sha256=anchor['source_sha256'], replay_environment=anchor['environment'],
      ),
      best_passing_shared_policies=_best(matrix),
      best_passing_including_followups=_best([*matrix, *(entry['matrix'] for entry in followups)]),
      best_by_input=dict(
          selections={rotation: side.combined for rotation, side in sides.items()},
          policies_equal_by_input={name: identity.combined['selected_by_input'][name] ==
                                  hadamard.combined['selected_by_input'][name] for name in _LENGTHS},
          pairs=followups,
      ),
  ))
  print(f'Wrote {len(matrix)} shared-policy pairs, {len(groups)} paired groups and '
        f'{len(details)} failing coordinates to {output}', flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--identity-dir', required=True, type=Path)
  parser.add_argument('--hadamard-dir', required=True, type=Path)
  parser.add_argument('--output-dir', required=True, type=Path)
  args = parser.parse_args()
  compare(args.identity_dir.resolve(), args.hadamard_dir.resolve(), args.output_dir.resolve())


if __name__ == '__main__':
  main()
