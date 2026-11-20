"""Sweep INT8 Q/K residual pruning and re-score with scaled frozen error limits."""

import argparse
import csv
import json
import os
from pathlib import Path

import accuracy_gate
import jax
import jax.numpy as jnp
import numpy as np
import per_thread_residual_experiment as thread
import tile_residual_experiment as token
import verify
from mod.triattn import sageattention2pp_qk_per_thread_gated as gated

LAYOUTS = {
  'per-token': token.KERNEL,
  'per-thread': f'{thread.KERNEL_MODULE}:attention_int8_first_order',
}
MULTIPLIERS = (1.0, 1.2, 1.5, 2.0)
PERCENTILES = (
  0,
  1,
  5,
  10,
  15,
  20,
  50,
  60,
  70,
  75,
  78,
  80,
  85,
  88,
  90,
  92,
  94,
  95,
  99,
  100,
)


@jax.jit
def _thread_scores(query, key, mask):
  query = jax.lax.bitcast_convert_type(query, jnp.bfloat16)
  key = jax.lax.bitcast_convert_type(key, jnp.bfloat16)
  return gated.tile_scores(query, key, mask, main_limit=127.0)


def calibrate(path):
  events, _ = verify.discover(
    verify.DEFAULT_CAPTURE_ROOT, verify.RUNS, verify.DIRECTIONS
  )
  source_hashes = {}
  scores = {layout: {} for layout in LAYOUTS}
  for event in events:
    raw = verify.load_event(event)
    tensors = [raw[key] for key in ('query', 'key', 'mask')]
    name = event.record['metadata']['input_name']
    source_hashes[str(event.path)] = verify.sha256(event.path)
    for layout, scorer in [
      ('per-token', token._scores),
      ('per-thread', _thread_scores),
    ]:
      scores[layout].setdefault(name, []).append(
        tuple(map(np.asarray, scorer(*tensors)))
      )
  profiles = {}
  for layout, inputs in scores.items():
    profiles[layout] = {}
    for name, chunks in inputs.items():
      q, k = (np.concatenate(parts) for parts in zip(*chunks, strict=True))
      nq, nk = np.isfinite(q).sum(axis=-1), np.isfinite(k).sum(axis=-1)
      main = int((nq * nk).sum())
      cuts = {}
      for percentile in PERCENTILES:
        q_cut, k_cut = [
          float(np.float32(np.percentile(arr[np.isfinite(arr)], percentile)))
          if percentile
          else 0.0
          for arr in (q, k)
        ]
        q_dots = int(((q > q_cut).sum(axis=-1) * nk).sum())
        k_dots = int(((k > k_cut).sum(axis=-1) * nq).sum())
        cuts[percentile] = {
          'q_mse': q_cut,
          'k_mse': k_cut,
          'dots': main + q_dots + k_dots,
        }
      profiles[layout][name] = {
        'length': verify.RUNS[name].tokens,
        'main_dots': main,
        'cuts': cuts,
      }
  write_json(path, {'profiles': profiles, 'source_hashes': source_hashes})


def write_json(path, data):
  path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def replay(profile, layout, policy, output):
  cuts = {
    name: profile[name]['cuts'][str(percentile)] for name, percentile in policy.items()
  }
  for metric, env in [
    ('q_mse', token.kernel.Q_THRESHOLD_ENV),
    ('k_mse', token.kernel.K_THRESHOLD_ENV),
  ]:
    os.environ[env] = json.dumps(
      {profile[name]['length']: cut[metric] for name, cut in cuts.items()}
    )
  verify.main(
    [
      '--all',
      '--triangle_attention_kernel',
      LAYOUTS[layout],
      '--output-dir',
      str(output),
    ]
  )
  write_json(
    output / 'policy.json', {'layout': layout, 'percentile': policy, 'cuts': cuts}
  )


def assessed(folder, limits, expected_hashes, names):
  summary = json.loads((folder / 'run_summary.json').read_text())
  actual_hashes = summary['source_hashes_before']
  if (
    not summary['inputs_unchanged']
    or summary['failures']
    or 'groups' not in summary['accuracy_gate']
    or (summary['event_count'], summary['i_count'], summary['metric_rows'])
    != (30, 1300, 10400)
    or any(
      actual_hashes.get(path) != digest for path, digest in expected_hashes.items()
    )
  ):
    raise ValueError(f'Incomplete or mismatched replay in {folder}')
  rows = {name: [] for name in names}
  identities = set()
  with (folder / 'errors.csv').open(newline='') as handle:
    for row in csv.DictReader(handle):
      key = (*accuracy_gate.row_key(row), row['comparison'])
      if key in identities or int(row['nonfinite_count']):
        raise ValueError(f'Duplicate or nonfinite row in {folder}')
      identities.add(key)
      name = row['input']
      if row['comparison'] == accuracy_gate.CANDIDATE and name in rows:
        group = limits[name, row['direction'], row['mask_group']]
        ratios = [
          float(row[m]) / group[m]
          if group[m]
          else (0.0 if float(row[m]) == 0 else np.inf)
          for m in accuracy_gate.METRICS
          if row[m]
        ]
        rows[name].extend(ratios)
  if len(identities) != 10400:
    raise ValueError(f'Incomplete metrics in {folder}')
  scores = {name: np.array(values) for name, values in rows.items()}
  if (
    sum(np.count_nonzero(values > 1.0) for values in scores.values())
    != (summary['accuracy_gate']['violation_count'])
  ):
    raise ValueError(f'Original gate does not reproduce in {folder}')
  return scores


def summarize(root, profiles, source_hashes):
  baseline = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())
  limits = {}
  for group in baseline['groups']:
    worst = group['capture_worst']
    limits[group['input'], group['direction'], group['mask_group']] = {
      'relative_l2': min(0.01, 1.2 * worst['relative_l2']),
      'max_abs': 1.2 * worst['max_abs'],
    }
  previous = root.parent
  candidates = []
  for layout, source, prefix, percentiles in [
    ('per-token', 'sage2pp-tile-residual', 'p', (0, 1, 5, 20, 50, 80)),
    (
      'per-thread',
      'sage2pp-qk-per-thread-gated',
      'int8_first_order-p',
      (0, 20, 50, 80),
    ),
  ]:
    for p in percentiles:
      candidates.append(
        (layout, dict.fromkeys(verify.RUNS, p), previous / source / f'{prefix}{p}')
      )
  for folder in sorted(root.glob('*/p*')):
    if (folder / 'policy.json').exists():
      data = json.loads((folder / 'policy.json').read_text())
      candidates.append((data['layout'], data['percentile'], folder))
  results = []
  choices = {}
  for layout, policy, folder in candidates:
    scores = assessed(folder, limits, source_hashes, policy)
    for name, p in policy.items():
      info = profiles[layout][name]
      record = {
        'layout': layout,
        'input': name,
        'percentile': p,
        'max_error_ratio': float(max(scores[name])),
        'main_dots': info['main_dots'],
        'dots': info['cuts'][str(p)]['dots'],
        'replay': str(folder.resolve()),
      }
      for multiple in MULTIPLIERS:
        record[f'violations_{multiple:g}x'] = int((scores[name] > multiple).sum())
      results.append(record)
  for layout in LAYOUTS:
    choices[layout] = {}
    for multiple in MULTIPLIERS:
      choices[layout][str(multiple)] = {
        name: min(
          (
            row
            for row in results
            if row['layout'] == layout
            and row['input'] == name
            and not row[f'violations_{multiple:g}x']
          ),
          key=lambda row: (row['dots'], row['max_error_ratio']),
        )
        for name in verify.RUNS
      }
  with (root / 'sweep.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
  write_json(root / 'selected.json', choices)
  performance = []
  for layout, sweep in choices.items():
    for multiple, chosen in sweep.items():
      for name, row in chosen.items():
        # Each padded block is [128, 64] with a reduction dimension of 32.
        ops = row['dots'] * 2 * 128 * 64 * 32
        performance.append(
          {
            'layout': layout,
            'error_limit_multiplier': multiple,
            'input': name,
            'percentile': row['percentile'],
            'block_dots': row['dots'],
            'speedup_vs_bf16': 2 * row['main_dots'] / row['dots'],
            'a100_qk_us': ops / (624 * 1e6),
            'h100_qk_us': ops / (1978.9 * 1e6),
            'max_error_ratio_to_original_gate': row['max_error_ratio'],
            'violations_at_original_gate': row['violations_1x'],
          }
        )
  with (root / 'throughput.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(performance[0]))
    writer.writeheader()
    writer.writerows(performance)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--root', required=True, type=Path)
  commands = parser.add_subparsers(dest='command', required=True)
  commands.add_parser('calibrate')
  commands.add_parser('summarize')
  run = commands.add_parser('replay')
  run.add_argument('--layout', required=True, choices=LAYOUTS)
  policies = run.add_mutually_exclusive_group(required=True)
  policies.add_argument('--p', type=int, choices=PERCENTILES)
  policies.add_argument('--policy', type=json.loads)
  run.add_argument('--output', type=Path)
  args = parser.parse_args()
  path = args.root / 'profile.json'
  if args.command == 'calibrate':
    args.root.mkdir(parents=True, exist_ok=True)
    calibrate(path)
    return
  saved = json.loads(path.read_text())
  profiles = saved['profiles']
  if args.command == 'summarize':
    summarize(args.root, profiles, saved['source_hashes'])
  else:
    policy = (
      args.policy if args.policy is not None else dict.fromkeys(verify.RUNS, args.p)
    )
    p = policy.get('demo')
    if policy.keys() != verify.RUNS.keys() or any(
      value not in PERCENTILES for value in policy.values()
    ):
      parser.error('The replay needs one supported percentile for each frozen input')
    output = args.output or args.root / args.layout / f'p{p}'
    replay(profiles[args.layout], args.layout, policy, output)


if __name__ == '__main__':
  main()
