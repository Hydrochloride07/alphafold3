#!/usr/bin/env python3
"""Inspect gate misses and isolate the final BF16 cast on the frozen events."""

import argparse
from collections import defaultdict
import csv
from functools import partial
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import verify

from mod.triattn import sageattention2pp_tile_residual as tile


def _before_cast(kernel_spec):
  @partial(jax.jit, static_argnames=('scale',))
  def run(query, key, value, bias, mask, *, scale):
    q, k, v, b = (
        jax.lax.bitcast_convert_type(tensor, jnp.bfloat16).astype(jnp.float32)
        for tensor in (query, key, value, bias)
    )
    return verify.triangle_attention.attention(
        q, k, v, bias=b, mask=mask, scale=scale, implementation='xla', kernel_spec=kernel_spec,
    )
  return run


def _configure_thresholds(folder):
  path = folder / 'thresholds.json'
  cutoffs = json.loads(path.read_text()) if path.is_file() else {}
  for name, key in ((tile.Q_THRESHOLD_ENV, 'q_mse'), (tile.K_THRESHOLD_ENV, 'k_mse')):
    os.environ[name] = json.dumps(cutoffs.get(key, 0))


def _reference(raw, i, head, scale):
  q, k, v = (verify.decode_bfloat16(raw[name][i, :, head]) for name in verify.QKV)
  bias = verify.decode_bfloat16(raw['bias'][0, head])
  return verify.reference_head(q, k, v, bias, raw['mask'][i, 0, 0], scale)


def _inspect(summary, event_map, label, folder):
  kernel_spec = summary['candidate']['name']
  source_file = Path(summary['candidate']['module_file'])
  if verify.sha256(source_file) != summary['candidate']['source_sha256']:
    raise ValueError(f'{label}: the recorded kernel source has changed')
  misses = defaultdict(list)
  for group in summary['accuracy_gate']['groups']:
    for item in group['violations']:
      row, metric = item['row'], item['metric']
      misses[Path(row['source_event']).resolve()].append((row, metric, group['thresholds'][metric]))

  _configure_thresholds(folder)
  before_cast = _before_cast(kernel_spec)
  original = verify.make_replayer('xla', kernel_spec)
  for path, items in sorted(misses.items()):
    event = event_map[path]
    if verify.sha256(path) != summary['source_hashes_before'][str(path)]:
      raise ValueError(f'{label}: the recorded capture has changed')
    raw = verify.load_event(event)
    scale = float(event.record['metadata']['scale'])
    args = {name: raw[name] for name in (*verify.QKV, 'bias', 'mask')}
    before = np.asarray(before_cast(**args, scale=scale), dtype=np.float32)
    after = np.asarray(original(**args, scale=scale), dtype=np.float32)
    references = {}
    for row, metric, threshold in items:
      i_global, head = row['i'], row['head']
      i = event.indices.index(i_global)
      slot = (i, slice(None), head)
      if (i, head) not in references:
        references[i, head] = _reference(raw, i, head, scale)
      reference = references[i, head]
      final_error = verify.metrics(reference, after[slot])[metric]
      if not np.isclose(final_error, row[metric], rtol=1e-7, atol=1e-10):
        raise ValueError(f'{label}: could not reproduce {row["direction"]} {i_global}/{head}/{metric}')
      precast_error = verify.metrics(reference, before[slot])[metric]
      recast = before[slot].astype(ml_dtypes.bfloat16).astype(np.float32)
      oracle = reference.astype(ml_dtypes.bfloat16).astype(np.float32)
      peak = row['worst_query'], row['worst_channel']
      yield dict(
          run=label, input=row['input'], direction=row['direction'], i=i_global, head=head,
          query=peak[0], channel=peak[1], metric=metric, threshold=threshold,
          observed=final_error, over_by=final_error - threshold,
          observed_to_threshold=final_error / threshold, precast_error=precast_error,
          recast_mismatched_elements=int(np.count_nonzero(recast != after[slot])),
          oracle_bf16_error=verify.metrics(reference, oracle)[metric],
          fp64_value_at_peak=float(reference[peak]), fp32_value_at_peak=float(before[slot][peak]),
          bf16_value_at_peak=float(after[slot][peak]), oracle_bf16_at_peak=float(oracle[peak]),
      )


def _write(path, rows):
  with path.open('x', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('previous_results', type=Path, nargs='+')
  args = parser.parse_args()

  events, _ = verify.discover(verify.DEFAULT_CAPTURE_ROOT, verify.RUNS, verify.DIRECTIONS)
  event_map = {event.path.resolve(): event for event in events}
  details, summaries = [], []
  for root in args.previous_results:
    for path in sorted(root.rglob('run_summary.json')):
      summary = json.loads(path.read_text())
      gate = summary.get('accuracy_gate', {})
      if gate.get('scope') != 'full' or not 0 < gate.get('violation_count', 0) < 20:
        continue
      label = str(Path(root.name) / path.parent.relative_to(root))
      violations = list(_inspect(summary, event_map, label, path.parent))
      if len(violations) != gate['violation_count']:
        raise ValueError(f'{label}: violation count differs from the saved summary')
      details.extend(violations)
      summaries.append(dict(
          run=label, violations=len(violations),
          relative_l2=sum(v['metric'] == 'relative_l2' for v in violations),
          max_abs=sum(v['metric'] == 'max_abs' for v in violations),
          precast_within_limit=sum(v['precast_error'] <= v['threshold'] for v in violations),
          recast_matches_full_head=sum(v['recast_mismatched_elements'] == 0 for v in violations),
          biggest_ratio=max(v['observed_to_threshold'] for v in violations),
      ))
      print(f'{label}: {len(violations)} violations reproduced', flush=True)
  if not details:
    parser.error('No frozen full replay had between 1 and 19 violations')
  args.output.mkdir(parents=True, exist_ok=False)
  _write(args.output / 'violations.csv', details)
  _write(args.output / 'summary.csv', summaries)


if __name__ == '__main__':
  main()
