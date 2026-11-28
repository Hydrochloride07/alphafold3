#!/usr/bin/env python3
"""Experiment 2: can rows that drop a lot of probability mass still be approximated
by a cheap V summary?

Paired comparison on the *same* support set ``S_K`` of three outputs
    U          = sum_{k in S_K} p_k V_k
    U/(1-eps)  = U / retained_mass          (renormalise the retained mass)
    U+eps*mean = U + eps * mean(V_valid)    (compensate with a shared value mean)
with ``eps = 1 - retained_mass`` and ``mean(V_valid)`` computed once per
``(i, head)`` and shared across all queries ``j``.  ``eps = 0`` returns ``U``
exactly.  The tail's true weighted mean is ``(O - U)/eps``; the mean-compensation
error norm is exactly ``eps * ||mean(V) - tail_mean||``.

Both the FP64 ideal and the BF16 write-back (rounded through bfloat16) are
scored, because the gate compares BF16 kernel output against the FP64 reference.

Rows are produced with the exact FP64 reference semantics of ``verify.py`` and
graded with the frozen ``accuracy_baseline.json`` + ``accuracy_gate`` functions.
This is offline same-gate scoring: semantically equivalent to the frozen gate,
but not a JAX kernel invocation through ``verify.py --all``.  Use
``mod.triattn.topk_exp2_pv:attention`` for the formal full-shape candidate runs.

Auditable outputs (all in ``--output-dir``): ``capture_errors.csv`` (5,200 rows),
``candidate_errors.csv`` (5,200 x 36 configs, one row per (config, i, head)),
``gate_results.json`` (per-group thresholds + violations), ``eps_bin_stats.csv``
(input/direction/head/variant/K/method x eps bin quantiles), ``quality_to_output.csv``,
``tail_mean_distance.csv`` (raw and eps-scaled), ``worst_rows.csv``, ``sources.*``,
``run_summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]   # .../folding (features, analysis)
_AF3_ROOT = Path(__file__).resolve().parents[2]    # .../folding/alphafold3 (mod.*)
_HERE = Path(__file__).resolve().parent
for _entry in (str(_HERE), str(_AF3_ROOT), str(_REPO_ROOT)):
  if _entry not in sys.path:
    sys.path.insert(0, _entry)

import accuracy_gate  # noqa: E402
import topk_shared as S  # noqa: E402
import verify  # noqa: E402

METHODS = ('u', 'renorm', 'mean_comp')
VARIANTS = ('fp64_ideal', 'bf16_writeback')
BINS = S.EPS_BINS
BIN_HIS = tuple(b[1] for b in BINS)
ERROR_FIELDS = ('config', 'variant', 'k', 'method', 'input', 'direction', 'source_event',
                'i', 'head', 'mask_group', 'comparison', 'relative_l2', 'max_abs',
                'worst_query', 'worst_channel', 'nonfinite_count')


def bin_indices(eps):
  value = np.clip(np.asarray(eps, dtype=np.float64), 0.0, 1.0)
  return np.minimum(np.digitize(value, BIN_HIS, right=True), len(BINS) - 1)


def limit_table(baseline):
  table = {}
  for group in baseline['groups']:
    worst = group['capture_worst']
    table[(group['input'], group['direction'], group['mask_group'])] = dict(
        relative_l2=min(0.01, 1.2 * worst['relative_l2']),
        max_abs=1.2 * worst['max_abs'])
  return table


def stats_block(values):
  if not values:
    return dict(count=0, p50=None, p99=None, max=None, mean=None)
  arr = np.concatenate(values).astype(np.float64)
  if not arr.size:
    return dict(count=0, p50=None, p99=None, max=None, mean=None)
  return dict(count=int(arr.size), p50=float(np.quantile(arr, 0.5)),
              p99=float(np.quantile(arr, 0.99)), max=float(arr.max()),
              mean=float(arr.mean()))


class Store:
  """Accumulates per-row metrics keyed by (variant, K, method, input, direction, head)."""

  def __init__(self, ks, methods):
    self.ks = tuple(ks)
    self.methods = tuple(methods)
    self.rel = defaultdict(list)
    self.abs = defaultdict(list)
    self.eps = defaultdict(list)            # keyed by (K, input, direction, head)
    self.quality = defaultdict(lambda: {
        thr: dict(bad_quality=0, out_bad_maxabs=0, out_bad_rel=0, out_bad_either=0)
        for thr in ('0.5', '0.1')})
    self.undefined_rel = Counter()
    self.worst = {}
    self.tail_raw = defaultdict(list)
    self.tail_scaled = defaultdict(list)

  def add_rows(self, tag, group, rel, mabs, eps, limits, keep):
    key = tag + group   # (variant,K,method,input,direction,head)
    if keep.any():
      self.rel[key].append(rel[keep].astype(np.float32))
      self.abs[key].append(mabs[keep].astype(np.float32))
    self.undefined_rel[key] += int((~np.isfinite(rel) & keep).sum())
    out_max = (mabs > limits['max_abs']) & keep
    out_rel = ((~np.isfinite(rel)) | (rel > limits['relative_l2'])) & keep
    for thr in ('0.5', '0.1'):
      entry = self.quality[key][thr]
      qb = (eps > float(thr)) & keep
      entry['bad_quality'] += int(qb.sum())
      entry['out_bad_maxabs'] += int((out_max & qb).sum())
      entry['out_bad_rel'] += int((out_rel & qb).sum())
      entry['out_bad_either'] += int(((out_max | out_rel) & qb).sum())

  def record_worst(self, tag, group, rel, mabs, meta):
    key = tag + group
    finite = np.isfinite(rel)
    if not finite.any() and not np.isfinite(mabs).any():
      return
    scores = np.where(np.isfinite(mabs), mabs, np.inf)
    j = int(np.argmax(scores))
    if not np.isfinite(scores[j]):
      return
    current = self.worst.get(key)
    if current is None or scores[j] > current['max_abs']:
      self.worst[key] = dict(max_abs=float(mabs[j]),
                             relative_l2=(float(rel[j]) if np.isfinite(rel[j]) else None),
                             **meta, j=j)


def candidate_arrays(U, mass, shared_mean, has_keys):
  eps = 1.0 - mass
  safe = np.where(mass > 0.0, mass, 1.0)
  out = {
      'u': U.copy(),
      'renorm': U / safe[:, None],
      'mean_comp': U + eps[:, None] * shared_mean[None, :],
  }
  if not has_keys:
    for name in out:
      out[name] = np.broadcast_to(shared_mean, U.shape).copy()
  return out, eps


def process_head(o, h, geometry, store, limits, candidate_writer, capture_rows,
                 recon=False):
  meta = o['meta']
  valid = o['valid']
  seq_valid = geometry[0] if geometry is not None else valid
  n = len(valid)
  nvalid = int(valid.sum())
  name, direction, i = meta['input_name'], meta['direction'], meta['i']
  value_head = o['value'][:, h]
  shared_mean = S.valid_value_mean(value_head, valid)
  U_by_k = {k: np.zeros((n, value_head.shape[-1]), dtype=np.float64) for k in store.ks}
  mass_by_k = {k: np.zeros(n, dtype=np.float64) for k in store.ks}
  O = np.empty((n, value_head.shape[-1]), dtype=np.float64)
  if not nvalid:
    O[:] = shared_mean[None, :]  # all-masked i: whole-axis mean(V)
  else:
    for start, p_tile, tile_keys in S.iter_head_probabilities(
        o['query'][:, h], o['key'][:, h], o['bias'][h], valid, o['scale']):
      stop = start + p_tile.shape[0]
      v_keys = value_head[tile_keys].astype(np.float64)
      O[start:stop] = p_tile @ v_keys
      order = np.argsort(-p_tile, axis=-1, kind='stable')
      for k in store.ks:
        kk = min(k, nvalid)
        sel = order[:, :kk]
        pk = np.take_along_axis(p_tile, sel, axis=1)
        U_by_k[k][start:stop] = np.einsum('nk,nkc->nc', pk, v_keys[sel], optimize=True)
        mass_by_k[k][start:stop] = pk.sum(axis=1)
  if recon:
    ref = verify.reference_head(o['query'][:, h], o['key'][:, h], value_head,
                                o['bias'][h], valid, o['scale'])
    store_recon = getattr(store, 'recon', None)
    value = float(np.abs(O - ref).max())
    store.recon = max(store_recon or 0.0, value)
    store.recon_rows = getattr(store, 'recon_rows', 0) + n
  captured = o['captured'][:, h].astype(np.float32)
  cap_metrics = verify.metrics(O, captured)
  capture_rows.append(dict(
      input=name, direction=direction, source_event=str(o['event'].path), i=i, head=h,
      mask_group='has_keys' if nvalid else 'all_masked',
      comparison=accuracy_gate.CAPTURE, **cap_metrics))
  group = (name, direction, h)
  mask_group = 'has_keys' if nvalid else 'all_masked'
  lim = limits[(name, direction, mask_group)]
  keep_j = np.asarray(seq_valid, bool) & bool(nvalid)
  ref_l2 = np.linalg.norm(O, axis=1)
  for k in store.ks:
    outputs, eps = candidate_arrays(U_by_k[k], mass_by_k[k], shared_mean, nvalid > 0)
    store.eps[(k, name, direction, h)].append(eps[keep_j].astype(np.float32))
    if nvalid:
      tail = S.tail_mean(O, outputs['u'], eps)
      dist = np.linalg.norm(shared_mean[None, :] - tail, axis=1)
      store.tail_raw[(k, name, direction, h)].append(dist[keep_j])
      store.tail_scaled[(k, name, direction, h)].append((dist * eps)[keep_j])
    for method in store.methods:
      base = outputs[method]
      for variant in VARIANTS:
        cand = S.bf16_round(base) if variant == 'bf16_writeback' else base
        metrics = verify.metrics(O, cand)
        candidate_writer.writerow(dict(
            config=f'{variant}|k{k}|{method}', variant=variant, k=k, method=method,
            input=name, direction=direction, source_event=str(o['event'].path),
            i=i, head=h, mask_group=mask_group,
            comparison=accuracy_gate.CANDIDATE, **metrics))
        gap = np.abs(cand.astype(np.float64) - O)
        mabs = gap.max(axis=1)
        err_l2 = np.linalg.norm(gap, axis=1)
        rel = np.divide(err_l2, ref_l2, out=np.full(n, np.nan), where=ref_l2 > 0)
        store.add_rows((variant, k, method), group, rel, mabs, eps, lim, keep_j)
        store.record_worst((variant, k, method), group, rel, mabs,
                           dict(input=name, direction=direction, head=h, i=i))


def write_csv(path, rows, fieldnames=None):
  if not rows:
    path.write_text('')
    return
  fieldnames = fieldnames or list(rows[0])
  with path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--input', choices=tuple(verify.RUNS), action='append')
  parser.add_argument('--direction', choices=tuple(verify.DIRECTIONS), action='append')
  parser.add_argument('--k', type=int, nargs='+', default=list(S.KS))
  parser.add_argument('--method', choices=METHODS, action='append')
  parser.add_argument('--source', type=Path, default=S.FROZEN_CAPTURE_ROOT)
  parser.add_argument('--features', type=Path,
                      default=S.PROJECT_ROOT / 'data/af3_capture/features')
  parser.add_argument('--query-tile', type=int, default=S.QUERY_TILE)
  parser.add_argument('--gate-baseline', type=Path, default=S.FROZEN_ACCURACY_BASELINE)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--max-events', type=int, help='Limit events (smoke only)')
  parser.add_argument('--block', type=int, default=16)
  parser.add_argument('--recycle', type=int, default=10)
  parser.add_argument('--tag', default='full')
  args = parser.parse_args(argv)
  for k in args.k:
    if k < 1:
      parser.error('K must be positive')
  if (args.block, args.recycle) != (16, 10):
    parser.error('only the frozen r10/b16 captures are supported '
                 '(block=16, recycle=10); refusing unsupported range')
  ks = sorted(set(args.k))
  methods = tuple(args.method) if args.method else METHODS
  inputs = tuple(args.input) if args.input else tuple(verify.RUNS)
  directions = tuple(args.direction) if args.direction else tuple(verify.DIRECTIONS)
  output = args.output_dir.expanduser().resolve()
  output.mkdir(parents=True, exist_ok=False)
  source_root = args.source.expanduser().resolve()
  events, manifests = S.discover_events(source_root, inputs, directions)
  if args.max_events is not None:
    events = events[:args.max_events]
  frozen = source_root == S.FROZEN_CAPTURE_ROOT.resolve()
  baseline = json.loads(args.gate_baseline.read_text(encoding='utf-8'))
  limits = limit_table(baseline)
  from four_triattn_bias import feature_geometry
  geometry_cache = {}
  store = Store(ks, methods)
  configs = [(v, k, m) for v in VARIANTS for k in ks for m in methods]
  capture_rows = []
  # real before-hashes over every source npz + sidecar
  source_paths = []
  for event in events:
    source_paths.extend([event.path, event.path.with_suffix('.json')])
  before = {str(p): verify.sha256(p) for p in source_paths}
  t0 = time.time()
  with (output / 'candidate_errors.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=ERROR_FIELDS)
    writer.writeheader()
    for index, event in enumerate(events, 1):
      meta = event.record['metadata']
      name = meta['input_name']
      if name not in geometry_cache:
        geometry_cache[name] = feature_geometry(args.features, name, event.token_count)[0]
      raw = S.load_raw(event)
      q, k, v, bias = S.operands_from_raw(raw, meta)
      captured = verify.decode_bfloat16(raw['result'])
      count = len(event.indices)
      recon_locals = sorted({0, count // 3, 2 * count // 3, count - 1})
      for local, i in enumerate(event.indices):
        mask = np.asarray(raw['mask'][local, 0, 0])
        for h in range(4):
          o = dict(query=q[local], key=k[local], value=v[local], bias=bias, valid=mask,
                   scale=float(meta['scale']), captured=captured[local],
                   meta=dict(input_name=name, direction=meta['direction'], i=i),
                   event=event)
          process_head(o, h, geometry_cache[name], store, limits, writer,
                       capture_rows, recon=local in recon_locals)
      print(f'[{index}/{len(events)}] {event.path.name} {time.time()-t0:.0f}s', flush=True)
  after = {str(p): verify.sha256(p) for p in source_paths}
  inputs_unchanged = before == after
  write_csv(output / 'capture_errors.csv', capture_rows, ERROR_FIELDS[1:])
  # ---- per (input, direction, head, variant, K, method) eps-bin stats ----
  fine_rows = []
  for key in sorted(store.rel):
    variant, k, method, name, direction, head = key
    rel = np.concatenate(store.rel[key]) if store.rel[key] else np.array([])
    absv = np.concatenate(store.abs[key]) if store.abs[key] else np.array([])
    eps = np.concatenate(store.eps[(k, name, direction, head)])
    bins = bin_indices(eps)
    for b in range(len(BINS)):
      m = bins == b
      rel_b = rel[m & np.isfinite(rel)]
      abs_b = absv[m]
      row = dict(input=name, direction=direction, head=head, variant=variant, k=k,
                 method=method, eps_lo=BINS[b][0], eps_hi=BINS[b][1],
                 quality_rows=int(m.sum()))
      for prefix, arr in (('max_abs', abs_b), ('relative_l2', rel_b)):
        stats = stats_block([arr]) if arr.size else stats_block([])
        for nm, val in stats.items():
          row[f'{prefix}_{nm}'] = val
        if prefix == 'relative_l2':
          row['relative_l2_undefined'] = int(m.sum()) - int(rel_b.size)
      fine_rows.append(row)
  write_csv(output / 'eps_bin_stats.csv', fine_rows)
  # aggregate over input/direction/head (per config)
  per_config = defaultdict(lambda: {'rel': [], 'abs': [], 'eps': []})
  for key in sorted(store.rel):
    variant, k, method, name, direction, head = key
    per_config[(variant, k, method)]['rel'].append(
        np.concatenate(store.rel[key]) if store.rel[key] else np.array([]))
    per_config[(variant, k, method)]['abs'].append(
        np.concatenate(store.abs[key]) if store.abs[key] else np.array([]))
    per_config[(variant, k, method)]['eps'].append(
        np.concatenate(store.eps[(k, name, direction, head)]))
  agg_rows = []
  for variant in VARIANTS:
    for k in ks:
      for method in methods:
        data = per_config[(variant, k, method)]
        rel = np.concatenate(data['rel']); absv = np.concatenate(data['abs'])
        eps = np.concatenate(data['eps'])
        bins = bin_indices(eps)
        for b in range(len(BINS)):
          m = bins == b
          rel_b = rel[m & np.isfinite(rel)]; abs_b = absv[m]
          row = dict(variant=variant, k=k, method=method, eps_lo=BINS[b][0],
                     eps_hi=BINS[b][1], quality_rows=int(m.sum()))
          for prefix, arr in (('max_abs', abs_b), ('relative_l2', rel_b)):
            stats = stats_block([arr]) if arr.size else stats_block([])
            for nm, val in stats.items():
              row[f'{prefix}_{nm}'] = val
            if prefix == 'relative_l2':
              row['relative_l2_undefined'] = int(m.sum()) - int(rel_b.size)
          agg_rows.append(row)
  write_csv(output / 'eps_bin_stats_aggregate.csv', agg_rows)

  # ---- per (input, direction, head, config) quality-bad -> output-bad ----
  quality_rows, quality_agg = [], []
  qagg = defaultdict(lambda: {thr: dict(bad_quality=0, out_bad_maxabs=0, out_bad_rel=0,
                                        out_bad_either=0) for thr in ('0.5', '0.1')})
  for key in sorted(store.quality):
    variant, k, method, name, direction, head = key
    for thr in ('0.5', '0.1'):
      e = store.quality[key][thr]
      quality_rows.append(dict(
          input=name, direction=direction, head=head, variant=variant, k=k, method=method,
          quality_threshold=thr, quality_bad_rows=e['bad_quality'],
          out_bad_maxabs=e['out_bad_maxabs'], out_bad_rel_l2=e['out_bad_rel'],
          out_bad_either=e['out_bad_either'],
          frac_quality_bad_to_out_bad=(e['out_bad_either'] / e['bad_quality'])
          if e['bad_quality'] else None,
          undefined_relative_l2_rows=store.undefined_rel[key]))
      a = qagg[(variant, k, method)][thr]
      for field in ('bad_quality', 'out_bad_maxabs', 'out_bad_rel', 'out_bad_either'):
        a[field] += e[field]
  write_csv(output / 'quality_to_output.csv', quality_rows)
  for (variant, k, method), heat in sorted(qagg.items()):
    for thr in ('0.5', '0.1'):
      e = heat[thr]
      quality_agg.append(dict(
          variant=variant, k=k, method=method, quality_threshold=thr,
          quality_bad_rows=e['bad_quality'], out_bad_maxabs=e['out_bad_maxabs'],
          out_bad_rel_l2=e['out_bad_rel'], out_bad_either=e['out_bad_either'],
          frac_quality_bad_to_out_bad=(e['out_bad_either'] / e['bad_quality'])
          if e['bad_quality'] else None))
  write_csv(output / 'quality_to_output_aggregate.csv', quality_agg)
  # ---- worst rows ----
  worst_rows = []
  for key, w in sorted(store.worst.items()):
    variant, k, method, name, direction, head = key
    row = dict(w)
    row.update(variant=variant, k=k, method=method)
    worst_rows.append(row)
  write_csv(output / 'worst_rows.csv', worst_rows)
  # ---- tail mean distance (raw and eps-scaled), valid queries only ----
  tail_rows = []
  for (k, name, direction, head) in sorted(store.tail_raw):
    raw = np.concatenate(store.tail_raw[(k, name, direction, head)]) if store.tail_raw[(k, name, direction, head)] else np.array([])
    scaled = np.concatenate(store.tail_scaled[(k, name, direction, head)]) if store.tail_scaled[(k, name, direction, head)] else np.array([])
    tail_rows.append(dict(
        input=name, direction=direction, head=head, k=k, rows=int(raw.size),
        mean_tail_distance_p50=float(np.quantile(raw, 0.5)) if raw.size else None,
        mean_tail_distance_p99=float(np.quantile(raw, 0.99)) if raw.size else None,
        mean_tail_distance_max=float(raw.max()) if raw.size else None,
        compensation_error_norm_p50=float(np.quantile(scaled, 0.5)) if scaled.size else None,
        compensation_error_norm_p99=float(np.quantile(scaled, 0.99)) if scaled.size else None,
        compensation_error_norm_max=float(scaled.max()) if scaled.size else None))
  write_csv(output / 'tail_mean_distance.csv', tail_rows)
  # ---- formal gate via accuracy_gate.evaluate (per config) ----
  expected = S.expected_gate_keys(events, (accuracy_gate.CAPTURE, accuracy_gate.CANDIDATE))
  hashes = S.source_hashes(events)
  gate_results = {}
  candidate_by_config = defaultdict(list)
  config_by_key = {}
  with (output / 'candidate_errors.csv').open(newline='') as handle:
    for row in csv.DictReader(handle):
      row['i'] = int(row['i']); row['head'] = int(row['head'])
      row['relative_l2'] = None if row['relative_l2'] in ('', 'None') else float(row['relative_l2'])
      row['max_abs'] = None if row['max_abs'] in ('', 'None') else float(row['max_abs'])
      row['worst_query'] = int(row['worst_query']); row['worst_channel'] = int(row['worst_channel'])
      row['nonfinite_count'] = int(row['nonfinite_count'])
      candidate_by_config[row['config']].append(row)
  group_violations = defaultdict(dict)
  for tag in configs:
    label = f'{tag[0]}|k{tag[1]}|{tag[2]}'
    rows = capture_rows + candidate_by_config[label]
    reasons = accuracy_gate.integrity_errors(
        rows, expected, failures=[], inputs_unchanged=inputs_unchanged) if frozen else [
            'gate requires the frozen capture root']
    if reasons:
      gate_results[label] = dict(status='failed', passed=False, reasons=reasons,
                                 violation_count=None)
      continue
    gate = accuracy_gate.evaluate(rows, hashes, baseline)
    gate_results[label] = dict(
        status=gate['status'], passed=gate['passed'],
        violation_count=gate['violation_count'],
        failing_groups=[dict(input=g['input'], direction=g['direction'],
                             mask_group=g['mask_group'], thresholds=g['thresholds'],
                             violation_count=len(g['violations']),
                             worst_rel_l2=(g['metrics']['relative_l2']['worst'] or {}).get('relative_l2'),
                             worst_max_abs=(g['metrics']['max_abs']['worst'] or {}).get('max_abs'))
                        for g in gate['groups'] if not g['passed']],
        groups=[dict(input=g['input'], direction=g['direction'], mask_group=g['mask_group'],
                     thresholds=g['thresholds'], violation_count=len(g['violations']),
                     passed=g['passed']) for g in gate['groups']])
    for g in gate['groups']:
      group_violations[(tag[0], tag[1], tag[2])][(g['input'], g['direction'], g['mask_group'])] = len(g['violations'])
  (output / 'gate_results.json').write_text(
      json.dumps(gate_results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  # ---- compensation rescue per (input, direction, mask_group) ----
  rescue_rows = []
  for variant in VARIANTS:
    for k in ks:
      base = group_violations.get((variant, k, 'u'), {})
      for group_key in sorted(base):
        for method in methods:
          value = group_violations.get((variant, k, method), {}).get(group_key)
          rescue_rows.append(dict(
              input=group_key[0], direction=group_key[1], mask_group=group_key[2],
              variant=variant, k=k, method=method, u_gate_violations=base.get(group_key),
              gate_violations=value,
              rescued_from_u=(None if value is None or base.get(group_key) is None
                              else int(base[group_key] - value)),
              rescues_to_zero=(value == 0) if value is not None else None))
  write_csv(output / 'compensation_rescue.csv', rescue_rows)
  # ---- coverage ----
  coverage = defaultdict(Counter)
  for row in capture_rows:
    coverage[(row['input'], row['direction'], row['mask_group'])]['capture_rows'] += 1
  first_config = configs[0]
  for row in candidate_by_config[f'{first_config[0]}|k{first_config[1]}|{first_config[2]}']:
    coverage[(row['input'], row['direction'], row['mask_group'])]['candidate_rows_per_config'] += 1
  coverage_rows = [dict(input=k[0], direction=k[1], mask_group=k[2],
                        candidate_configs=len(configs), **v)
                   for k, v in sorted(coverage.items())]
  write_csv(output / 'coverage.csv', coverage_rows)
  # ---- curves ----
  from topk_exp2_plot import plot_curves
  plot_curves(output / 'curves.png', agg_rows, quality_agg, ks, methods)
  # ---- sources + summary ----
  src_rows = []
  for event in events:
    m = event.record['metadata']
    rel = event.path.relative_to(source_root).as_posix()
    src_rows.append(dict(
        input=m['input_name'], direction=m['direction'], block=m['layer'] + 1,
        recycle=m['recycle'], seed=m['seed'], tokens=event.token_count,
        stored_i=len(event.indices), source=rel,
        sha256=before[str(event.path)], sidecar_sha256=before[str(event.path.with_suffix('.json'))]))
  write_csv(output / 'sources.csv', src_rows)
  (output / 'sources.json').write_text(
      json.dumps(dict(capture_root=str(source_root), accuracy_baseline=str(args.gate_baseline),
                      baseline_sha256=verify.sha256(args.gate_baseline), events=src_rows),
                 indent=2, allow_nan=False) + '\n')
  passed = sum(1 for value in gate_results.values() if value.get('passed'))
  summary = dict(
      experiment=2, tag=args.tag, owner='worker2', methods=list(methods), ks=ks,
      variants=list(VARIANTS), eps_bins=[list(b) for b in BINS],
      quality_bad_eps=S.QUALITY_BAD_EPS, quality_bad_eps_sensitive=S.QUALITY_BAD_EPS_SENSITIVE,
      reference='NumPy FP64 stable softmax over full valid keys; O=sum_k p_k V_k; '
                'all-masked i -> broadcast whole-axis mean(V)',
      scoring='offline same-gate scoring; semantic-equivalent replay of the frozen gate; '
              'formal kernel path is mod.triattn.topk_exp2_pv:attention',
      capture_root=str(source_root), features=str(args.features), query_tile=args.query_tile,
      event_count=len(events), i_count=sum(len(e.indices) for e in events),
      candidate_rows=len(candidate_by_config[f'{configs[0][0]}|k{configs[0][1]}|{configs[0][2]}']),
      capture_rows=len(capture_rows),
      configs=len(configs), inputs_unchanged=inputs_unchanged,
      source_hashes_before=before, source_hashes_after=after,
      full_k_reconstruction_max_abs=getattr(store, 'recon', None),
      full_k_reconstruction_rows=getattr(store, 'recon_rows', 0),
      coverage=dict(Counter(f'{e.record["metadata"]["input_name"]}/'
                            f'{e.record["metadata"]["direction"]}' for e in events)),
      gate_results={name: value['status'] for name, value in gate_results.items()},
      gate_passing_configs=passed,
      environment=dict(platform=platform.platform(), python=sys.version,
                       numpy=np.__version__, cpu_count=os.cpu_count(),
                       variables={n: v for n, v in os.environ.items() if n in {
                           'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'JAX_PLATFORMS'}}),
      runtime_seconds=round(time.time() - t0, 1))
  (output / 'run_summary.json').write_text(
      json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  print(f'{len(capture_rows)} capture rows, {summary["candidate_rows"]} candidate rows/config, '
        f'{passed}/{len(gate_results)} gate-passing, inputs_unchanged={inputs_unchanged}, '
        f'{summary["runtime_seconds"]}s', flush=True)
  print(f'wrote {output}', flush=True)
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
