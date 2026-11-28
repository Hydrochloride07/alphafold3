#!/usr/bin/env python3
"""Experiment 5: is a hard row's difficulty explained by the retained ratio K/n?

On the *same* real rows this CLI sweeps absolute K (1/4/8/16/32/64) and retained
ratios (2%/5%/10%/20%/50%, truncated by ``ceil(rho*n)``) and records the actual
``K/n``.  Per (input, direction, head) it reports the dropped-mass ``eps``
P50/P99/max, the counts of rows dropping more than half (``eps>0.5``) and more
than a tenth (``eps>0.1``), the per-row ``K95/n`` and ``K99/n``, and, for the
three experiment-2 outputs (``U``, ``U/(1-eps)``, ``U+eps*mean(V)``), both the
FP64-ideal and the BF16-writeback output error plus a groupwise formal-gate
score.

The frozen FP64 reference semantics, the frozen ``accuracy_baseline.json`` and
the groupwise ``accuracy_gate.evaluate`` are reused through the read-only shared
core ``topk_shared.py`` (owner: worker 2).  For every (i, head) the descending
support order and the cumulative support-set PV are computed once and reused
across every absolute and ratio budget and every output method.

Quality statistics cover valid query rows only; padding queries and all-masked
rows are excluded from quality, but the output replay keeps every query position,
the full shape and mask, and uses the whole-key-axis ``mean(V)`` for all-masked
rows.  This is a diagnostic budget sweep: it does not replace a real kernel
acceptance run.

Length and identity are bound in this frozen snapshot, so curves can start a
budget policy but cannot identify a causal length effect.  Truncating keys
changes the softmax denominator and is reported only as a subsequent artefact.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
  sys.path.insert(0, str(_HERE))

import accuracy_gate  # noqa: E402
import topk_shared as shared  # noqa: E402
import verify  # noqa: E402


def _decode_operands(raw, meta, local):
  """BF16-decoded operands for one stored ``i`` using frozen verify semantics.

  Decode the selected local index with the same primitives used by the
  shared core, retaining the complete query/key bias axes.
  """
  q, k, v = (verify.decode_bfloat16(raw[name])[local] for name in verify.QKV)
  # broadcast bias is [1, H, N, N]; keep the per-head [N, N] (query, key) matrix.
  bias = verify.decode_bfloat16(raw['bias'])[0]
  mask = np.asarray(raw['mask'][local, 0, 0])
  return dict(query=q, key=k, value=v, bias=bias, mask=mask,
              scale=float(meta['scale']), i=None, input=meta['input_name'],
              direction=meta['direction'])


ABS_KS = (1, 4, 8, 16, 32, 64)
RHOS = (0.02, 0.05, 0.1, 0.2, 0.5)
METHODS = ('U', 'renorm', 'mean_comp')
ROUNDINGS = ('fp64', 'bf16')
SUPPORTED_RECYCLE = 10
SUPPORTED_BLOCK = 16
QUERY_TILE = 64
CAPTURE = accuracy_gate.CAPTURE
CANDIDATE = accuracy_gate.CANDIDATE
DEFAULT_TMP = _HERE.parents[1] / 'tmp' / 'topk-exp5'
DEFAULT_RESULTS = (
    Path(__file__).resolve().parents[3]
    / 'analysis' / 'triattn' / 'results' / 'topk-five' / 'exp5'
)


def ceil_ratio(rho, n):
  """``ceil(rho*n)`` clamped to ``[1, n]`` (deterministic integer ceiling)."""
  return max(1, min(n, int(math.ceil(rho * n - 1e-9))))


def budgets_for(nvalid):
  """Ordered budget list for a valid-key count ``nvalid`` (K clamped to n)."""
  budgets = []
  for K in ABS_KS:
    budgets.append(dict(kind='absolute', label=f'K={K}', target=int(K),
                        k=min(int(K), nvalid) if nvalid else 0))
  for rho in RHOS:
    budgets.append(dict(kind='ratio', label=f'rho={rho}', target=float(rho),
                        k=ceil_ratio(rho, nvalid) if nvalid else 0))
  return budgets


def new_acc():
  return dict(gap_sq=0.0, ref_sq=0.0, max_abs=-1.0, worst_row=-1,
              worst_col=-1, nonfinite=0)


def update_acc(acc, reference, candidate):
  """Accumulate whole-array metrics with ``verify.metrics`` semantics."""
  cand = np.asarray(candidate, dtype=np.float64)
  ref = np.asarray(reference, dtype=np.float64)
  nonfinite = ~np.isfinite(cand)
  if nonfinite.any():
    acc['nonfinite'] += int(np.count_nonzero(nonfinite))
  gap = np.where(nonfinite, 0.0, np.abs(cand - ref))
  if gap.size:
    row, col = np.unravel_index(int(np.argmax(gap)), gap.shape)
    peak = float(gap[row, col])
    if peak > acc['max_abs']:
      acc['max_abs'] = peak
      acc['worst_row'] = int(row)
      acc['worst_col'] = int(col)
  acc['gap_sq'] += float(np.einsum('ij,ij->', gap, gap))
  acc['ref_sq'] += float(np.einsum('ij,ij->', ref, ref))


def finalize_acc(acc):
  if acc['nonfinite']:
    return dict(relative_l2=None, max_abs=None, worst_query=None,
                worst_channel=None, nonfinite_count=acc['nonfinite'])
  if acc['ref_sq'] > 0.0:
    relative_l2 = math.sqrt(acc['gap_sq']) / math.sqrt(acc['ref_sq'])
  else:
    relative_l2 = 0.0 if acc['gap_sq'] == 0.0 else None
  return dict(relative_l2=relative_l2, max_abs=max(acc['max_abs'], 0.0),
              worst_query=acc['worst_row'], worst_channel=acc['worst_col'],
              nonfinite_count=0)


def quantiles(values):
  if not len(values):
    return dict(p50=None, p99=None, max=None, mean=None)
  arr = np.asarray(values, dtype=np.float64)
  return dict(p50=float(np.percentile(arr, 50)),
              p99=float(np.percentile(arr, 99)),
              max=float(arr.max()), mean=float(arr.mean()))


def make_plot(path, title, xlabel, ylabel, series):
  """Minimal PNG line plot via PIL (matplotlib is unavailable in this venv)."""
  from PIL import Image, ImageDraw
  width, height, margin = 760, 480, 70
  img = Image.new('RGB', (width, height), 'white')
  draw = ImageDraw.Draw(img)
  draw.rectangle([margin, margin, width - margin, height - margin], outline='black')
  xs = [x for s in series for x in s['x']]
  ys = [y for s in series for y in s['y'] if y is not None]
  if not xs or not ys:
    img.save(path)
    return
  xmin, xmax = min(xs), max(xs)
  if xmax == xmin:
    xmax = xmin + 1.0
  ymin, ymax = min(ys), max(ys)
  if ymax == ymin:
    ymax = ymin + 1.0

  def tx(x):
    return margin + (x - xmin) / (xmax - xmin) * (width - 2 * margin)

  def ty(y):
    return height - margin - (y - ymin) / (ymax - ymin) * (height - 2 * margin)

  palette = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'black',
             'magenta', 'teal']
  for i, s in enumerate(series):
    color = palette[i % len(palette)]
    pts = [(tx(x), ty(y)) for x, y in zip(s['x'], s['y']) if y is not None]
    if len(pts) > 1:
      draw.line(pts, fill=color, width=2)
    for px, py in pts:
      draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)
    draw.text((margin + 8, margin + 8 + 13 * i), s['label'], fill=color)
  draw.text((margin, height - margin + 24), xlabel, fill='black')
  draw.text((6, margin - 22), ylabel, fill='black')
  draw.text((margin + 8, 8), title, fill='black')
  img.save(path)


def parse_args(argv=None):
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--capture-root', type=Path,
                      default=shared.FROZEN_CAPTURE_ROOT)
  parser.add_argument('--input', default='all',
                      choices=('theta', 'beta', 'demo', 'all'))
  parser.add_argument('--direction', default='all',
                      choices=('starting', 'ending', 'all'))
  parser.add_argument('--block', type=int, default=SUPPORTED_BLOCK)
  parser.add_argument('--recycle', type=int, default=SUPPORTED_RECYCLE)
  parser.add_argument('--source-block', type=int, default=None)
  parser.add_argument('--source-recycle', type=int, default=None)
  parser.add_argument('--k', nargs='+', type=int, default=list(ABS_KS),
                      help='Absolute key budgets (default: 1 4 8 16 32 64).')
  parser.add_argument('--rho', nargs='+', type=float, default=list(RHOS),
                      help='Retained ratios (default: 0.02 0.05 0.1 0.2 0.5).')
  parser.add_argument('--output-dir', type=Path, default=DEFAULT_RESULTS)
  parser.add_argument('--tmp-dir', type=Path, default=DEFAULT_TMP)
  parser.add_argument('--limit-i', type=int, default=None,
                      help='Diagnostic only: cap stored i per event (smoke test).')
  parser.add_argument('--skip-gate', action='store_true',
                      help='Skip groupwise formal-gate scoring (diagnostics).')
  parser.add_argument('--gate-only', action='store_true',
                      help='Re-score the dumped candidate/capture rows without '
                           'recomputing the support sets (uses --tmp-dir dumps).')
  return parser.parse_args(argv)


def gate_only(args):
  """Re-score previously dumped rows with the frozen baseline (no recompute)."""
  validate_args(args)
  output = args.output_dir.expanduser().resolve()
  tmp = args.tmp_dir.expanduser().resolve()
  output.mkdir(parents=True, exist_ok=True)
  cand_path = tmp / 'candidate_rows.jsonl'
  cap_path = tmp / 'capture_rows.jsonl'
  accum = {}
  for line in cand_path.open(encoding='utf-8'):
    row = json.loads(line)
    accum.setdefault((row['budget_label'], row['method'], row['rounding']),
                     []).append(row)
  capture_rows = [json.loads(line) for line in cap_path.open(encoding='utf-8')]
  coverage = {}
  for row in capture_rows:
    key = f"{row['input']}/{row['direction']}/{row['mask_group']}"
    coverage[key] = coverage.get(key, 0) + 1
  names = tuple(verify.RUNS) if args.input == 'all' else (args.input,)
  directions = (tuple(verify.DIRECTIONS) if args.direction == 'all'
                else (args.direction,))
  events, _ = shared.discover_events(shared.FROZEN_CAPTURE_ROOT, names,
                                     directions)
  log_file = (tmp / 'gate_only.log').open('a', encoding='utf-8')
  log = lambda m: (print(m, flush=True), log_file.write(m + '\n'),
                   log_file.flush())
  summary = write_gate_summary(output, accum, capture_rows, events, log)
  log(f'exp5 gate-only: scored {len(summary)} entries into {output}')
  log_file.close()


def validate_args(args):
  global ABS_KS, RHOS
  if args.block != SUPPORTED_BLOCK or args.recycle != SUPPORTED_RECYCLE:
    raise SystemExit(
        f'Refusing: the frozen snapshot only covers recycle={SUPPORTED_RECYCLE} '
        f'block={SUPPORTED_BLOCK} (requested recycle={args.recycle} '
        f'block={args.block}).')
  source_block = args.block if args.source_block is None else args.source_block
  source_recycle = (args.recycle if args.source_recycle is None
                    else args.source_recycle)
  if (source_block, source_recycle) != (args.block, args.recycle):
    raise SystemExit(
        'Refusing: this frozen snapshot has no earlier source recycle/block; '
        '--source-block/--source-recycle must equal the target (recycle=10, '
        'block=16).')
  if min(args.k) < 1:
    raise SystemExit('Refusing: absolute K must be >= 1.')
  if not all(0.0 < rho <= 1.0 for rho in args.rho):
    raise SystemExit('Refusing: ratios must satisfy 0 < rho <= 1.')
  ABS_KS = tuple(sorted(set(args.k)))
  RHOS = tuple(args.rho)


def head_outputs_tiled(p, value_valid, order, nvalid, kmax, budgets, mean_v):
  """Return per-budget ``(U, renorm, mean_comp, eps)`` tiled over queries.

  The FP64 support-set PV is accumulated once up to ``kmax`` and sliced per
  budget, so absolute and ratio budgets share the ordering and the PV work.
  """
  n = p.shape[0]
  out = {b['label']: dict(U=np.zeros((n, 32)), renorm=np.zeros((n, 32)),
                          mean_comp=np.zeros((n, 32)), eps=np.ones(n))
         for b in budgets}
  for start in range(0, n, QUERY_TILE):
    stop = min(start + QUERY_TILE, n)
    if nvalid and kmax:
      ord_tile = order[start:stop]
      sorted_p = np.take_along_axis(p[start:stop], ord_tile, axis=1)
      cum_mass = np.cumsum(sorted_p, axis=1)
      pv = sorted_p[:, :, None] * value_valid[ord_tile]
      np.cumsum(pv, axis=1, out=pv)
    for b in budgets:
      kk = b['k']
      if nvalid and kk:
        U_tile = pv[:, kk - 1, :]
        mass = cum_mass[:, kk - 1]
      else:
        U_tile = np.zeros((stop - start, 32))
        mass = np.zeros(stop - start)
      eps = 1.0 - mass
      safe = np.where(mass > 0.0, mass, 1.0)
      o = out[b['label']]
      o['U'][start:stop] = U_tile
      o['renorm'][start:stop] = U_tile / safe[:, None]
      o['mean_comp'][start:stop] = (U_tile + eps[:, None] * mean_v[None, :]
                                    if mean_v is not None else U_tile)
      o['eps'][start:stop] = eps
  return out


def process_head(accum, capture_rows, quality, k95, k99, raw_result, local,
                 p, value_valid, order, nvalid, kmax, budgets, reference, mask,
                 name, direction, i, h, mask_group, event, fallback_mean=None):
  """Accumulate capture/candidate metrics and quality for one (i, head)."""
  n = p.shape[0]
  mean_v = value_valid.mean(axis=0, dtype=np.float64) if nvalid else None
  outputs = head_outputs_tiled(p, value_valid, order, nvalid, kmax, budgets,
                               mean_v)
  if not nvalid and fallback_mean is not None:
    # Gate contract for an all-masked i: the whole-key-axis broadcast mean(V).
    for label in outputs:
      for method in METHODS:
        outputs[label][method] = np.broadcast_to(
            fallback_mean[None, :], (n, 32)).copy()
  # Per-head per-method/rounding accumulators (also stored as gate rows).
  per_head = {}
  for label in outputs:
    for method in METHODS:
      for rounding in ROUNDINGS:
        per_head[(label, method, rounding)] = new_acc()
  for label, o in outputs.items():
    for method in METHODS:
      raw = o[method]
      for rounding in ROUNDINGS:
        cand = raw if rounding == 'fp64' else shared.bf16_round(raw)
        update_acc(per_head[(label, method, rounding)], reference, cand)
  for key, la in per_head.items():
    label, method, rounding = key
    node = accum.setdefault(key, [])
    row = dict(input=name, direction=direction, source_event=str(event.path),
               i=i, head=h, mask_group=mask_group, comparison=CANDIDATE,
               budget_label=label, method=method, rounding=rounding,
               gap_sq=la['gap_sq'], ref_sq=la['ref_sq'], max_abs=la['max_abs'],
               worst_row=la['worst_row'], worst_col=la['worst_col'],
               nonfinite=la['nonfinite'])
    node.append(row)

  # Capture comparison: stored output vs the same FP64 reference.
  captured = verify.decode_bfloat16(raw_result)[local, :, h]
  cacc = new_acc()
  update_acc(cacc, reference, captured)
  capture_rows.append(dict(
      input=name, direction=direction, source_event=str(event.path), i=i,
      head=h, mask_group=mask_group, comparison=CAPTURE, **finalize_acc(cacc)))

  # Quality statistics (valid query rows only).
  if nvalid and kmax:
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    idx95 = np.argmax(cum >= 0.95, axis=1) + 1
    idx99 = np.argmax(cum >= 0.99, axis=1) + 1
    for b in budgets:
      kk = b['k']
      mass = cum[:, kk - 1] if kk else np.zeros(n)
      key = (name, direction, h, b['kind'], b['label'], kk, nvalid)
      quality.setdefault(key, []).append((1.0 - mass)[mask])
      k95.setdefault(key, []).append((idx95 / nvalid)[mask])
      k99.setdefault(key, []).append((idx99 / nvalid)[mask])


def run(args):
  validate_args(args)
  names = tuple(verify.RUNS) if args.input == 'all' else (args.input,)
  directions = (tuple(verify.DIRECTIONS) if args.direction == 'all'
                else (args.direction,))
  root = args.capture_root.expanduser().resolve(strict=True)
  output = args.output_dir.expanduser().resolve()
  tmp = args.tmp_dir.expanduser().resolve()
  if output.is_relative_to(root) or root.is_relative_to(output):
    raise SystemExit('Refusing: output and capture directories must be separate.')
  tmp.mkdir(parents=True, exist_ok=True)
  output.mkdir(parents=True, exist_ok=True)
  log_file = (tmp / 'run.log').open('a', encoding='utf-8')

  def log(message):
    print(message, flush=True)
    log_file.write(message + '\n')
    log_file.flush()

  events, manifests = shared.discover_events(root, names, directions)
  log(f'exp5: {len(events)} events from {root} (inputs={names}, dirs={directions})')

  # Real before/after SHA-256 over every target npz *and* its sidecar JSON.
  def hash_targets():
    digests = {}
    for e in events:
      digests[e.path.relative_to(root).as_posix()] = verify.sha256(e.path)
      digests[e.path.with_suffix('.json').relative_to(root).as_posix()] = \
          e.record_digest
    return digests

  hashes_before = hash_targets()

  accum = {}
  quality = {}
  k95, k99 = {}, {}
  capture_rows = []
  sources = {}
  coverage = {}
  budgets_by_n = {}

  cand_dump = (tmp / 'candidate_rows.jsonl').open('w', encoding='utf-8')
  cap_dump = (tmp / 'capture_rows.jsonl').open('w', encoding='utf-8')

  def flush_rows():
    for rows in accum.values():
      for row in rows:
        cand_dump.write(json.dumps(row) + '\n')
    for row in capture_rows:
      cap_dump.write(json.dumps(row) + '\n')
    cand_dump.flush()
    cap_dump.flush()

  for index, event in enumerate(events, 1):
    meta = event.record['metadata']
    name, direction = meta['input_name'], meta['direction']
    scale = float(meta['scale'])
    raw = shared.load_raw(event)
    sources[event.path.relative_to(root).as_posix()] = {
        'npz': verify.sha256(event.path), 'json': event.record_digest}
    for local, i in enumerate(event.indices):
      if args.limit_i and local >= args.limit_i:
        break
      operands = _decode_operands(raw, meta, local)
      mask = operands['mask']
      keys = shared.valid_keys(mask)
      nvalid = int(keys.size)
      budgets = budgets_by_n.setdefault(nvalid, budgets_for(nvalid))
      kmax = max((b['k'] for b in budgets), default=0)
      q, k, v, bias_all = (operands['query'], operands['key'],
                           operands['value'], operands['bias'])
      n = q.shape[0]
      mask_group = 'has_keys' if nvalid else 'all_masked'
      key_cov = f'{name}/{direction}/{mask_group}'
      coverage[key_cov] = coverage.get(key_cov, 0) + 1
      for h in range(q.shape[-2]):
        if nvalid:
          p, _ = shared.head_probabilities(q[:, h], k[:, h], bias_all[h], mask,
                                           scale)
          value_valid = v[keys, h].astype(np.float64)
          reference = shared.reference_output(p, value_valid)
          order = shared.support_order(p)
        else:
          p = np.zeros((n, 0))
          value_valid = np.zeros((0, 32))
          reference = np.broadcast_to(
              v[:, h].mean(axis=0, dtype=np.float64), (n, 32)).copy()
          order = np.zeros((n, 0), dtype=np.int64)
        fallback = (v[:, h].mean(axis=0, dtype=np.float64)
                    if not nvalid else None)
        process_head(accum, capture_rows, quality, k95, k99, raw['result'],
                     local, p, value_valid, order, nvalid, kmax, budgets,
                     reference, mask, name, direction, i, h, mask_group, event,
                     fallback_mean=fallback)
    del raw
    log(f'exp5: [{index}/{len(events)}] {event.path.name} '
        f'({len(event.indices)} i)')

  flush_rows()
  cand_dump.close()
  cap_dump.close()
  hashes_after = hash_targets()
  inputs_unchanged = hashes_before == hashes_after
  changed = sorted(p for p in set(hashes_before) | set(hashes_after)
                   if hashes_before.get(p) != hashes_after.get(p))
  hash_report = dict(
      inputs_unchanged=inputs_unchanged, changed=changed,
      hash_keys=len(hashes_before), npz_files=len(events),
      sidecar_files=len(events),
      before=hashes_before, after=hashes_after,
      targets=sorted({e.path.relative_to(root).as_posix() for e in events}),
      sidecars=sorted({e.path.with_suffix('.json').relative_to(root).as_posix()
                       for e in events}),
      note='SHA-256 of every target npz and its sidecar JSON, before and after.')
  (tmp / 'hash_check.json').write_text(
      json.dumps(hash_report, indent=2, allow_nan=False) + '\n',
      encoding='utf-8')
  (output / 'hash_check.json').write_text(
      json.dumps(hash_report, indent=2, allow_nan=False) + '\n',
      encoding='utf-8')
  log(f'exp5: inputs_unchanged={inputs_unchanged} '
      f'({len(hashes_before)} npz + {len(events)} sidecar hashed twice)')
  log('exp5: support sets computed; writing results')
  write_outputs(output, accum, capture_rows, quality, k95, k99, sources,
                coverage, events, names, directions, skip_gate=args.skip_gate,
                log=log, hash_report=hash_report)
  log_file.close()


def _accumulate_rows(rows, key_fn):
  groups = {}
  for row in rows:
    key = key_fn(row)
    g = groups.setdefault(key, new_acc())
    g['gap_sq'] += row['gap_sq']
    g['ref_sq'] += row['ref_sq']
    g['nonfinite'] += row['nonfinite']
    if row['max_abs'] > g['max_abs']:
      g['max_abs'] = row['max_abs']
      g['worst_row'] = row['worst_row']
      g['worst_col'] = row['worst_col']
  return groups


def write_gate_summary(output, accum, capture_rows, events, log,
                       hashes=None, inputs_unchanged=True):
  """Score every (budget, method, rounding) against the frozen baseline.

  ``hashes`` are the real before/after event hashes (npz + sidecar) used both
  for the ``inputs_unchanged`` integrity check and the frozen baseline check.
  """
  capture_dicts = list(capture_rows)
  expected = shared.expected_gate_keys(events, comparisons=(CAPTURE, CANDIDATE))
  if hashes is None:
    hashes = shared.source_hashes(events)
  gate_summary = {}
  for (label, method, rounding), rows in sorted(accum.items()):
    combined = capture_dicts + [acc_gate_row(r) for r in rows]
    unique = len({(r['input'], r['direction'], r['source_event'], r['i'],
                   r['head'], r['comparison']) for r in combined})
    reasons = accuracy_gate.integrity_errors(
        combined, expected, failures=[], inputs_unchanged=inputs_unchanged)
    entry = dict(budget_label=label, method=method, rounding=rounding,
                 rows=len(combined), unique=unique, integrity_reasons=reasons)
    try:
      result = shared.evaluate_gate(combined, hashes)
      entry.update(
          status=result['status'], passed=result['passed'],
          violation_count=result['violation_count'],
          groups=[dict(input=gr['input'], direction=gr['direction'],
                       mask_group=gr['mask_group'], passed=gr['passed'],
                       thresholds=gr['thresholds'],
                       worst_relative_l2=gr['metrics']['relative_l2']['worst'],
                       worst_max_abs=gr['metrics']['max_abs']['worst'],
                       violations=len(gr['violations']))
                  for gr in result['groups']])
    except (KeyError, ValueError, TypeError) as exc:
      entry.update(status='failed', passed=False, error=str(exc))
    gate_summary[f'{label}|{method}|{rounding}'] = entry
  (output / 'gate_summary.json').write_text(
      json.dumps(gate_summary, indent=2, allow_nan=False) + '\n',
      encoding='utf-8')
  return gate_summary


def write_outputs(output, accum, capture_rows, quality, k95, k99, sources,
                  coverage, events, names, directions, skip_gate, log,
                  hash_report=None):
  # quality.csv
  quality_rows = []
  for key, lists in sorted(quality.items()):
    name, direction, h, kind, label, kk, nvalid = key
    eps = np.concatenate(lists) if lists else np.zeros(0)
    stats = quantiles(eps)
    quality_rows.append(dict(
        input=name, direction=direction, head=h, budget_kind=kind,
        budget_label=label, k_target=float(label.split('=')[1]), k_actual=kk,
        n_valid_keys=nvalid, k_over_n=(kk / nvalid if nvalid else None),
        rows=int(eps.size), eps_p50=stats['p50'], eps_p99=stats['p99'],
        eps_max=stats['max'], eps_mean=stats['mean'],
        count_eps_gt_0p5=int((eps > 0.5).sum()),
        frac_eps_gt_0p5=float((eps > 0.5).mean()) if eps.size else None,
        count_eps_gt_0p1=int((eps > 0.1).sum()),
        frac_eps_gt_0p1=float((eps > 0.1).mean()) if eps.size else None))
  write_csv(output / 'quality.csv', quality_rows)

  # key_budget_ks.csv
  ks_rows = []
  for store, tag in ((k95, 'k95'), (k99, 'k99')):
    for key, lists in sorted(store.items()):
      name, direction, h, kind, label, kk, nvalid = key
      vals = np.concatenate(lists) if lists else np.zeros(0)
      stats = quantiles(vals)
      ks_rows.append(dict(
          input=name, direction=direction, head=h, budget_kind=kind,
          budget_label=label, k_actual=kk, n_valid_keys=nvalid, metric=tag,
          rows=int(vals.size), p50=stats['p50'], p99=stats['p99'],
          max=stats['max'], mean=stats['mean']))
  write_csv(output / 'key_budget_ks.csv', ks_rows)

  # output_errors.csv (per budget/method/rounding, whole-scope worst rel-L2)
  group_rows = []
  for (label, method, rounding), rows in sorted(accum.items()):
    g = _accumulate_rows(rows, lambda r: 'all').get('all')
    metrics = finalize_acc(g)
    group_rows.append(dict(
        budget_label=label, method=method, rounding=rounding,
        n_head_rows=len(rows), relative_l2_pooled=metrics['relative_l2'],
        max_abs_worst=metrics['max_abs'],
        nonfinite_count=metrics['nonfinite_count']))
  write_csv(output / 'output_errors.csv', group_rows)

  # output_errors_by_head.csv
  head_rows = []
  for (label, method, rounding), rows in sorted(accum.items()):
    grouped = _accumulate_rows(
        rows, lambda r: (r['input'], r['direction'], r['head']))
    for (name, direction, h), g in sorted(grouped.items()):
      metrics = finalize_acc(g)
      head_rows.append(dict(
          budget_label=label, method=method, rounding=rounding, input=name,
          direction=direction, head=h, rows=sum(
              1 for r in rows if (r['input'], r['direction'], r['head'])
              == (name, direction, h)),
          relative_l2_pooled=metrics['relative_l2'],
          max_abs_worst=metrics['max_abs'],
          nonfinite_count=metrics['nonfinite_count']))
  write_csv(output / 'output_errors_by_head.csv', head_rows)

  # Per-config full 10400-record error audit (capture 5200 + candidate 5200).
  errors_dir = output / 'errors'
  errors_dir.mkdir(parents=True, exist_ok=True)
  audit_fields = ('input', 'direction', 'source_event', 'i', 'head',
                  'mask_group', 'comparison', 'relative_l2', 'max_abs',
                  'worst_query', 'worst_channel', 'nonfinite_count')

  def audit_row(row):
    out = {k: row.get(k) for k in audit_fields}
    out['source_event'] = Path(row['source_event']).name
    return out

  audit_index = []
  for (label, method, rounding), rows in sorted(accum.items()):
    name = f'{label}__{method}__{rounding}'.replace('/', '_')
    combined = [audit_row(r) for r in capture_rows] + \
        [audit_row(acc_gate_row(r)) for r in rows]
    expected_records = 2 * len(capture_rows)
    assert len(combined) == expected_records, (name, len(combined))
    write_csv(errors_dir / f'{name}.csv', combined)
    audit_index.append(dict(config=f'{label}|{method}|{rounding}',
                            file=f'errors/{name}.csv', records=len(combined)))
  (errors_dir / 'index.json').write_text(
      json.dumps(audit_index, indent=2, allow_nan=False) + '\n',
      encoding='utf-8')

  # gate_summary.json (groupwise formal gate, diagnostic)
  expected = shared.expected_gate_keys(events, comparisons=(CAPTURE, CANDIDATE))
  gate_summary = ({} if skip_gate else write_gate_summary(
      output, accum, capture_rows, events, log,
      hashes=(hash_report['before'] if hash_report else None),
      inputs_unchanged=(hash_report['inputs_unchanged']
                        if hash_report else True)))

  (output / 'sources.json').write_text(
      json.dumps(dict(capture_root=str(shared.FROZEN_CAPTURE_ROOT),
                      files=sources), indent=2, allow_nan=False) + '\n',
      encoding='utf-8')
  (output / 'coverage.json').write_text(
      json.dumps(dict(events=len(events), inputs=list(names),
                      directions=list(directions), per_group=coverage,
                      capture_rows=len(capture_rows),
                      expected_gate_rows=len(expected)), indent=2,
                 allow_nan=False) + '\n', encoding='utf-8')

  # tail_gap.csv (beta vs demo paired by direction/head/budget)
  qindex = {(r['input'], r['direction'], r['head'], r['budget_kind'],
             r['budget_label']): r for r in quality_rows}
  seen = []
  for r in quality_rows:
    item = (r['budget_kind'], r['budget_label'])
    if item not in seen:
      seen.append(item)
  tail_rows = []
  for direction in directions:
    if direction not in ('starting', 'ending'):
      continue
    for h in range(4):
      for kind, label in seen:
        beta = qindex.get(('beta', direction, h, kind, label))
        demo = qindex.get(('demo', direction, h, kind, label))
        if not beta or not demo:
          continue
        tail_rows.append(dict(
            direction=direction, head=h, budget_kind=kind, budget_label=label,
            beta_k_actual=beta['k_actual'], demo_k_actual=demo['k_actual'],
            beta_n=beta['n_valid_keys'], demo_n=demo['n_valid_keys'],
            beta_eps_p99=beta['eps_p99'], demo_eps_p99=demo['eps_p99'],
            gap_p99=(None if beta['eps_p99'] is None or demo['eps_p99'] is None
                     else demo['eps_p99'] - beta['eps_p99']),
            beta_eps_max=beta['eps_max'], demo_eps_max=demo['eps_max'],
            gap_max=(None if beta['eps_max'] is None or demo['eps_max'] is None
                     else demo['eps_max'] - beta['eps_max']),
            beta_frac_gt_0p5=beta['frac_eps_gt_0p5'],
            demo_frac_gt_0p5=demo['frac_eps_gt_0p5']))
  write_csv(output / 'tail_gap.csv', tail_rows)

  def quality_series(kind, metric):
    out = []
    for name in names:
      pts = {}
      for r in quality_rows:
        if r['input'] == name and r['budget_kind'] == kind:
          x = r['k_actual'] if kind == 'absolute' else r['k_over_n']
          pts.setdefault(x, []).append(r[metric])
      xs = sorted(pts)
      ys = [float(np.mean([v for v in pts[x] if v is not None]))
            if any(v is not None for v in pts[x]) else None for x in xs]
      out.append(dict(label=name, x=xs, y=ys))
    return out

  make_plot(output / 'curve_quality_absolute.png', 'eps P99 vs absolute K',
            'K', 'eps P99', quality_series('absolute', 'eps_p99'))
  make_plot(output / 'curve_quality_ratio.png', 'eps P99 vs retained ratio K/n',
            'K/n', 'eps P99', quality_series('ratio', 'eps_p99'))
  make_plot(output / 'curve_badrate_ratio.png', 'frac eps>0.5 vs ratio K/n',
            'K/n', 'frac(eps>0.5)', quality_series('ratio', 'frac_eps_gt_0p5'))

  def output_series(kind, rounding):
    prefix = 'K=' if kind == 'absolute' else 'rho='
    out = []
    for method in METHODS:
      pts = {}
      for r in group_rows:
        if (r['method'] == method and r['rounding'] == rounding
            and r['budget_label'].startswith(prefix)):
          pts[float(r['budget_label'].split('=')[1])] = r['relative_l2_pooled']
      xs = sorted(pts)
      out.append(dict(label=method, x=xs, y=[pts[x] for x in xs]))
    return out

  make_plot(output / 'curve_output_absolute_fp64.png',
            'output rel-L2 vs absolute K (FP64 ideal)', 'K', 'rel L2',
            output_series('absolute', 'fp64'))
  make_plot(output / 'curve_output_absolute_bf16.png',
            'output rel-L2 vs absolute K (BF16 writeback)', 'K', 'rel L2',
            output_series('absolute', 'bf16'))
  make_plot(output / 'curve_output_ratio_fp64.png',
            'output rel-L2 vs ratio (FP64 ideal)', 'rho', 'rel L2',
            output_series('ratio', 'fp64'))
  make_plot(output / 'curve_output_ratio_bf16.png',
            'output rel-L2 vs ratio (BF16 writeback)', 'rho', 'rel L2',
            output_series('ratio', 'bf16'))

  summary = dict(
      experiment='exp5',
      description='absolute-K vs retained-ratio budget sweep on frozen rows',
      environment=dict(platform=platform.platform(), python=sys.version,
                       numpy=np.__version__,
                       variables={k: v for k, v in os.environ.items()
                                  if k in ('OPENBLAS_NUM_THREADS',
                                           'OMP_NUM_THREADS')}),
      inputs=list(names), directions=list(directions),
      absolute_ks=list(ABS_KS), ratios=list(RHOS), methods=list(METHODS),
      roundings=list(ROUNDINGS), events=len(events),
      capture_rows=len(capture_rows), quality_groups=len(quality_rows),
      note=('Diagnostic budget sweep; not a kernel acceptance. Length and '
            'identity are bound to the snapshot inputs; truncating keys changes '
            'the softmax denominator. Output replay keeps all query positions '
            'and uses whole-axis mean(V) for all-masked rows.'),
      rerun=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" '
             '.venv/bin/python -B tests/triattn/topk_exp5.py --input all '
             f'--direction all \\\n  --output-dir {output}'),
  )
  (output / 'run_summary.json').write_text(
      json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  log(f'exp5: wrote {len(group_rows)} output groups, {len(quality_rows)} '
      f'quality rows, {len(gate_summary)} gate entries to {output}')


RAW_ACC_KEYS = ('gap_sq', 'ref_sq', 'max_abs', 'worst_row', 'worst_col',
                'nonfinite', 'budget_label', 'method', 'rounding')


def acc_gate_row(row):
  """Turn a raw accumulator row into a finalized gate-compatible metric row."""
  out = {k: v for k, v in row.items() if k not in RAW_ACC_KEYS}
  out.update(finalize_acc(row))
  return out


def write_csv(path, rows):
  with path.open('w', newline='') as handle:
    if not rows:
      handle.write('')
      return
    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
  _args = parse_args()
  if _args.gate_only:
    gate_only(_args)
    raise SystemExit(0)
  raise SystemExit(run(_args))
