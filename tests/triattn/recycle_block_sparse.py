"""Run FP64 maps, historical tile selection and the original triangle attention gate."""

import argparse
import csv
import json
import time
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import recycle_sparse_data as data
import recycle_sparse_scan as scan
import verify
from four_triattn_bias import FEATURE_ROOT, write_csv
from tile_residual_token_replay import CAPTURES

from alphafold3.model.components import triangle_attention
from mod.triattn import recycle_block_sparse as kernel
from mod.triattn import sageattention2pp_qk_per_thread_gated as baseline

SPEC = 'mod.triattn.recycle_block_sparse:'


def read_csv(path):
  with path.open(newline='') as f:
    return list(csv.DictReader(f))


def choose(args):
  rows = read_csv(args.development / 'heads.csv')
  history = [r for r in rows if r['strategy'] == 'history']
  observed = {
    (
      r['input'],
      int(r['block']),
      r['direction'],
      int(r['prior']),
      int(r['target']),
      int(r['q_tile']),
      int(r['k_tile']),
    )
    for r in history
  }
  expected = {('beta', b, d, 0, 5, 128, 64) for b in (1, 4, 8) for d in verify.DIRECTIONS}
  if observed != expected:
    raise ValueError('Selection requires the preregistered beta b1/b4/b8 r0→5 development split')
  table = []
  for e in sorted({float(r['epsilon']) for r in history}):
    group = [r for r in history if float(r['epsilon']) == e]
    coverage = {(r['block'], r['direction'], r['i'], r['head']) for r in group}
    if len(coverage) != 384 or len(group) != len(coverage):
      raise ValueError('Incomplete or duplicate development i/head rows')
    table.append(
      {
        'epsilon': e,
        'skipped': sum(int(r['skipped']) for r in group),
        'valid_tiles': sum(int(r['valid_tiles']) for r in group),
        'violations': sum(int(r['bf16_violations']) for r in group),
      }
    )
  choice = max(
    (r for r in table if r['violations'] == 0), key=lambda r: (r['skipped'], -r['epsilon'])
  )
  data.write_json(
    args.output,
    {
      'epsilon': choice['epsilon'],
      'q_tile': 128,
      'k_tile': 64,
      'method': 'FP64 tile deletion rounded to BF16; beta frozen bounds',
      'dev_heads_sha256': verify.sha256(args.development / 'heads.csv'),
      'dev_captures_sha256': verify.sha256(args.development / 'captures.csv'),
      'development': table,
    },
  )
  print('Locked', choice, flush=True)


def freeze(args):
  if args.prior is None or args.prior >= args.recycle:
    raise ValueError('Freeze requires a strict earlier recycle')
  if args.choice:
    choice = json.loads(args.choice.read_text())
    if tuple(args.shape) != (choice['q_tile'], choice['k_tile']):
      raise ValueError('Freeze shape differs from the locked configuration')
    eps = choice['epsilon']
  else:
    if len(args.epsilon) != 1:
      raise ValueError('Specify a locked --choice or a single --epsilon')
    eps = args.epsilon[0]
  qt, kt = args.shape
  entries = []
  start = time.perf_counter()
  source_rows = {}
  feature = None
  for block in args.blocks:
    for direction in args.direction:
      group = data.sources(args.capture_root, args.input, block, args.prior, direction)
      for src, i, h, geo, feature, mask, scale, bias, q, k in data.contexts(
        group, args.feature_root, prior=True
      ):
        masks, _ = scan.masks_for_head(q, k, bias, mask, scale, geo[0], qt, kt, [eps])
        if not mask.any():
          continue
        m = src.event.record['metadata']
        source_rows[src.relative] = src.provenance()
        entries.append(
          {
            'i': i,
            'head': h,
            'direction': direction,
            'block': block,
            'source': src.relative,
            'start': m['chunk_start'],
            'end': m['chunk_end'],
            'sampled_i': m.get('sampled_i'),
            'scale': scale,
            'key_mask': data.packed(mask),
            'drop': data.packed(masks[0]),
            'skipped': int(masks.sum()),
            'tokens': len(q),
          }
        )
  if not entries:
    raise ValueError('No usable earlier i/head positions')
  entries.sort(key=lambda r: (r['block'], r['direction'], r['i'], r['head']))
  data.write_json(
    args.output,
    {
      'input': args.input,
      'seed': 1,
      'prior': args.prior,
      'target': args.recycle,
      'epsilon': eps,
      'q_tile': qt,
      'k_tile': kt,
      'choice_sha256': verify.sha256(args.choice) if args.choice else None,
      'sources': source_rows,
      'feature': feature,
      'entries': entries,
    },
  )
  packed_bytes = sum(len(r['drop']) // 2 for r in entries)
  print(
    f'{len(entries)} entries, {packed_bytes} packed bytes, '
    f'{sum(r["skipped"] for r in entries)} deletes, {time.perf_counter() - start:.3f} s offline'
  )


def _gate_runner(spec, qt, kt):
  @partial(jax.jit, static_argnames=('scale',))
  def run(query, key, value, bias, mask, keep, *, scale):
    q, k, v, b = (jax.lax.bitcast_convert_type(x, jnp.bfloat16) for x in (query, key, value, bias))
    token = kernel.replay_mask.set((keep, qt, kt))
    try:
      return triangle_attention.attention(
        q, k, v, bias=b, mask=mask, scale=scale, implementation='xla', kernel_spec=spec
      )
    finally:
      kernel.replay_mask.reset(token)

  return run


def read_policy(path):
  if path is None:
    return None, {}
  policy = json.loads(path.read_text())
  if policy['target'] <= policy['prior']:
    raise ValueError('Masks require earlier recycle')
  table = {}
  for row in policy['entries']:
    key = row['block'], row['direction'], row['i'], row['head']
    if key in table:
      raise ValueError(f'Duplicate historical mask {key}')
    table[key] = row
  return policy, table


def event_deletions(event, raw, policy, table, qt, kt):
  m = event.record['metadata']
  batch, n, heads, _ = raw['query'].shape
  nq, nk = (n + qt - 1) // qt, (n + kt - 1) // kt
  drop = np.zeros((batch, heads, nq, nk), bool)
  found = set()
  if policy is None or (m['input_name'], m['seed'], m['recycle']) != (
    policy['input'],
    policy['seed'],
    policy['target'],
  ):
    return drop, found
  valid = raw['mask'][:, 0, 0]
  for local, i in enumerate(event.indices):
    active = np.bincount(np.flatnonzero(valid[local]) // kt, minlength=nk) > 0
    for h in range(heads):
      key = m['layer'] + 1, m['direction'], i, h
      row = table.get(key)
      if row is None:
        continue
      expected = (
        row['tokens'],
        row['start'],
        row['end'],
        row['sampled_i'],
        row['scale'],
        row['key_mask'],
      )
      observed = (
        n,
        m['chunk_start'],
        m['chunk_end'],
        m.get('sampled_i'),
        m['scale'],
        data.packed(valid[local]),
      )
      if expected != observed:
        raise ValueError(f'Historical mask layout mismatch at {key}')
      deleted = data.unpacked(row['drop'], (nq, nk))
      if (
        not np.all((~deleted & active).any(axis=-1))
        or np.any(deleted & ~active)
        or int(deleted.sum()) != row['skipped']
      ):
        raise ValueError(f'Invalid historical deletion at {key}')
      drop[local, h] = deleted
      found.add(key)
  return drop, found


def gate(args):
  policy, table = read_policy(args.policy)
  qt, kt = (policy['q_tile'], policy['k_tile']) if policy else args.shape
  if args.arithmetic == 'int8' and (qt, kt) != (128, 64):
    raise ValueError('INT8 verification uses Q128 x K64')

  spec = SPEC + ('attention' if args.arithmetic == 'int8' else 'attention_float')
  compiled = _gate_runner(spec, qt, kt)
  replay = verify.replay
  counts = []
  matched = set()

  def with_mask(event, _run):
    m = event.record['metadata']
    raw = verify.load_event(event)
    valid = raw['mask'][:, 0, 0]
    _, n, heads, _ = raw['query'].shape
    drop, found = event_deletions(event, raw, policy, table, qt, kt)
    matched.update(found)
    nq, nk = drop.shape[-2:]
    actual_queries = np.minimum(qt, n - np.arange(nq) * qt)
    for local, i in enumerate(event.indices):
      nkeys = int(valid[local].sum())
      key_counts = np.bincount(np.flatnonzero(valid[local]) // kt, minlength=nk)
      active = key_counts > 0
      for h in range(heads):
        key = m['layer'] + 1, m['direction'], i, h
        skipped = int(drop[local, h].sum())
        visits = active & ~drop[local, h]
        useful = int((visits * key_counts * actual_queries[:, None]).sum())
        padded_slots = int(visits.sum() * min(qt, n) * kt)
        counts.append(
          {
            'input': m['input_name'],
            'direction': m['direction'],
            'i': i,
            'head': h,
            'source_event': str(event.path),
            'key_count': nkeys,
            'path': 'sparse'
            if skipped
            else ('matched_dense' if key in found else 'dense_fallback'),
            'qk_tiles': int(visits.sum()),
            'pv_tiles': int(visits.sum()),
            'skipped': skipped,
            'int8_main_dots': int(visits.sum()) if args.arithmetic == 'int8' else 0,
            'int8_compensation_dots': 2 * int(visits.sum()) if args.arithmetic == 'int8' else 0,
            'compensation_only_skips': 0,
            'floating_mean_correction_dots': int(visits.sum()) if args.arithmetic == 'int8' else 0,
            'dense_tiles': nq * int(active.sum()),
            'padded_pairs': padded_slots,
            'key_or_shape_padding_pairs': padded_slots - useful,
          }
        )

    def bound(**inputs):
      return compiled(**inputs, keep=~drop)

    yield from replay(event, bound)

  with patch.object(verify, 'replay', with_mask):
    status = verify.main(
      [
        '--all',
        '--capture-root',
        str(args.capture_root),
        '--triangle_attention_kernel',
        spec,
        '--output-dir',
        str(args.output),
        '--visualize',
      ]
    )
  if set(table) != matched:
    raise ValueError(f'{len(set(table) - matched)} frozen masks did not match a gate event')
  write_csv(args.output / 'tile-counts.csv', counts)
  metrics = {
    (r['source_event'], int(r['i']), int(r['head'])): r
    for r in read_csv(args.output / 'errors.csv')
    if r['comparison'] == verify.CANDIDATE
  }
  summary = json.loads((args.output / 'run_summary.json').read_text())
  failed = {
    (x['row']['source_event'], x['row']['i'], x['row']['head'])
    for group in summary['accuracy_gate'].get('groups', [])
    for x in group['violations']
  }
  grouped = {}
  for row in counts:
    key = row['source_event'], row['i'], row['head']
    if key not in metrics:
      continue
    counter = grouped.setdefault((row['input'], row['direction'], row['path']), Counter())
    counter.update(
      {
        k: row[k]
        for k in (
          'qk_tiles',
          'pv_tiles',
          'skipped',
          'dense_tiles',
          'int8_compensation_dots',
          'padded_pairs',
          'key_or_shape_padding_pairs',
        )
      }
    )
    counter['records'] += 1
    counter['failed_records'] += key in failed
  data.write_json(
    args.output / 'execution.json',
    {
      'policy_sha256': verify.sha256(args.policy) if policy else None,
      'arithmetic': args.arithmetic,
      'q_tile': qt,
      'k_tile': kt,
      'matched': len(matched),
      'masked_payload_bytes': sum(len(row['drop']) // 2 for row in table.values()),
      'counts': 'Analytic launch model validated against compiled branch counters by check',
      'groups': [
        dict(input=k[0], direction=k[1], path=k[2], **value) for k, value in sorted(grouped.items())
      ],
    },
  )
  return status


def paired(args):
  """Compare actual writeback and count live tile visits for changed events."""
  policy, table = read_policy(args.policy)
  qt, kt = policy['q_tile'], policy['k_tile']
  events, _ = verify.discover(args.capture_root, [policy['input']], verify.DIRECTIONS)
  frozen = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())['source_hashes']

  @partial(jax.jit, static_argnames=('scale', 'int8'))
  def run(query, key, value, bias, mask, keep, *, scale, int8):
    q, k, v, b = (jax.lax.bitcast_convert_type(x, jnp.bfloat16) for x in (query, key, value, bias))
    return kernel.apply_with_counts(
      query=q,
      key=k,
      value=v,
      bias=b,
      mask=mask,
      scale=scale,
      keep_tiles=keep,
      q_tile=qt,
      k_tile=kt,
      int8=int8,
    )

  args.output.mkdir(parents=True, exist_ok=False)
  rows, counts = [], []
  matched = set()
  for event in events:
    source = event.path.relative_to(args.capture_root).as_posix()
    if verify.sha256(event.path) != frozen[source]:
      raise ValueError(f'Frozen event SHA256 mismatch: {event.path}')
    raw = verify.load_event(event)
    drop, found = event_deletions(event, raw, policy, table, qt, kt)
    matched.update(found)
    if not drop.any():
      continue
    changed = drop.any(axis=(-1, -2))
    valid = raw['mask'][:, 0, 0]
    padded = np.pad(valid, ((0, 0), (0, -valid.shape[1] % kt)))
    active = padded.reshape(len(valid), -1, kt).any(axis=-1)[:, None, None, :]
    meta = event.record['metadata']
    inputs = {k: raw[k] for k in (*verify.QKV, 'bias', 'mask')}
    for int8 in (False, True):
      full, all_visits = [
        np.asarray(x)
        for x in run(**inputs, keep=np.ones_like(drop), scale=meta['scale'], int8=int8)
      ]
      output, visits = [
        np.asarray(x) for x in run(**inputs, keep=~drop, scale=meta['scale'], int8=int8)
      ]
      np.testing.assert_array_equal(visits, (active & ~drop).sum(axis=-1))
      np.testing.assert_array_equal(all_visits - visits, drop.sum(axis=-1))
      np.testing.assert_array_equal(
        output.transpose(0, 2, 1, 3)[~changed], full.transpose(0, 2, 1, 3)[~changed]
      )
      arithmetic = 'int8' if int8 else 'float'
      counts.append(
        {
          'arithmetic': arithmetic,
          'source': source,
          'compiled_dense_qk_pv_tiles': int(all_visits.sum()),
          'compiled_sparse_qk_pv_tiles': int(visits.sum()),
          'whole_tiles_skipped': int(drop.sum()),
        }
      )
      for local, h in np.argwhere(changed):
        ix = (local, slice(None), h)
        rows.append(
          dict(
            arithmetic=arithmetic,
            source=source,
            direction=meta['direction'],
            i=event.indices[local],
            head=int(h),
            tiles=int(drop[local, h].sum()),
            **verify.metrics(full[ix].astype(np.float64), output[ix]),
          )
        )
  if matched != table.keys():
    raise ValueError('Paired replay did not cover the historical mask table')
  if not rows:
    raise ValueError('Paired replay requires at least one actual deletion')
  write_csv(args.output / 'paired-output.csv', rows)
  write_csv(args.output / 'compiled-visits.csv', counts)


def check(args):
  rng = np.random.default_rng(5314)
  n, h, d = 134, 2, 32
  q, k, v = [rng.normal(size=(3, n, h, d)).astype(np.float32) for _ in range(3)]
  b = rng.normal(size=(1, h, n, n)).astype(np.float32)
  mask = np.ones((3, 1, 1, n), bool)
  mask[0, ..., 31:97] = False
  mask[1] = False
  keep = np.ones((3, h, 2, 3), bool)
  keep[0, 0, 0, 0] = False
  keep[0, 1, 1, 2] = False
  keep[2, 1, 0, :2] = False
  keep[2, 0, 1, :] = False  # malformed live mask recovers the dense path
  kwargs = {'q_tile': 128, 'k_tile': 64, 'scale': d**-0.5}
  args.output.mkdir(parents=True, exist_ok=False)
  summary = {}
  for int8 in (False, True):

    def apply(q, k, v, b, m, keep, int8=int8):
      return kernel.apply_with_counts(
        query=q, key=k, value=v, bias=b, mask=m, keep_tiles=keep, int8=int8, **kwargs
      )

    compiled = jax.jit(apply)
    actual, visits = map(np.asarray, compiled(q, k, v, b, mask, keep))
    hlo = str(compiled.lower(q, k, v, b, mask, keep).compiler_ir('stablehlo'))
    hlo_path = args.output / ('int8.mlir' if int8 else 'float.mlir')
    hlo_path.write_text(hlo)
    expected_visits = np.zeros_like(visits)
    expected = np.empty_like(actual)
    for i in range(len(q)):
      for head in range(h):
        for qi in range(2):
          sl = slice(128 * qi, min(n, 128 * (qi + 1)))
          selected = mask[i, 0, 0] & keep[i, head, qi][np.arange(n) // 64]
          if not selected.any():
            selected = mask[i, 0, 0]
          expected_visits[i, head, qi] = np.unique(np.flatnonzero(selected) // 64).size
          values = v[i, :, head].astype(np.float64)
          if selected.any():
            logits = q[i, sl, head].astype(np.float64) @ k[i, :, head].astype(np.float64).T
            logits = np.where(selected, logits * kwargs['scale'] + b[0, head, sl], -np.inf)
            weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            expected[i, sl, head] = weights @ values
          else:
            expected[i, sl, head] = values.mean(axis=0)
    np.testing.assert_array_equal(visits, expected_visits)
    if int8:
      dense, _ = compiled(q, k, v, b, mask, np.ones_like(keep))
      old = baseline.attention_int8_first_order(
        query=q, key=k, value=v, bias=b, mask=mask, scale=kwargs['scale']
      )
      np.testing.assert_allclose(dense, old, rtol=3e-6, atol=3e-6)
    else:
      np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-6)
    summary['int8' if int8 else 'float'] = {
      'max_abs_vs_fp64': float(np.max(np.abs(actual - expected))),
      'compiled_visits': visits.tolist(),
      'stablehlo_sha256': verify.sha256(hlo_path),
      'dense_nonempty_tiles': int(
        sum(len(np.unique(np.flatnonzero(x) // 64)) for x in mask) * 2 * h
      ),
    }
  for p, expected in [(np.full((1, 9), 1 / 9), 9), (np.eye(1, 9), 1)]:
    np.testing.assert_allclose(scan.concentration(p)[0][0, -1], expected)
  data.write_json(args.output / 'check.json', summary)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest='mode', required=True)
  for mode in ('map', 'compare', 'freeze', 'choose', 'gate', 'paired', 'check'):
    cmd = sub.add_parser(mode)
    cmd.add_argument('--output', '--output-dir', type=Path, required=True)
    if mode in ('map', 'compare', 'freeze', 'gate'):
      cmd.add_argument(
        '--capture-root',
        type=lambda s: Path(s).resolve(),
        default=verify.DEFAULT_CAPTURE_ROOT if mode == 'gate' else CAPTURES,
      )
      cmd.add_argument('--shape', nargs=2, type=int, default=(128, 64), metavar=('Q', 'K'))
    if mode in ('map', 'compare', 'freeze'):
      cmd.add_argument('--input', choices=data.NAMES, required=True)
      cmd.add_argument('--blocks', nargs='+', type=int, default=[16])
      cmd.add_argument('--recycle', type=int, default=10)
      if mode in ('compare', 'freeze'):
        cmd.add_argument('--prior', type=int, required=True)
      else:
        cmd.set_defaults(prior=None)
      cmd.add_argument(
        '--direction', nargs='+', choices=verify.DIRECTIONS, default=list(verify.DIRECTIONS)
      )
      cmd.add_argument('--epsilon', nargs='+', type=verify.nonnegative_number, default=data.EPSILON)
      cmd.add_argument('--feature-root', type=Path, default=FEATURE_ROOT)
    if mode == 'map':
      cmd.add_argument(
        '--shapes',
        nargs='+',
        default=['128x64', '32x64', '128x32'],
        help='QxK shapes with query sizes dividing the largest query size',
      )
    if mode == 'compare':
      cmd.add_argument('--seed', type=int, default=20261122)
      cmd.add_argument(
        '--match-shift-budget',
        action='store_true',
        help='Also fit each shifted donor mask to the recipient Q block budget',
      )
    if mode == 'freeze':
      cmd.add_argument('--choice', type=Path)
    if mode == 'choose':
      cmd.add_argument('--development', type=Path, required=True)
    if mode == 'paired':
      cmd.add_argument('--policy', type=Path, required=True)
      cmd.add_argument(
        '--capture-root', type=lambda s: Path(s).resolve(), default=verify.DEFAULT_CAPTURE_ROOT
      )
    if mode == 'gate':
      cmd.add_argument('--policy', type=Path)
      cmd.add_argument('--arithmetic', choices=['float', 'int8'], default='int8')
  args = p.parse_args()
  if hasattr(args, 'shape') and min(args.shape) <= 0:
    p.error('Tile sizes must be positive')
  if hasattr(args, 'prior') and args.prior is not None and args.prior >= args.recycle:
    p.error('--prior must precede --recycle')
  if hasattr(args, 'epsilon'):
    if max(args.epsilon) >= 1:
      p.error('--epsilon must be below one')
    args.epsilon = sorted(set(args.epsilon))
  if args.mode == 'map':
    args.shapes = [tuple(map(int, s.split('x'))) for s in args.shapes]
    if any(min(s) <= 0 or args.shape[0] % s[0] for s in args.shapes):
      p.error('Map query sizes must divide the processing query size from --shape')
  if args.mode in ('map', 'compare'):
    return scan.Scan(args).run()
  return {'freeze': freeze, 'choose': choose, 'gate': gate, 'paired': paired, 'check': check}[
    args.mode
  ](args)


if __name__ == '__main__':
  raise SystemExit(main())
