#!/usr/bin/env python3
"""Collects paired query-token errors across saved recycles and blocks."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import verify

from mod.triattn import sageattention2pp_tile_residual as kernel
from tile_residual_experiment import PERCENTILES


CAPTURES = Path(__file__).resolve().parents[3] / 'data/af3_capture'
RUNS = {
    '37aa_2JO9': 'selected_steps/37aa_2JO9/run-from-full',
    'alpha': (
        'trunk_recycle10_blocks1_16_32/batch-01/alpha/attempt-01/tensors/'
        'run-4c59cd0239d94c1bb244f35ba8d139d5'
    ),
    'beta': 'beta_trunk_offload/attempt-01/tensors/run-dddc2d948b7a4fbeb5b8c07d48aa87dc',
    **{name: f'{verify.RUNS[name].attempt}/tensors/{verify.RUNS[name].run_id}'
       for name in ('theta', 'demo')},
}
RECYCLES = (0, 5, 10)
BLOCKS = (1, 4, 8, 16, 32)


@dataclass(frozen=True)
class Chunk:
  path: Path
  record: dict
  indices: np.ndarray
  source_hash: str


@partial(jax.jit, static_argnames=('scale',))
def _outputs(query, key, value, bias, mask, thresholds, *, scale):
  q, k, v, b = (jax.lax.bitcast_convert_type(x, jnp.bfloat16) for x in (query, key, value, bias))

  def attend(cut):
    return kernel.apply(query=q, key=k, value=v, bias=b, mask=mask, scale=scale, thresholds=cut)

  return jax.lax.map(attend, thresholds)


def _selected_snapshots(name):
  if name in ('alpha', 'theta', 'demo'):
    return {(10, block, direction) for block in (1, 16, 32) for direction in verify.DIRECTIONS}
  return {
      (recycle, block, direction)
      for recycle in RECYCLES for block in BLOCKS for direction in verify.DIRECTIONS
      if name != 'beta' or (block != 32 and (recycle, block) != (10, 16))
  }


def _discover(name, root):
  run = root / RUNS[name]
  manifest = run / 'events.jsonl'
  expected = _selected_snapshots(name)
  sample_step = verify.RUNS['demo'].sample_step if name == 'demo' else None
  groups = defaultdict(list)
  for line in manifest.read_text().splitlines():
    row = json.loads(line)
    record = json.loads((run / row['json']).read_text())
    meta = record['metadata']
    if (meta.get('stage'), meta.get('operator')) != ('trunk', 'attention'):
      continue
    key = (meta['recycle'], meta['layer'] + 1, meta['direction'])
    if key not in expected:
      continue
    start, end = meta['chunk_start'], meta['chunk_end']
    sampled_i = meta.get('sampled_i')
    if (meta['input_name'] != name or meta['seed'] != 1 or meta['layout'] != '...qhc'
        or not 0 <= start < end <= meta['chunk_total'] or meta['scale'] <= 0):
      raise ValueError(f'Unexpected metadata for {row["npz"]}')
    if sample_step is None:
      if sampled_i is not None:
        raise ValueError(f'Unexpected sparse event {row["npz"]}')
      indices = np.arange(start, end)
    else:
      if (type(sampled_i) is not int or not start <= sampled_i < end
          or meta.get('i_step') != sample_step):
        raise ValueError(f'Invalid sampled i for {row["npz"]}')
      indices = np.array([sampled_i])
    path = run / row['npz']
    groups[key].append(Chunk(path, record, indices, verify.sha256(path)))
  if groups.keys() != expected:
    raise ValueError(f'{name}: missing snapshots {sorted(expected - groups.keys())}')
  length, = {chunk.record['metadata']['chunk_total'] for chunks in groups.values() for chunk in chunks}
  for key, chunks in groups.items():
    chunks.sort(key=lambda chunk: chunk.indices[0])
    expected_indices = np.arange(0, length, sample_step or 1)
    if not np.array_equal(np.concatenate([chunk.indices for chunk in chunks]), expected_indices):
      raise ValueError(f'{name}/{key}: missing or duplicate outer i')
  return dict(sorted(groups.items())), length, verify.sha256(manifest)


def _common_positions(groups, length):
  """Finds indices that represent real tokens in every compared snapshot."""
  common = {}
  for direction in verify.DIRECTIONS:
    outer = np.ones(length, dtype=bool)
    query = np.ones(length, dtype=bool)
    for (_, _, actual_direction), chunks in groups.items():
      if actual_direction != direction:
        continue
      rows = np.zeros(length, dtype=bool)
      keys = np.zeros(length, dtype=bool)
      for chunk in chunks:
        with np.load(chunk.path, allow_pickle=False) as archive:
          keep = archive['mask']
        if keep.shape != (len(chunk.indices), 1, 1, length) or keep.dtype != np.bool_:
          raise ValueError(f'{chunk.path}: invalid key mask')
        keep = keep[:, 0, 0]
        rows[chunk.indices] = keep.any(axis=1)
        keys |= keep.any(axis=0)
      outer &= rows
      query &= keys
    common[direction] = (np.flatnonzero(outer), np.flatnonzero(query))
  return common


def _reference(raw, scale):
  q, k, v, b = (verify.decode_bfloat16(raw[name]) for name in ('query', 'key', 'value', 'bias'))
  expected = np.empty(q.shape, np.float64)
  for i in range(q.shape[0]):
    for head in range(q.shape[2]):
      index = (i, slice(None), head)
      expected[index] = verify.reference_head(q[index], k[index], v[index], b[0, head],
                                               raw['mask'][i, 0, 0], scale)
  return expected


def _chunk_errors(chunk, selected, thresholds, length):
  local = np.searchsorted(chunk.indices, selected)
  with np.load(chunk.path, allow_pickle=False) as archive:
    raw = {}
    for name in ('query', 'key', 'value', 'bias', 'mask'):
      data = archive[name]
      descriptor = chunk.record['tensors'][name]
      dtype = np.bool_ if name == 'mask' else np.uint16
      if data.shape != tuple(descriptor['shape']) or data.dtype != dtype:
        raise ValueError(f'{chunk.path}: invalid {name}')
      raw[name] = data if name == 'bias' else data[local]
  query = raw['query']
  if query.ndim != 4 or query.shape[1] != length:
    raise ValueError(f'{chunk.path}: unexpected query shape')
  if not raw['mask'].any(axis=-1).all():
    raise ValueError(f'{chunk.path}: sampled an inactive outer i')
  scale = float(chunk.record['metadata']['scale'])
  reference = _reference(raw, scale)
  actual = np.asarray(_outputs(**raw, thresholds=thresholds, scale=scale), np.float32)
  if not np.isfinite(reference).all() or not np.isfinite(actual).all():
    raise ValueError(f'{chunk.path}: nonfinite attention output')
  total = np.square(actual - reference).sum(axis=(1, 3, 4))
  added = np.square(actual - actual[:1], dtype=np.float64).sum(axis=(1, 3, 4))
  examples = len(local) * query.shape[-2] * query.shape[-1]
  return total, added, examples


def _cuts(profile, calibration_source):
  threshold_data = json.loads(profile.read_text())['profiles']
  records = [{'source': 'all', 'percentile': 0, 'q_mse': 0.0, 'k_mse': 0.0}]
  for source, row in threshold_data.items():
    if calibration_source is not None and calibration_source != source:
      continue
    for percentile in PERCENTILES:
      cut = row['thresholds'][str(percentile)]
      records.append(dict(source=source, percentile=percentile, q_mse=cut['q_mse'], k_mse=cut['k_mse']))
  thresholds = np.asarray([(row['q_mse'], row['k_mse']) for row in records], np.float32)
  return records, thresholds


def run(name, root, profile, output, sample_count, calibration_source=None):
  groups, length, manifest_hash = _discover(name, root)
  positions = _common_positions(groups, length)
  configs, thresholds = _cuts(profile, calibration_source)
  samples, queries = {}, {}
  for direction, (common_i, common_q) in positions.items():
    if not common_q.size or not common_i.size or len(common_i) < sample_count:
      raise ValueError(f'{name}/{direction}: too few paired token positions')
    samples[direction] = (
        common_i[np.linspace(0, len(common_i) - 1, sample_count, dtype=int)]
        if sample_count else common_i
    )
    queries[direction] = common_q.tolist()

  output.mkdir(parents=True, exist_ok=False)
  snapshots, results, hashes = [], [], {}
  for (recycle, block, direction), chunks in groups.items():
    indices = samples[direction]
    totals = np.zeros((2, len(configs), length), np.float64)
    count = 0
    for chunk in chunks:
      selected = np.intersect1d(indices, chunk.indices, assume_unique=True)
      if selected.size:
        total, added, examples = _chunk_errors(chunk, selected, thresholds, length)
        totals[0] += total
        totals[1] += added
        count += examples
      hashes[chunk.path.relative_to(root).as_posix()] = chunk.source_hash
    if count != indices.size * 4 * 32:
      raise ValueError(f'{name}/{direction}/r{recycle}/b{block}: unexpected sample coverage')
    results.append(np.sqrt(totals / count))
    snapshots.append(dict(recycle=recycle, block=block, direction=direction))
    print(f'{name} {direction} r{recycle} b{block}: {indices.size} outer i', flush=True)

  np.savez_compressed(output / 'errors.npz', rms=np.stack(results))
  metadata = dict(
      dataset=name, configs=configs, snapshots=snapshots, length=length,
      sampled_i={direction: indices.tolist() for direction, indices in samples.items()},
      query_positions=queries, metrics=['vs_fp64', 'vs_all_residuals'],
      capture_manifest_sha256=manifest_hash, event_sha256=hashes,
      profile_sha256=verify.sha256(profile),
  )
  (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--dataset', choices=tuple(RUNS), required=True)
  parser.add_argument('--capture-root', type=Path, default=CAPTURES)
  parser.add_argument('--profile', type=Path, required=True)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--sample-i', type=int, default=8, help='Use 0 for every common active outer i')
  parser.add_argument('--calibration-source', choices=tuple(verify.RUNS),
                      help='Use only the thresholds calibrated on this input')
  args = parser.parse_args()
  if args.sample_i < 0:
    parser.error('--sample-i must be nonnegative')
  run(args.dataset, args.capture_root.resolve(), args.profile.resolve(), args.output,
      args.sample_i, args.calibration_source)


if __name__ == '__main__':
  main()
