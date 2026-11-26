"""Verified sources and FP64 probability primitives for the tile-skip experiment."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import verify
from four_triattn_bias import feature_geometry

PROJECT = Path(__file__).resolve().parents[3]
MANIFEST = PROJECT / 'analysis/triattn/results/recycle-prediction/captures.csv'
EPSILON = (0.0, 0.0001, 0.001, 0.003, 0.01, 0.03)
SHAPES = ((128, 64), (32, 64), (128, 32))
NAMES = ('beta', '37aa_2JO9', 'theta', 'demo')


@dataclass(frozen=True)
class Source:
  event: verify.Event
  root: Path
  digest: str
  indices: tuple[int, ...]

  @property
  def relative(self):
    return self.event.path.relative_to(self.root).as_posix()

  def provenance(self):
    m = self.event.record['metadata']
    return {
      'input': m['input_name'],
      'seed': m['seed'],
      'block': m['layer'] + 1,
      'recycle': m['recycle'],
      'direction': m['direction'],
      'source': self.relative,
      'sha256': self.digest,
      'sidecar_sha256': self.event.record_digest,
      'chunk_start': m['chunk_start'],
      'chunk_end': m['chunk_end'],
      'stored_i': len(self.event.indices),
      'selected_i': ' '.join(map(str, self.indices)),
      'tokens': self.event.token_count,
    }


def sources(root, name, block, recycle, direction):
  if name in ('theta', 'demo'):
    if (block, recycle) != (16, 10):
      raise ValueError('Frozen theta and demo map snapshots are r10/b16')
    events, _ = verify.discover(root, [name], [direction])
    frozen = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())['source_hashes']
    result = [
      Source(e, root, frozen[e.path.relative_to(root).as_posix()], e.indices) for e in events
    ]
    if any(
      frozen[x.event.path.with_suffix('.json').relative_to(root).as_posix()]
      != x.event.record_digest
      for x in result
    ):
      raise ValueError('Frozen event sidecar hash mismatch')
    return result

  collection = 'short' if name == '37aa_2JO9' else 'beta'
  if name == 'beta' and block == 16:
    collection = {5: 'prior-full', 10: 'target-audit'}.get(recycle, collection)
  with MANIFEST.open(newline='') as file:
    rows = [
      row
      for row in csv.DictReader(file)
      if int(row['block']) == block
      and int(row['recycle']) == recycle
      and row['direction'] == direction
      and row['collection'] == collection
    ]
  result = []
  for row in sorted(rows, key=lambda row: row['source']):
    path = root / row['source']
    sidecar = path.with_suffix('.json')
    record = json.loads(sidecar.read_text())
    m = record['metadata']
    expected = (
      'trunk',
      'attention',
      name,
      1,
      block - 1,
      recycle,
      direction,
      '...qhc',
      'trunk_pairformer/' + verify.DIRECTIONS[direction],
      0,
    )
    keys = (
      'stage',
      'operator',
      'input_name',
      'seed',
      'layer',
      'recycle',
      'direction',
      'layout',
      'module_path',
      'chunk_axis',
    )
    if (
      tuple(m.get(k) for k in keys) != expected
      or record['schema_version'] != 1
      or not np.isfinite(m['scale'])
      or m['scale'] <= 0
    ):
      raise ValueError(f'Unexpected capture metadata in {sidecar}')
    indices = tuple(range(m['chunk_start'], m['chunk_end']))
    selected = tuple(map(int, row['indices'].split()))
    if not set(selected).issubset(indices) or len(set(selected)) != len(selected):
      raise ValueError(f'Invalid selected indices in {sidecar}')
    event = verify.Event(path, record, verify.sha256(sidecar), indices, m['chunk_total'])
    result.append(Source(event, root, row['sha256'], selected))
  used = [i for source in result for i in source.indices]
  if not used or len(set(used)) != len(used):
    raise ValueError(f'Missing or duplicate i in {name}/b{block}/r{recycle}/{direction}')
  return result


def load(source, geometry, *, prior=False):
  event = source.event
  if verify.sha256(event.path) != source.digest:
    raise ValueError(f'Capture SHA256 mismatch in {event.path}')
  if prior:
    # Freeze needs no value tensor, saved result or target logits.
    shape = (len(event.indices), event.token_count, 4, 32)
    expected = {
      'query': shape,
      'key': shape,
      'bias': (1, 4, event.token_count, event.token_count),
      'mask': (len(event.indices), 1, 1, event.token_count),
    }
    with np.load(event.path, allow_pickle=False) as archive:
      raw = {name: archive[name] for name in expected}
    for name, shape in expected.items():
      dtype = 'bool' if name == 'mask' else 'uint16'
      logical = 'bool' if name == 'mask' else 'bfloat16'
      if (
        raw[name].shape != shape
        or raw[name].dtype.name != dtype
        or event.record['tensors'][name]
        != {'shape': list(shape), 'dtype': logical, 'storage_dtype': dtype}
      ):
        raise ValueError(f'Unexpected prior {name} in {event.path}')
  else:
    raw = verify.load_event(event)
  masks = raw['mask'][:, 0, 0]
  valid = geometry[0]
  if np.any(masks & ~valid) or np.any(masks.any(axis=1) & ~valid[list(event.indices)]):
    raise ValueError(f'Capture mask and feature token axes disagree in {event.path}')
  return raw


def contexts(group, feature_root, *, prior=False):
  """Yield aligned i/head operands while retaining only one stored event in memory."""
  name = group[0].event.record['metadata']['input_name']
  geometry, feature = feature_geometry(feature_root, name, group[0].event.token_count)
  for source in group:
    raw = load(source, geometry, prior=prior)
    m = source.event.record['metadata']
    bias = verify.decode_bfloat16(raw['bias'][0])
    local = [source.event.indices.index(i) for i in source.indices]
    operands = [
      verify.decode_bfloat16(raw[k][local]) for k in (('query', 'key') if prior else verify.QKV)
    ]
    for index, i in enumerate(source.indices):
      mask = raw['mask'][local[index], 0, 0]
      for h in range(bias.shape[0]):
        yield (
          source,
          i,
          h,
          geometry,
          feature,
          mask,
          float(m['scale']),
          bias[h],
          *(x[index, :, h] for x in operands),
        )


def probability(q, k, b, valid, scale):
  keys = np.flatnonzero(valid)
  p = q.astype(np.float64) @ k[keys].astype(np.float64).T
  p *= scale
  p += b[:, keys]
  p -= p.max(axis=-1, keepdims=True)
  np.exp(p, out=p)
  p /= p.sum(axis=-1, keepdims=True)
  if not np.isfinite(p).all():
    raise ValueError('Nonfinite FP64 attention probabilities')
  return p


def block_mass(p, keys, k_tile, n):
  tile = keys // k_tile
  starts = np.r_[0, np.flatnonzero(np.diff(tile)) + 1]
  mass = np.zeros((len(p), (n + k_tile - 1) // k_tile))
  mass[:, tile[starts]] = np.add.reduceat(p, starts, axis=-1)
  return mass


def deletion(mass, nonempty, valid, eps):
  """Deterministic greedy deletion subject to every valid query's mass bound."""
  dropped = np.zeros(len(nonempty), bool)
  if eps == 0 or not valid.any() or nonempty.sum() <= 1:
    return dropped
  rows = mass[valid]
  maxima = rows.max(axis=0)
  loss = np.zeros(len(rows))
  budget = nonempty.sum() - 1
  for k in np.argsort(maxima, kind='stable'):
    if not nonempty[k]:
      continue
    if maxima[k] > eps or budget == 0:
      break
    loss_candidate = loss + rows[:, k]
    if np.all(loss_candidate <= eps):
      dropped[k] = True
      loss = loss_candidate
      budget -= 1
  return dropped


def packed(mask):
  return np.packbits(mask, bitorder='little').tobytes().hex()


def unpacked(bits, shape):
  data = np.frombuffer(bytes.fromhex(bits), np.uint8)
  return (
    np.unpackbits(data, count=int(np.prod(shape)), bitorder='little').reshape(shape).astype(bool)
  )


def write_json(path, value):
  path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
