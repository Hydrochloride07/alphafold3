#!/usr/bin/env python3
"""Replay one frozen QKV W8A8 case against independent FP64 references."""

import argparse
from collections import Counter
import csv
import functools
import gzip
import json
import math
from pathlib import Path
import platform
import re
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for path in (str(HERE), str(ROOT)):
  if path not in sys.path:
    sys.path.insert(0, path)

import accuracy_gate
import verify
from alphafold3.model.components import triangle_attention
from mod.qkv_w8a8 import kernels
from mod.triattn import contact_precision


SCHEMA_VERSION = 1
CONFIGURATIONS = (
    ('native_bf16', False, False),
    ('projection_only', True, False),
    ('qk_int8_fp16_pv', False, True),
    ('joint', True, True),
)
QKV = ('query', 'key', 'value')
DIRECTIONS = ('starting', 'ending')
EVENT_FIELDS = (*QKV, 'activation', 'bias', 'mask', 'result')
EVENT_META_FIELDS = (
    'recycle', 'layer', 'direction', 'chunk_start', 'chunk_end', 'path',
    'weights', 'sha256', 'weights_sha256', 'scale',
)
MANIFEST_FIELDS = (
    'schema_version', 'case', 'seed', 'bucket', 'checkpoint_sha256', 'events',
)
CAPTURE = accuracy_gate.CAPTURE
CANDIDATE = accuracy_gate.CANDIDATE
PROJECTION = 'projection_vs_fp64'
METRIC_FIELDS = (
    'case', 'recycle', 'layer', 'direction', 'config', 'comparison', 'kind',
    'tensor', 'source_event', 'chunk_start', 'chunk_end', 'i', 'i_local',
    'head', 'mask_group', 'key_count', 'relative_l2', 'max_abs',
    'relative_l2_threshold', 'max_abs_threshold', 'relative_l2_ratio',
    'max_abs_ratio', 'worst_query',
    'worst_channel', 'worst_i', 'worst_head', 'nonfinite_count',
    'gate_status',
)
GROUP_FIELDS = (
    'case', 'recycle', 'layer', 'direction', 'config', 'comparison', 'kind',
    'tensor', 'mask_group', 'head_rows', 'nonfinite_count',
    'undefined_relative_l2', 'worst_relative_l2', 'worst_relative_l2_source_event',
    'worst_relative_l2_i', 'worst_relative_l2_head',
    'worst_relative_l2_query', 'worst_relative_l2_channel',
    'worst_max_abs', 'worst_max_abs_source_event', 'worst_max_abs_i',
    'worst_max_abs_head', 'worst_max_abs_query', 'worst_max_abs_channel',
    'relative_l2_median', 'relative_l2_p95', 'max_abs_median', 'max_abs_p95',
    'relative_l2_threshold', 'max_abs_threshold', 'worst_relative_l2_ratio',
    'worst_max_abs_ratio', 'relative_l2_violation_rows', 'max_abs_violation_rows',
    'violation_rows', 'violations', 'status',
)
THRESHOLD_FIELDS = (
    'case', 'recycle', 'layer', 'direction', 'mask_group', 'head_rows',
    'capture_worst_relative_l2', 'capture_worst_relative_l2_source_event',
    'capture_worst_relative_l2_i', 'capture_worst_relative_l2_head',
    'capture_worst_relative_l2_query', 'capture_worst_relative_l2_channel',
    'capture_worst_max_abs', 'capture_worst_max_abs_source_event',
    'capture_worst_max_abs_i', 'capture_worst_max_abs_head',
    'capture_worst_max_abs_query', 'capture_worst_max_abs_channel',
    'relative_l2_threshold', 'max_abs_threshold',
)


class ReplayError(ValueError):
  """An input, hash, shape, or output-integrity failure."""


def _tokamax_argv():
  """Hide non-absl CLI flags until Tokamax lazily parses global flags."""
  import contextlib

  @contextlib.contextmanager
  def hidden():
    original = sys.argv
    sys.argv = original[:1]
    try:
      yield
    finally:
      sys.argv = original

  return hidden()


def sha256(path):
  return verify.sha256(path)


def _finite(value, field, *, positive=False):
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ReplayError(f'{field} must be a number')
  value = float(value)
  if not math.isfinite(value) or (positive and value <= 0):
    raise ReplayError(f'{field} must be finite{" and positive" if positive else ""}')
  return value


def _integer(value, field, *, minimum=None):
  if isinstance(value, bool) or not isinstance(value, int):
    raise ReplayError(f'{field} must be an integer')
  if minimum is not None and value < minimum:
    raise ReplayError(f'{field} must be at least {minimum}')
  return value


def _string(value, field):
  if not isinstance(value, str) or not value:
    raise ReplayError(f'{field} must be a nonempty string')
  return value


def _sha256_string(value, field):
  value = _string(value, field)
  if re.fullmatch(r'[0-9a-fA-F]{64}', value) is None:
    raise ReplayError(f'{field} must be a 64-digit hexadecimal SHA-256')
  return value.lower()


def _relative_npz(root, value, field):
  relative = Path(_string(value, field))
  if relative.is_absolute() or relative.suffix.lower() != '.npz':
    raise ReplayError(f'{field} must be a relative NPZ path')
  path = (root / relative).resolve()
  try:
    path.relative_to(root)
  except ValueError as exc:
    raise ReplayError(f'{field} escapes the manifest directory') from exc
  if not path.is_file():
    raise ReplayError(f'{field} does not name a file: {value}')
  return path


def load_manifest(path):
  """Read and validate one replay manifest, including every event hash."""
  path = path.expanduser().resolve(strict=True)
  manifest_digest = sha256(path)
  try:
    document = json.loads(path.read_text(encoding='utf-8'))
  except (OSError, json.JSONDecodeError) as exc:
    raise ReplayError(f'cannot read manifest: {exc}') from exc
  if not isinstance(document, dict):
    raise ReplayError('manifest must be a JSON object')
  if set(document) != set(MANIFEST_FIELDS):
    raise ReplayError('manifest fields differ from the schema')
  if document['schema_version'] != SCHEMA_VERSION:
    raise ReplayError('unsupported manifest schema_version')
  document['case'] = _string(document['case'], 'case')
  document['seed'] = _integer(document['seed'], 'seed')
  document['bucket'] = _integer(document['bucket'], 'bucket', minimum=1)
  document['checkpoint_sha256'] = _sha256_string(
      document['checkpoint_sha256'], 'checkpoint_sha256'
  )
  if not isinstance(document['events'], list) or not document['events']:
    raise ReplayError('events must be a nonempty list')

  root = path.parent
  events, seen, seen_paths = [], set(), set()
  for index, event in enumerate(document['events']):
    prefix = f'events[{index}]'
    if not isinstance(event, dict) or set(event) != set(EVENT_META_FIELDS):
      raise ReplayError(f'{prefix} fields differ from the schema')
    checked = dict(event)
    checked['recycle'] = _integer(event['recycle'], f'{prefix}.recycle', minimum=0)
    checked['layer'] = _integer(event['layer'], f'{prefix}.layer', minimum=0)
    if event['direction'] not in DIRECTIONS:
      raise ReplayError(f'{prefix}.direction must be starting or ending')
    checked['chunk_start'] = _integer(
        event['chunk_start'], f'{prefix}.chunk_start', minimum=0
    )
    checked['chunk_end'] = _integer(event['chunk_end'], f'{prefix}.chunk_end', minimum=0)
    if not 0 <= checked['chunk_start'] < checked['chunk_end'] <= document['bucket']:
      raise ReplayError(f'{prefix} has an invalid chunk interval')
    checked['scale'] = _finite(event['scale'], f'{prefix}.scale', positive=True)
    checked['path'] = _relative_npz(root, event['path'], f'{prefix}.path')
    checked['weights'] = _relative_npz(root, event['weights'], f'{prefix}.weights')
    checked['_path'] = Path(event['path']).as_posix()
    for suffix, path_field in (('sha256', 'path'), ('weights_sha256', 'weights')):
      checked[suffix] = _sha256_string(event[suffix], f'{prefix}.{suffix}')
      if checked[suffix] != sha256(checked[path_field]):
        raise ReplayError(f'{prefix}.{suffix} does not match its file')
    if checked['path'] in seen_paths:
      raise ReplayError(f'{prefix}.path duplicates another event')
    seen_paths.add(checked['path'])
    identity = (
        checked['recycle'], checked['layer'], checked['direction'],
        checked['chunk_start'], checked['chunk_end'],
    )
    if identity in seen:
      raise ReplayError(f'{prefix} duplicates an event')
    seen.add(identity)
    events.append(checked)

  events.sort(key=lambda event: (
      event['recycle'], event['layer'], DIRECTIONS.index(event['direction']),
      event['chunk_start'], event['chunk_end'],
  ))
  return document, root, events, manifest_digest


def _decode_bf16(array, field):
  array = np.asarray(array)
  if array.dtype != np.uint16:
    raise ReplayError(f'{field} must use uint16 BF16 storage')
  value = (array.astype(np.uint32) << np.uint32(16)).view(np.float32)
  if not np.isfinite(value).all():
    raise ReplayError(f'{field} contains a nonfinite BF16 value')
  return value


def _round_bf16(array):
  rounded = jnp.asarray(array, dtype=jnp.bfloat16)
  return np.asarray(jax.device_get(rounded), dtype=np.float32)


def bf16_bits(array):
  """Encode canonical BF16 values for synthetic NPZ fixtures."""
  return (_round_bf16(array).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def load_event(event, manifest):
  """Load and validate every activation, attention, and weight tensor."""
  arrays = {}
  with np.load(event['path'], allow_pickle=False) as archive:
    if set(archive.files) != set(EVENT_FIELDS):
      raise ReplayError(f'{event["path"]}: event tensors differ from the contract')
    shapes = {name: archive[name].shape for name in EVENT_FIELDS}
    if len(shapes['activation']) != 3:
      raise ReplayError(f'{event["path"]}: activation must be [I,N,C]')
    batch, length, channels = shapes['activation']
    if min(batch, length, channels) <= 0 or length > manifest['bucket']:
      raise ReplayError(f'{event["path"]}: invalid activation shape {shapes["activation"]}')
    projected = shapes['query']
    if len(projected) != 4 or projected[:2] != (batch, length):
      raise ReplayError(f'{event["path"]}: query must be [I,N,H,D]')
    if any(shapes[name] != projected for name in (*QKV, 'result')):
      raise ReplayError(f'{event["path"]}: Q/K/V/result shapes differ')
    heads, dim = projected[-2:]
    if heads <= 0 or dim <= 0:
      raise ReplayError(f'{event["path"]}: invalid head shape {projected}')
    expected = {
        'activation': (batch, length, channels),
        **{name: projected for name in (*QKV, 'result')},
        'bias': (1, heads, length, length),
        'mask': (batch, 1, 1, length),
    }
    for name in EVENT_FIELDS:
      value = archive[name]
      dtype = np.dtype(bool) if name == 'mask' else np.dtype(np.uint16)
      if value.shape != expected[name] or value.dtype != dtype:
        raise ReplayError(
            f'{event["path"]}: {name} must be {expected[name]} {dtype}, '
            f'got {value.shape} {value.dtype}'
        )
      arrays[name] = value.astype(bool, copy=False) if name == 'mask' else _decode_bf16(
          value, f'{event["path"]}:{name}'
      )

  weights = {}
  with np.load(event['weights'], allow_pickle=False) as archive:
    if set(archive.files) != set(QKV):
      raise ReplayError(f'{event["weights"]}: weight tensors differ from the contract')
    for name in QKV:
      bits = archive[name]
      shape = (channels, heads, dim)
      if bits.shape != shape or bits.dtype != np.uint16:
        raise ReplayError(
            f'{event["weights"]}: {name} must be {shape} uint16, '
            f'got {bits.shape} {bits.dtype}'
        )
      weights[name] = _decode_bf16(bits, f'{event["weights"]}:{name}')
  return arrays, weights


def projection_reference(activation, weight):
  """Independent FP64 [C,H,D] projection of an [I,N,C] activation."""
  return np.einsum(
      'inc,chd->inhd', activation.astype(np.float64), weight.astype(np.float64),
      optimize=True,
  )


def make_replayer(implementation):
  """Build the Tokamax native and contact-precision attention callables."""
  @functools.partial(jax.jit, static_argnames=('scale', 'implementation'))
  def native(query, key, value, bias, mask, scale, implementation):
    return triangle_attention.attention(
        query, key, value, bias=bias, mask=mask, scale=scale,
        implementation=implementation,
    )

  use_triton = contact_precision.triton_supported(jax.devices()[0])

  @functools.partial(jax.jit, static_argnames=('scale',))
  def mixed(query, key, value, bias, mask, scale):
    return contact_precision.mixed_attention(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
        fixed_fp16=jnp.zeros(query.shape[0], bool),
        residual_tokens=jnp.zeros(query.shape[1], bool),
        qk_bits=8, use_triton=use_triton,
    )

  return native, mixed


def _run_attention(query, key, value, bias, mask, scale, *, mixed, replayer):
  q, k, v, b = (
      jnp.asarray(item, dtype=jnp.bfloat16) for item in (query, key, value, bias)
  )
  mask = jnp.asarray(mask, dtype=bool)
  output = replayer[1](q, k, v, b, mask, float(scale)) if mixed else (
      replayer[0](q, k, v, b, mask, float(scale), replayer[2])
  )
  if output.shape != q.shape or output.dtype != jnp.bfloat16:
    raise ReplayError(
        f'attention returned {output.shape} {output.dtype}, expected {q.shape} bfloat16'
    )
  return np.asarray(jax.device_get(output), dtype=np.float32)


def _pack(weight):
  return jax.jit(kernels.pack_weight)(jnp.asarray(weight, dtype=jnp.bfloat16))


def _project(activation, packed, weight):
  output = jax.jit(kernels.project)(
      jnp.asarray(activation, dtype=jnp.bfloat16), packed
  )
  expected = (*activation.shape[:-1], *weight.shape[1:])
  if output.shape != expected or output.dtype != jnp.bfloat16:
    raise ReplayError(
        f'project returned {output.shape} {output.dtype}, expected {expected} bfloat16'
    )
  return np.asarray(jax.device_get(output), dtype=np.float32)


def _attention_reference(query, key, value, bias, mask, scale):
  batch, length, heads, dim = query.shape
  reference = np.empty((batch, length, heads, dim), np.float64)
  for batch_index in range(batch):
    for head in range(heads):
      reference[batch_index, :, head] = verify.reference_head(
          query[batch_index, :, head], key[batch_index, :, head],
          value[batch_index, :, head], bias[0, head],
          mask[batch_index, 0, 0], scale,
      )
  if not np.isfinite(reference).all():
    raise ReplayError('FP64 attention reference is nonfinite')
  return reference


def _mask_groups(mask):
  counts = np.asarray(mask, bool).sum(axis=-1).reshape(-1)
  return ['has_keys' if count else 'all_masked' for count in counts], counts


def _row(manifest, event, *, config, comparison, kind, tensor, batch_index, head,
         mask_group, key_count, metric):
  return dict(
      case=manifest['case'], recycle=event['recycle'], layer=event['layer'],
      direction=event['direction'], config=config, comparison=comparison,
      kind=kind, tensor=tensor, source_event=event['_path'],
      chunk_start=event['chunk_start'], chunk_end=event['chunk_end'],
      i=event['chunk_start'] + batch_index, i_local=batch_index, head=head,
      mask_group=mask_group, key_count=int(key_count), **metric,
      worst_i=event['chunk_start'] + batch_index, worst_head=head,
  )


def _metric_rows(expected, actual, manifest, event, *, config, comparison, kind,
                 tensor, mask):
  if expected.shape != actual.shape:
    raise ReplayError(f'{tensor}: expected {expected.shape}, got {actual.shape}')
  batch, _, heads, _ = actual.shape
  groups, counts = _mask_groups(mask)
  rows = []
  for batch_index in range(batch):
    for head in range(heads):
      metric = verify.metrics(expected[batch_index, :, head], actual[batch_index, :, head])
      rows.append(_row(
          manifest, event, config=config, comparison=comparison, kind=kind,
          tensor=tensor, batch_index=batch_index, head=head,
          mask_group=groups[batch_index], key_count=counts[batch_index], metric=metric,
      ))
  return rows


def replay_event(manifest, event, replayer):
  arrays, weights = load_event(event, manifest)
  activation = arrays['activation']
  query, key, value, bias, mask = (arrays[name] for name in (*QKV, 'bias', 'mask'))
  attention_reference = _attention_reference(query, key, value, bias, mask, event['scale'])
  capture_rows = _metric_rows(
      attention_reference, arrays['result'], manifest, event,
      config='captured', comparison=CAPTURE, kind='attention', tensor='result', mask=mask,
  )

  projection_reference_values = {
      name: projection_reference(activation, weights[name]) for name in QKV
  }
  packed = {name: _pack(weights[name]) for name in QKV}
  projected = {
      name: _project(activation, packed[name], weights[name]) for name in QKV
  }
  projection_rows = []
  for name in QKV:
    projection_rows.extend(_metric_rows(
        projection_reference_values[name], projected[name], manifest, event,
        config='projection_only', comparison=PROJECTION, kind='projection',
        tensor=name, mask=mask,
    ))

  rows = []
  for config, quantized_projection, quantized_attention in CONFIGURATIONS:
    inputs = projected if quantized_projection else {name: arrays[name] for name in QKV}
    output = _run_attention(
        *(inputs[name] for name in QKV), bias, mask, event['scale'],
        mixed=quantized_attention, replayer=replayer,
    )
    rows.extend(_metric_rows(
        attention_reference, output, manifest, event, config=config,
        comparison=CAPTURE if config == 'native_bf16' else CANDIDATE,
        kind='attention', tensor='result', mask=mask,
    ))
  expected = arrays['activation'].shape[0] * query.shape[2] * (
      len(CONFIGURATIONS) + 1 + len(QKV)
  )
  if len(rows) + len(capture_rows) + len(projection_rows) != expected:
    raise ReplayError(f'{event["path"]}: incomplete metric coverage')
  return rows, capture_rows, projection_rows


def _base_key(row):
  return row['case'], row['recycle'], row['layer'], row['direction'], row['mask_group']


def _group_key(row):
  return (*_base_key(row), row['config'], row['comparison'], row['kind'], row['tensor'])


def _statistics(rows, metric):
  defined = [row for row in rows if row[metric] is not None]
  if not defined:
    return dict(worst=None, median=None, p95=None)
  values = [row[metric] for row in defined]
  return dict(
      worst=max(defined, key=lambda row: row[metric]),
      median=float(np.median(values)), p95=float(np.percentile(values, 95)),
  )


def compute_thresholds(capture_rows):
  """Apply the original 1.2x capture-error formula to fresh capture rows."""
  groups = {}
  for row in capture_rows:
    key = _base_key(row)
    groups.setdefault(key, []).append(row)
  thresholds = {}
  for key, rows in groups.items():
    relative = _statistics(rows, 'relative_l2')['worst']
    absolute = _statistics(rows, 'max_abs')['worst']
    if absolute is None:
      raise ReplayError(f'capture group has no finite max_abs: {key}')
    worst_relative = 0.0 if relative is None else relative['relative_l2']
    thresholds[key] = dict(
        head_rows=len(rows),
        capture_worst_relative_l2=worst_relative,
        capture_worst_relative_l2_row=relative,
        capture_worst_max_abs=absolute['max_abs'],
        capture_worst_max_abs_row=absolute,
        relative_l2_threshold=min(0.01, 1.2 * worst_relative),
        max_abs_threshold=1.2 * absolute['max_abs'],
    )
  return thresholds


def error_ratio(error, limit):
  if error is None or limit is None:
    return None
  if limit == 0.0:
    return 'inf' if error > 0.0 else 0.0
  return error / limit


def attach_thresholds(rows, thresholds):
  for row in rows:
    if row['kind'] == 'projection':
      row.update(
          relative_l2_threshold=None, max_abs_threshold=None,
          relative_l2_ratio=None, max_abs_ratio=None, gate_status='reported',
      )
      continue
    threshold = thresholds.get(_base_key(row))
    if threshold is None:
      raise ReplayError(f'missing threshold group {_base_key(row)}')
    for metric in ('relative_l2', 'max_abs'):
      limit = threshold[f'{metric}_threshold']
      row[f'{metric}_threshold'] = limit
      row[f'{metric}_ratio'] = error_ratio(row[metric], limit)
    if row['config'] == 'captured':
      row.update(
          relative_l2_threshold=threshold['relative_l2_threshold'],
          max_abs_threshold=threshold['max_abs_threshold'],
          gate_status='threshold_source',
      )
      continue
    violations = []
    for metric in ('relative_l2', 'max_abs'):
      limit = threshold[f'{metric}_threshold']
      if row[metric] is not None and row[metric] > limit:
        violations.append(metric)
    row.update(
        relative_l2_threshold=threshold['relative_l2_threshold'],
        max_abs_threshold=threshold['max_abs_threshold'],
        gate_status=(
            'nonfinite' if row['nonfinite_count'] else
            'failed' if violations else 'passed'
        ),
    )


def summarize(rows):
  grouped = {}
  for row in rows:
    grouped.setdefault(_group_key(row), []).append(row)
  summaries = []
  for key, items in grouped.items():
    group = dict(zip(
        ('case', 'recycle', 'layer', 'direction', 'mask_group', 'config',
         'comparison', 'kind', 'tensor'), key,
    ))
    group.update(
        head_rows=len(items),
        nonfinite_count=sum(row['nonfinite_count'] for row in items),
        undefined_relative_l2=sum(row['relative_l2'] is None for row in items),
    )
    for metric in ('relative_l2', 'max_abs'):
      statistics = _statistics(items, metric)
      worst = statistics['worst']
      group[f'{metric}_median'] = statistics['median']
      group[f'{metric}_p95'] = statistics['p95']
      group[f'worst_{metric}'] = None if worst is None else worst[metric]
      for field in ('source_event', 'i', 'head', 'query', 'channel'):
        group[f'worst_{metric}_{field}'] = None if worst is None else worst[
            'source_event' if field == 'source_event' else f'worst_{field}'
        ]
    thresholds = {
        (row['relative_l2_threshold'], row['max_abs_threshold']) for row in items
    }
    if len(thresholds) != 1:
      raise ReplayError(f'inconsistent thresholds for group {key}')
    relative_limit, absolute_limit = thresholds.pop()
    if group['kind'] == 'projection':
      relative_limit = absolute_limit = None
      group['violations'] = ''
      group['status'] = 'reported'
    else:
      if relative_limit is None or absolute_limit is None:
        raise ReplayError(f'missing attention threshold for group {key}')
      violations = []
      if group['worst_relative_l2'] is not None and group['worst_relative_l2'] > relative_limit:
        violations.append('relative_l2')
      if group['worst_max_abs'] is not None and group['worst_max_abs'] > absolute_limit:
        violations.append('max_abs')
      group['violations'] = ' '.join(violations)
      group['status'] = 'failed' if violations else 'passed'
    group['relative_l2_threshold'] = relative_limit
    group['max_abs_threshold'] = absolute_limit
    group['worst_relative_l2_ratio'] = error_ratio(group['worst_relative_l2'], relative_limit)
    group['worst_max_abs_ratio'] = error_ratio(group['worst_max_abs'], absolute_limit)
    if group['kind'] == 'attention':
      exceed = {metric: set() for metric in ('relative_l2', 'max_abs')}
      for index, row in enumerate(items):
        for metric, indices in exceed.items():
          value = row[metric]
          if value is not None and value > row[f'{metric}_threshold']:
            indices.add(index)
      group.update({f'{metric}_violation_rows': len(indices) for metric, indices in exceed.items()})
      group['violation_rows'] = len(exceed['relative_l2'] | exceed['max_abs'])
    summaries.append(group)
  return sorted(summaries, key=lambda group: (
      group['recycle'], group['layer'], DIRECTIONS.index(group['direction']),
      group['config'], group['kind'], group['tensor'], group['mask_group'],
  ))


def _threshold_rows(thresholds):
  rows = []
  for key, threshold in sorted(thresholds.items()):
    row = dict(zip(
        ('case', 'recycle', 'layer', 'direction', 'mask_group'), key,
    ))
    row.update(
        head_rows=threshold['head_rows'],
        capture_worst_relative_l2=threshold['capture_worst_relative_l2'],
        relative_l2_threshold=threshold['relative_l2_threshold'],
        capture_worst_max_abs=threshold['capture_worst_max_abs'],
        max_abs_threshold=threshold['max_abs_threshold'],
    )
    for metric in ('relative_l2', 'max_abs'):
      source = threshold[f'capture_worst_{metric}_row']
      for field in ('source_event', 'i', 'head', 'query', 'channel'):
        row[f'capture_worst_{metric}_{field}'] = None if source is None else source[
            'source_event' if field == 'source_event' else f'worst_{field}'
        ]
    rows.append(row)
  return rows


def _gate(summaries, thresholds):
  attention = [
      group for group in summaries
      if group['kind'] == 'attention' and group['config'] != 'captured'
  ]
  violation_count = sum(len(group['violations'].split()) for group in attention)
  nonfinite = any(group['nonfinite_count'] for group in attention)
  status = 'failed' if violation_count or nonfinite else 'passed'
  return dict(
      status=status,
      numeric_only=True,
      formula=dict(relative_l2='min(0.01, 1.2 * capture_worst_relative_l2)',
                   max_abs='1.2 * capture_worst_max_abs'),
      violation_count=violation_count,
      violation_rows=sum(group['violation_rows'] for group in attention),
      nonfinite_count=sum(group['nonfinite_count'] for group in attention),
      groups=attention,
      threshold_groups=_threshold_rows(thresholds),
  )


def _identity(row):
  return (
      row['case'], row['recycle'], row['layer'], row['direction'], row['config'],
      row['comparison'], row['kind'], row['tensor'], row['source_event'], row['i'],
      row['head'],
  )


def _event_shape(event):
  with np.load(event['path'], allow_pickle=False) as archive:
    if set(archive.files) != set(EVENT_FIELDS):
      raise ReplayError(f'{event["path"]}: event tensors differ from the contract')
    return archive['activation'].shape, archive['query'].shape


def _all_expected_rows(events, manifest):
  """Enumerate the exact row identities implied by one manifest."""
  expected = set()
  for event in events:
    activation_shape, query_shape = _event_shape(event)
    batch, length = activation_shape[:2]
    heads = query_shape[2]
    for batch_index in range(batch):
      for head in range(heads):
        common = (
            manifest['case'], event['recycle'], event['layer'], event['direction'],
            event['chunk_start'] + batch_index, head,
        )
        expected.add((
            *common[:4], 'captured', CAPTURE, 'attention', 'result',
            event['_path'], *common[4:],
        ))
        for config, _, _ in CONFIGURATIONS:
          comparison = CAPTURE if config == 'native_bf16' else CANDIDATE
          expected.add((
              *common[:4], config, comparison, 'attention', 'result',
              event['_path'], *common[4:],
          ))
        for name in QKV:
          expected.add((
              *common[:4], 'projection_only', PROJECTION, 'projection', name,
              event['_path'], *common[4:],
          ))
  return expected


def _json_ready(value):
  if isinstance(value, dict):
    return {
        key: _json_ready(item) for key, item in value.items()
        if not key.startswith('_')
    }
  if isinstance(value, (list, tuple)):
    return [_json_ready(item) for item in value]
  if isinstance(value, np.integer):
    return int(value)
  if isinstance(value, np.floating):
    return float(value)
  if isinstance(value, np.ndarray):
    return value.tolist()
  return value


def _write_json(path, value):
  with gzip.open(path, 'wt', encoding='utf-8') as handle:
    handle.write(json.dumps(_json_ready(value), indent=2, allow_nan=False) + '\n')


def _write_csv(path, fields, rows):
  with gzip.open(path, 'wt', encoding='utf-8', newline='') as handle:
    writer = csv.DictWriter(
        handle, fieldnames=fields, lineterminator='\n', extrasaction='ignore',
    )
    writer.writeheader()
    writer.writerows(_json_ready(rows))


def _source_hashes(manifest_path, manifest_digest, events):
  hashes = {str(manifest_path): manifest_digest}
  for event in events:
    hashes[str(event['path'])] = event['sha256']
    hashes[str(event['weights'])] = event['weights_sha256']
  return hashes


def _rehash(hashes):
  result = {}
  for path in hashes:
    try:
      result[path] = sha256(Path(path))
    except OSError:
      result[path] = None
  return result


def run_replay(manifest_path, output_dir, implementation):
  """Replay every manifest event and write compressed row and summary artifacts."""
  manifest_path = manifest_path.expanduser().resolve(strict=True)
  manifest, root, events, manifest_digest = load_manifest(manifest_path)
  output = output_dir.expanduser().resolve()
  if output == root or output.is_relative_to(root) or root.is_relative_to(output):
    raise ReplayError('output and manifest directories must be separate')
  output.mkdir(parents=True, exist_ok=False)

  replayer = (*make_replayer(implementation), implementation)
  before = _source_hashes(manifest_path, manifest_digest, events)
  attention_rows, capture_rows, projection_rows, failures = [], [], [], []
  for index, event in enumerate(events, 1):
    try:
      rows, captured, projections = replay_event(manifest, event, replayer)
    except Exception as exc:
      failures.append(dict(
          event=str(event['path']), error=f'{type(exc).__name__}: {exc}',
      ))
      print(f'FAILED {event["path"].name}: {failures[-1]["error"]}', file=sys.stderr)
      continue
    attention_rows.extend(rows)
    capture_rows.extend(captured)
    projection_rows.extend(projections)
    print(
        f'[{index}/{len(events)}] {event["path"].name}: '
        f'{len(captured) + len(rows) + len(projections)} rows', flush=True,
    )

  after = _rehash(before)
  all_rows = capture_rows + attention_rows + projection_rows
  try:
    thresholds = compute_thresholds(capture_rows)
    attach_thresholds(all_rows, thresholds)
  except ReplayError as exc:
    thresholds = {}
    failures.append(dict(event=None, error=f'{type(exc).__name__}: {exc}'))
  summaries = summarize(all_rows) if all_rows and thresholds else []
  gate = _gate(summaries, thresholds) if summaries else dict(
      status='not_run' if all_rows else 'failed', numeric_only=True,
      violation_count=0, nonfinite_count=0, groups=[], threshold_groups=[],
  )
  duplicates = sorted(
      key for key, count in Counter(_identity(row) for row in all_rows).items()
      if count > 1
  )
  integrity_reasons = []
  if failures:
    integrity_reasons.append('replay, source, or coverage verification failed')
  if duplicates:
    integrity_reasons.append('duplicate metric rows')
  try:
    expected = _all_expected_rows(events, manifest)
  except ReplayError as exc:
    expected = set()
    failures.append(dict(event=None, error=f'{type(exc).__name__}: {exc}'))
  if set(_identity(row) for row in all_rows) != expected:
    integrity_reasons.append('missing or unexpected metric rows')
  if after != before:
    integrity_reasons.append('source hashes changed during replay')
  if sum(row['nonfinite_count'] for row in all_rows):
    integrity_reasons.append('nonfinite activation, projection, or attention output')
  integrity = dict(
      status='failed' if integrity_reasons else 'passed', reasons=integrity_reasons,
  )

  try:
    _write_csv(output / 'metrics.csv.gz', METRIC_FIELDS, all_rows)
    _write_csv(output / 'groups.csv.gz', GROUP_FIELDS, summaries)
    _write_csv(output / 'thresholds.csv.gz', THRESHOLD_FIELDS, _threshold_rows(thresholds))
  except OSError as exc:
    raise ReplayError(f'cannot write replay artifacts: {exc}') from exc
  report = dict(
      schema_version=SCHEMA_VERSION,
      case=manifest['case'], seed=manifest['seed'], bucket=manifest['bucket'],
      checkpoint_sha256=manifest['checkpoint_sha256'],
      checkpoint_verification='manifest only; checkpoint file was not accessed',
      manifest=dict(path=str(manifest_path), sha256=manifest_digest),
      implementation=implementation,
      configurations=[name for name, _, _ in CONFIGURATIONS],
      projection=dict(comparison=PROJECTION, status='reported', rows=len(projection_rows),
                      groups=[group for group in summaries if group['kind'] == 'projection']),
      reference=dict(
          attention='verify.reference_head FP64; all-masked rows use broadcast mean(V)',
          projection='NumPy FP64 activation @ FP64 canonical weight',
      ),
      integrity=integrity,
      accuracy_gate=gate,
      events=len(events), rows=dict(
          capture=len(capture_rows), attention=len(attention_rows),
          projection=len(projection_rows), total=len(all_rows),
      ),
      failures=failures, groups=summaries,
      source_hashes=dict(before=before, after=after),
      environment=dict(
          platform=platform.platform(), python=sys.version, numpy=np.__version__,
          jax=jax.__version__, device=str(jax.devices()[0]),
      ),
      artifacts=dict(
          metrics='metrics.csv.gz', groups='groups.csv.gz',
          thresholds='thresholds.csv.gz', summary=f'reports/{manifest["case"]}.json.gz',
      ),
  )
  try:
    (output / 'reports').mkdir(exist_ok=True)
    _write_json(output / 'reports' / f'{manifest["case"]}.json.gz', report)
  except OSError as exc:
    raise ReplayError(f'cannot write replay report: {exc}') from exc
  return report


def _self_check():
  """Exercise the manifest, tensor, four-arm, all-mask, and hash paths."""
  with tempfile.TemporaryDirectory(prefix='qkv-w8a8-selfcheck-') as raw:
    workspace = Path(raw)
    root = workspace / 'manifest'
    root.mkdir()
    results = workspace / 'results'
    rng = np.random.default_rng(7)
    batch, length, heads, dim, channels = 2, 5, 4, 32, 32
    activation = _round_bf16(rng.standard_normal((batch, length, channels)))
    weights = {
        name: _round_bf16(rng.standard_normal((channels, heads, dim)) * 0.1)
        for name in QKV
    }
    projected = {name: projection_reference(activation, weight) for name, weight in weights.items()}
    query, key, value = (
        _round_bf16(projected[name]) for name in QKV
    )
    mask = np.ones((batch, 1, 1, length), bool)
    mask[1] = False
    bias = _round_bf16(rng.standard_normal((1, heads, length, length)) * 0.1)
    scale = dim ** -0.5
    replayer = (*make_replayer('xla'), 'xla')
    with _tokamax_argv():
      result = _run_attention(
          query, key, value, bias, mask, scale, mixed=False, replayer=replayer
      )

    event_path = root / 'event.npz'
    np.savez(
        event_path, activation=bf16_bits(activation), query=bf16_bits(query),
        key=bf16_bits(key), value=bf16_bits(value), bias=bf16_bits(bias),
        mask=mask, result=bf16_bits(result),
    )
    weight_path = root / 'weights.npz'
    np.savez(weight_path, **{name: bf16_bits(weight) for name, weight in weights.items()})
    manifest = dict(
        schema_version=SCHEMA_VERSION, case='synthetic', seed=7, bucket=8,
        checkpoint_sha256='0' * 64,
        events=[dict(
            recycle=10, layer=15, direction='starting', chunk_start=0,
            chunk_end=batch, path=event_path.name, weights=weight_path.name,
            sha256=sha256(event_path), weights_sha256=sha256(weight_path), scale=scale,
        )],
    )
    manifest_path = root / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with _tokamax_argv():
      report = run_replay(manifest_path, results, 'xla')
    if report['integrity']['status'] != 'passed':
      raise ReplayError(f'self-check integrity: {report["integrity"]["reasons"]}')
    expected_rows = batch * heads * (1 + len(CONFIGURATIONS) + len(QKV))
    if report['rows']['total'] != expected_rows:
      raise ReplayError('self-check row coverage')
    if {group['mask_group'] for group in report['groups']} != {'has_keys', 'all_masked'}:
      raise ReplayError('self-check mask grouping')
    native = [
        group for group in report['accuracy_gate']['groups']
        if group['config'] == 'native_bf16'
    ]
    if not native or any(group['status'] != 'passed' for group in native):
      raise ReplayError('self-check native BF16 did not pass its fresh-capture thresholds')
    threshold_rows = report['accuracy_gate']['threshold_groups']
    if len(threshold_rows) != 2:
      raise ReplayError('self-check threshold coverage')
    for row in threshold_rows:
      if row['relative_l2_threshold'] != min(
          0.01, 1.2 * row['capture_worst_relative_l2']
      ) or row['max_abs_threshold'] != 1.2 * row['capture_worst_max_abs']:
        raise ReplayError('self-check threshold formula')

    with _tokamax_argv():
      mixed = _run_attention(
          query, key, value, bias, mask, scale, mixed=True, replayer=replayer
      )
    mean_value = _round_bf16(value[1].astype(np.float64).mean(axis=0))
    if not np.allclose(mixed[1], mean_value, rtol=0, atol=2 ** -8):
      raise ReplayError('self-check all-masked mixed mean(V)')

    for name in ('metrics.csv.gz', 'groups.csv.gz', 'thresholds.csv.gz',
                 'reports/synthetic.json.gz'):
      path = results / name
      with gzip.open(path, 'rt', encoding='utf-8') as handle:
        if not handle.read(1):
          raise ReplayError(f'self-check empty artifact {name}')

    bad = json.loads(json.dumps(manifest))
    bad['events'][0]['sha256'] = '0' * 64
    bad_path = root / 'bad-manifest.json'
    bad_path.write_text(json.dumps(bad), encoding='utf-8')
    try:
      load_manifest(bad_path)
    except ReplayError:
      pass
    else:
      raise ReplayError('self-check accepted a bad event hash')
    print(
        'self-check passed: manifest/hashes, BF16 tensors, all-masked mean(V), '
        f'{len(CONFIGURATIONS)} configs, thresholds, compressed artifacts; '
        f'numeric_gate={report["accuracy_gate"]["status"]}'
    )
  return 0


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--manifest', type=Path, help='One replay manifest.json')
  parser.add_argument('--output-dir', type=Path)
  parser.add_argument(
      '--implementation', default='xla',
      choices=('xla', 'xla_chunked', 'triton', 'cudnn', 'mosaic'),
      help='Tokamax implementation for native BF16 attention arms',
  )
  parser.add_argument('--self-check', action='store_true', help='Run a synthetic self-check')
  args = parser.parse_args(argv)
  if args.self_check:
    if args.manifest is not None or args.output_dir is not None:
      parser.error('--self-check does not accept --manifest or --output-dir')
    try:
      return _self_check()
    except (OSError, ReplayError, ValueError) as exc:
      parser.error(str(exc))
  if args.manifest is None or args.output_dir is None:
    parser.error('--manifest and --output-dir are required')
  try:
    with _tokamax_argv():
      report = run_replay(args.manifest, args.output_dir, args.implementation)
  except (OSError, ReplayError, ValueError) as exc:
    parser.error(str(exc))
  gate = report['accuracy_gate']
  print(
      f'{report["events"]} events, {report["rows"]["attention"]} candidate rows, '
      f'{report["rows"]["projection"]} projection rows, '
      f'numeric_gate={gate["status"]} ({gate["violation_count"]} violations), '
      f'integrity={report["integrity"]["status"]}'
  )
  for reason in report['integrity']['reasons']:
    print(reason, file=sys.stderr)
  return 0 if report['integrity']['status'] == 'passed' else 1


if __name__ == '__main__':
  raise SystemExit(main())
