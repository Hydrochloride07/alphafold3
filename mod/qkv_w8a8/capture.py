"""Independent QKV W8A8 capture for native AF3 trunk triangle attention.

The module is deliberately non-invasive.  It temporarily wraps the existing
``GridSelfAttention._attention`` and Tokamax dot-product-attention callables,
so every saved operand comes from the same native attention execution.  It
does not replace or replay attention.

The historical ``数据抓取`` release supplies recycle/layer/chunk scopes through
``alphafold3.model.capture``.  A small no-op capture sink activates those
scopes while suppressing the release's own host callbacks.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import uuid

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.model import params as af3_params
from alphafold3.model.network import modules

try:
  from alphafold3.model import capture as _af3_capture
except ImportError:  # pragma: no cover - final runs use the historical release.
  _af3_capture = None


SCHEMA_VERSION = 1
RECYCLES = (8, 9, 10)
LAYERS = (8, 9, 10)
DIRECTIONS = ('starting', 'ending')
CHUNK_SIZE = 128
EVENT_KEYS = ('activation', 'query', 'key', 'value', 'bias', 'mask', 'result')
WEIGHT_KEYS = ('query', 'key', 'value')
_ATTENTION_MODULES = {'starting': 'pair_attention1', 'ending': 'pair_attention2'}
_PROJECTION_NAMES = {'q_projection': 'query', 'k_projection': 'key', 'v_projection': 'value'}
_LOCAL = ContextVar('qkv_w8a8_capture_metadata', default={})
_SITE = ContextVar('qkv_w8a8_attention_site', default=None)


class CaptureError(RuntimeError):
  """Raised when a capture cannot satisfy the manifest contract."""


def sha256_file(path: str | os.PathLike[str]) -> str:
  digest = hashlib.sha256()
  with Path(path).open('rb') as stream:
    for block in iter(lambda: stream.read(8 * 1024**2), b''):
      digest.update(block)
  return digest.hexdigest()


def checkpoint_sha256(model_dir: str | os.PathLike[str]) -> str:
  """Hashes the selected checkpoint files without inspecting their contents."""
  files, _ = af3_params.select_model_files(model_dir)
  if not files:
    raise FileNotFoundError(f'No model checkpoint files found in {model_dir}')
  digest = hashlib.sha256()
  for path in files:
    with Path(path).open('rb') as stream:
      for block in iter(lambda: stream.read(8 * 1024**2), b''):
        digest.update(block)
  return digest.hexdigest()


def _as_bits(value: np.ndarray, name: str) -> np.ndarray:
  value = np.asarray(value)
  if value.dtype.name != 'bfloat16':
    raise CaptureError(f'{name} must be native BF16, got {value.dtype}')
  bits = np.ascontiguousarray(value).view(np.uint16)
  if np.any((bits & np.uint16(0x7F80)) == np.uint16(0x7F80)):
    raise CaptureError(f'{name} contains a non-finite BF16 value')
  return bits


def _as_mask(value: np.ndarray) -> np.ndarray:
  value = np.asarray(value)
  if value.dtype != np.bool_:
    raise CaptureError(f'mask must be bool, got {value.dtype}')
  return np.ascontiguousarray(value)


def _array(value) -> np.ndarray:
  return np.asarray(value)


def _atomic_write(path: Path, writer) -> None:
  temporary = path.with_name(path.name + '.tmp')
  with temporary.open('wb') as stream:
    writer(stream)
    stream.flush()
    os.fsync(stream.fileno())
  os.replace(temporary, path)


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
  _atomic_write(path, lambda stream: np.savez(stream, **arrays))


def _atomic_json(path: Path, value) -> None:
  temporary = path.with_name(path.name + '.tmp')
  with temporary.open('w', encoding='utf-8') as stream:
    json.dump(value, stream, indent=2, allow_nan=False)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())
  os.replace(temporary, path)


def _split_projection_scope(scope: str) -> tuple[str, str] | None:
  for direction, module_name in _ATTENTION_MODULES.items():
    marker = f'/trunk_pairformer/{module_name}/'
    if marker not in scope:
      continue
    tail = scope.split(marker, 1)[1]
    if tail in _PROJECTION_NAMES:
      return direction, _PROJECTION_NAMES[tail]
  return None


def projection_weights(params: Mapping, layers: Sequence[int] = LAYERS):
  """Extracts canonical BF16 ``[C, H, D]`` Q/K/V weights for selected layers.

  AF3 stores Q and K projections as ``[..., H, D, C]`` and V as
  ``[..., C, H, D]``.  The returned matrices are always ``[C, H, D]`` and keep
  their original BF16 bit patterns as uint16 arrays.
  """
  found: dict[tuple[str, str], Mapping] = {}
  for scope, values in params.items():
    parsed = _split_projection_scope(scope)
    if parsed is None:
      continue
    if parsed in found:
      raise CaptureError(f'Duplicate checkpoint scope for {parsed}: {scope}')
    found[parsed] = values

  result = {}
  expected = {(direction, name) for direction in DIRECTIONS for name in WEIGHT_KEYS}
  if set(found) != expected:
    raise CaptureError(
        'Checkpoint is missing trunk Q/K/V projection scopes: '
        f'{sorted(expected - set(found))}'
    )
  for layer in layers:
    for direction in DIRECTIONS:
      matrices = {}
      for name in WEIGHT_KEYS:
        values = found[(direction, name)]
        if 'weights' not in values:
          raise CaptureError(f'Missing weights in checkpoint scope for {direction}/{name}')
        weight = np.asarray(values['weights'])
        if weight.ndim != 4:
          raise CaptureError(
              f'Expected layer-stacked {direction}/{name} weights, got {weight.shape}'
          )
        if not 0 <= layer < weight.shape[0]:
          raise CaptureError(f'Layer {layer} exceeds checkpoint layer count {weight.shape[0]}')
        selected = np.asarray(weight[layer])
        if name in ('query', 'key'):
          if selected.ndim != 3:
            raise CaptureError(f'Expected [H,D,C] for {name}, got {selected.shape}')
          selected = np.transpose(selected, (2, 0, 1))
        elif selected.ndim != 3:
          raise CaptureError(f'Expected [C,H,D] for {name}, got {selected.shape}')
        matrices[name] = _as_bits(selected, f'weights/{direction}/{name}')
      if not (matrices['query'].shape == matrices['key'].shape == matrices['value'].shape):
        raise CaptureError(f'Q/K/V canonical shapes differ for layer {layer}/{direction}')
      result[(layer, direction)] = matrices
  return result


def _as_int(value, name: str) -> int:
  array = np.asarray(value)
  if array.shape != () or array.dtype.kind not in 'iu':
    raise CaptureError(f'{name} must be a scalar integer, got {array!r}')
  return int(array.item())


def expected_chunks(bucket: int, chunk_size: int = CHUNK_SIZE) -> tuple[tuple[int, int], ...]:
  if bucket <= 0 or chunk_size <= 0:
    raise CaptureError('bucket and chunk_size must be positive')
  return tuple((start, min(start + chunk_size, bucket))
               for start in range(0, bucket, chunk_size))


class CaptureWriter:
  """Writes one independent event per selected native attention chunk."""

  def __init__(
      self,
      output_dir: str | os.PathLike[str],
      *,
      case: str,
      seed: int,
      bucket: int,
      checkpoint_sha256: str,
      weights: Mapping[tuple[int, str], Mapping[str, np.ndarray]],
      recycles: Sequence[int] = RECYCLES,
      layers: Sequence[int] = LAYERS,
      chunk_size: int = CHUNK_SIZE,
  ):
    self.root = Path(output_dir)
    if self.root.exists() and any(self.root.iterdir()):
      raise CaptureError(f'Output directory must be empty: {self.root}')
    self.root.mkdir(parents=True, exist_ok=True)
    (self.root / 'events').mkdir(exist_ok=True)
    (self.root / 'weights').mkdir(exist_ok=True)
    self.case = case
    self.seed = seed
    self.bucket = bucket
    self.checkpoint_sha256 = checkpoint_sha256
    self.recycles = tuple(recycles)
    self.layers = tuple(layers)
    self.chunk_size = chunk_size
    self.expected_chunks = expected_chunks(bucket, chunk_size)
    self._lock = threading.Lock()
    self._records: list[dict] = []
    self._seen = set()
    self._failed: BaseException | None = None
    self._weights = dict(weights)
    self._weight_records = {}

    required_weights = {(layer, direction) for layer in layers for direction in DIRECTIONS}
    if set(self._weights) != required_weights:
      raise CaptureError(
          'Weight set differs from selected layers/directions: '
          f'missing={sorted(required_weights - set(self._weights))}, '
          f'extra={sorted(set(self._weights) - required_weights)}'
      )
    for (layer, direction), matrices in sorted(self._weights.items()):
      if set(matrices) != set(WEIGHT_KEYS):
        raise CaptureError(f'Weight arrays for {layer}/{direction} must be Q/K/V')
      shapes = {np.asarray(matrices[name]).shape for name in WEIGHT_KEYS}
      if len(shapes) != 1 or len(next(iter(shapes))) != 3:
        raise CaptureError(f'Canonical weight shapes differ for {layer}/{direction}')
      relative = Path('weights') / f'layer-{layer:03d}-{direction}.npz'
      path = self.root / relative
      _save_npz(path, {name: np.asarray(matrices[name]) for name in WEIGHT_KEYS})
      digest = sha256_file(path)
      self._weight_records[(layer, direction)] = (relative.as_posix(), digest)

  def _event_name(self, recycle: int, layer: int, direction: str, start: int, end: int) -> str:
    return (f'r{recycle:02d}_l{layer:02d}_{direction}_'
            f'c{start:04d}-{end:04d}.npz')

  def write_event(
      self,
      activation,
      query,
      key,
      value,
      bias,
      mask,
      result,
      recycle,
      layer,
      chunk_start,
      chunk_end,
      *,
      direction: str,
  ) -> None:
    try:
      recycle = _as_int(recycle, 'recycle')
      layer = _as_int(layer, 'layer')
      start = _as_int(chunk_start, 'chunk_start')
      end = _as_int(chunk_end, 'chunk_end')
      if direction not in DIRECTIONS:
        raise CaptureError(f'Invalid direction {direction!r}')
      if recycle not in self.recycles or layer not in self.layers:
        raise CaptureError(f'Unexpected selected site recycle={recycle}, layer={layer}')
      if (start, end) not in self.expected_chunks:
        raise CaptureError(f'Unexpected chunk [{start}, {end})')
      identity = (recycle, layer, direction, start, end)
      activation = _array(activation)
      query = _array(query)
      key = _array(key)
      value = _array(value)
      bias = _array(bias)
      mask = _array(mask)
      result = _array(result)
      if activation.ndim != 3:
        raise CaptureError(f'activation must be [I,N,C], got {activation.shape}')
      batch, length, channels = activation.shape
      if (batch, length) != (end - start, self.bucket):
        raise CaptureError(
            f'activation shape {activation.shape} disagrees with chunk/bucket '
            f'{(end - start, self.bucket)}'
        )
      if query.ndim != 4 or query.shape[:2] != (batch, length):
        raise CaptureError(f'query must be [I,N,H,D], got {query.shape}')
      if any(_array(x).shape != query.shape for x in (key, value, result)):
        raise CaptureError('Q/K/V/result shapes differ')
      heads, dim = query.shape[-2:]
      if channels != heads * dim:
        raise CaptureError(f'activation channels {channels} != H*D {heads * dim}')
      if bias.shape != (1, heads, length, length):
        raise CaptureError(f'bias has shape {bias.shape}')
      if mask.shape != (batch, 1, 1, length):
        raise CaptureError(f'mask has shape {mask.shape}')
      scale = float(dim ** -0.5)
      if not math.isfinite(scale) or scale <= 0:
        raise CaptureError(f'Invalid scale {scale}')
      arrays = {
          'activation': _as_bits(activation, 'activation'),
          'query': _as_bits(query, 'query'),
          'key': _as_bits(key, 'key'),
          'value': _as_bits(value, 'value'),
          'bias': _as_bits(bias, 'bias'),
          'mask': _as_mask(mask),
          'result': _as_bits(result, 'result'),
      }
      with self._lock:
        if identity in self._seen:
          raise CaptureError(f'Duplicate event {identity}')
        self._seen.add(identity)
        relative = Path('events') / self._event_name(recycle, layer, direction, start, end)
        path = self.root / relative
        _save_npz(path, {name: arrays[name] for name in EVENT_KEYS})
        digest = sha256_file(path)
        weight_path, weight_digest = self._weight_records[(layer, direction)]
        self._records.append({
            'recycle': recycle,
            'layer': layer,
            'direction': direction,
            'chunk_start': start,
            'chunk_end': end,
            'path': relative.as_posix(),
            'weights': weight_path,
            'sha256': digest,
            'weights_sha256': weight_digest,
            'scale': scale,
        })
    except BaseException as error:
      self._failed = error
      raise

  def finalize(self) -> Path:
    if self._failed is not None:
      raise CaptureError('Capture writer failed before finalization') from self._failed
    expected = {
        (recycle, layer, direction, start, end)
        for recycle in self.recycles
        for layer in self.layers
        for direction in DIRECTIONS
        for start, end in self.expected_chunks
    }
    observed = {
        (record['recycle'], record['layer'], record['direction'],
         record['chunk_start'], record['chunk_end'])
        for record in self._records
    }
    if observed != expected or len(observed) != len(self._records):
      missing = sorted(expected - observed)
      extra = sorted(observed - expected)
      raise CaptureError(
          f'Exact coverage failed: events={len(self._records)}, '
          f'missing={missing[:5]}, extra={extra[:5]}'
      )
    records = sorted(
        self._records,
        key=lambda row: (row['recycle'], row['layer'], row['direction'],
                         row['chunk_start'], row['chunk_end']),
    )
    for record in records:
      event_path = self.root / record['path']
      weight_path = self.root / record['weights']
      if sha256_file(event_path) != record['sha256']:
        raise CaptureError(f'Event hash changed: {event_path}')
      if sha256_file(weight_path) != record['weights_sha256']:
        raise CaptureError(f'Weight hash changed: {weight_path}')
      with np.load(event_path, allow_pickle=False) as archive:
        if set(archive.files) != set(EVENT_KEYS):
          raise CaptureError(f'Event keys differ: {event_path}')
        for name in EVENT_KEYS:
          value = archive[name]
          expected_dtype = np.dtype(bool) if name == 'mask' else np.dtype(np.uint16)
          if value.dtype != expected_dtype:
            raise CaptureError(f'{event_path}: {name} has dtype {value.dtype}')
          if name != 'mask' and np.any(
              (value & np.uint16(0x7F80)) == np.uint16(0x7F80)
          ):
            raise CaptureError(f'{event_path}: non-finite {name}')
    document = {
        'schema_version': SCHEMA_VERSION,
        'case': self.case,
        'seed': self.seed,
        'bucket': self.bucket,
        'checkpoint_sha256': self.checkpoint_sha256,
        'events': records,
    }
    manifest = self.root / 'manifest.json'
    _atomic_json(manifest, document)
    return manifest


class _ScopeOnlySink:
  """Enables historical capture scopes without exporting release events."""

  pairformer_attention_i_step = None
  filters = {'stage': ['__qkv_w8a8_scope_only__']}

  def selection(self, stage):
    del stage
    return {}

  def begin(self, input_name=None, seed=None):
    del input_name, seed
    return 0

  def finish(self, invocation, failed=False):
    del invocation, failed

  def write(self, *args, **kwargs):
    raise AssertionError('Scope-only sink must never receive a capture event')


@contextmanager
def metadata_scope() -> Iterator[None]:
  """Activates release recycle/layer/chunk scopes and suppresses old exports."""
  if _af3_capture is None:
    raise CaptureError(
        'This capture requires the historical trunk-capture release with '
        'alphafold3.model.capture'
    )
  with _af3_capture.scope(session=_ScopeOnlySink()):
    yield


def _metadata(name: str):
  local = _LOCAL.get()
  if name in local:
    return local[name]
  if _af3_capture is None or _af3_capture.session() is None:
    return None
  return _af3_capture.current(name)


def _is_selected(name: str, allowed: Sequence[int]):
  value = _metadata(name)
  if value is None:
    raise CaptureError(f'Missing {name} capture scope')
  if isinstance(value, (int, np.integer)):
    return int(value) in allowed
  index = jnp.asarray(value)
  selected = jnp.asarray(False)
  for candidate in allowed:
    selected = jnp.logical_or(selected, index == candidate)
  return selected


def _check_tensor(value, name: str, ndim: int):
  if getattr(value, 'ndim', None) != ndim:
    raise CaptureError(f'{name} must be a rank-{ndim} JAX array')
  if getattr(value, 'dtype', None) != jnp.bfloat16:
    raise CaptureError(f'{name} must be BF16, got {value.dtype}')


@contextmanager
def native_attention_hooks(writer: CaptureWriter) -> Iterator[None]:
  """Wraps native GridSelfAttention without modifying model source files."""
  original_attention = modules.GridSelfAttention._attention
  original_dot_product_attention = modules.tokamax.dot_product_attention

  def attention(self, act, mask, bias):
    token = _SITE.set({
        'grid': self,
        'activation': act,
        'mask': mask,
        'bias': bias,
    })
    try:
      return original_attention(self, act, mask, bias)
    finally:
      _SITE.reset(token)

  def dot_product_attention(*args, **kwargs):
    result = original_dot_product_attention(*args, **kwargs)
    site = _SITE.get()
    if site is None:
      return result
    try:
      initializing = hk.running_init()
    except ValueError:
      initializing = False
    if initializing:
      return result
    stage = _metadata('stage')
    if stage != 'trunk':
      return result
    module_name = getattr(site['grid'], 'module_name', '')
    parts = module_name.split('/')
    if parts[-1] not in _ATTENTION_MODULES.values():
      return result
    # Historical capture names the full path.  On an ordinary release the
    # transient ``_attention`` context exposes only its bare child name, while
    # the enclosing scope adapter already limits us to the trunk pairformer.
    if len(parts) > 1 and parts[-2] != 'trunk_pairformer':
      return result
    direction = 'starting' if parts[-1] == 'pair_attention1' else 'ending'
    if bool(site['grid'].transpose) != (direction == 'ending'):
      raise CaptureError(
          f'Grid attention transpose disagrees with module name {module_name}'
      )
    query = kwargs.get('query', args[0] if len(args) > 0 else None)
    key = kwargs.get('key', args[1] if len(args) > 1 else None)
    value = kwargs.get('value', args[2] if len(args) > 2 else None)
    if query is None or key is None or value is None:
      raise CaptureError('Native dot-product attention lacks query/key/value')
    recycle = _metadata('recycle')
    layer = _metadata('layer')
    start = _metadata('chunk_start')
    end = _metadata('chunk_end')
    if recycle is None or layer is None or start is None or end is None:
      raise CaptureError('Native attention is missing recycle/layer/chunk metadata')
    if isinstance(recycle, int) and recycle not in writer.recycles:
      return result
    if isinstance(layer, int) and layer not in writer.layers:
      return result
    selected = jnp.logical_and(
        _is_selected('recycle', writer.recycles),
        _is_selected('layer', writer.layers),
    )
    activation = site['activation']
    bias = kwargs.get('bias')
    mask = kwargs.get('mask')
    if bias is None or mask is None:
      raise CaptureError('Native dot-product attention lacks bias or mask')
    _check_tensor(activation, 'activation', 3)
    _check_tensor(query, 'query', 4)
    _check_tensor(key, 'key', 4)
    _check_tensor(value, 'value', 4)
    _check_tensor(bias, 'bias', 4)
    _check_tensor(result, 'result', 4)
    if mask.dtype != jnp.bool_:
      raise CaptureError(f'mask must be bool, got {mask.dtype}')

    def write_selected():
      jax.debug.callback(
          functools.partial(writer.write_event, direction=direction),
          activation, query, key, value, bias, mask, result,
          recycle, layer, start, end, ordered=True,
      )
      return None

    jax.lax.cond(selected, write_selected, lambda: None)
    return result

  modules.GridSelfAttention._attention = attention
  modules.tokamax.dot_product_attention = dot_product_attention
  try:
    yield
    jax.effects_barrier()
  finally:
    modules.GridSelfAttention._attention = original_attention
    modules.tokamax.dot_product_attention = original_dot_product_attention


def self_check(root: str | os.PathLike[str] | None = None) -> dict:
  """Small synthetic contract check without model weights or native data."""
  if root is None:
    root = Path('/tmp') / f'qkv-w8a8-selfcheck-{uuid.uuid4().hex}'
  root = Path(root)
  length, heads, dim, channels = 4, 2, 3, 6
  rng = np.random.default_rng(7)
  weights = {}
  for layer in LAYERS:
    for direction in DIRECTIONS:
      matrices = {
          name: rng.standard_normal((channels, heads, dim)).astype(np.float32)
          for name in WEIGHT_KEYS
      }
      weights[(layer, direction)] = {
          name: _as_bits(value.astype(jnp.bfloat16), f'weights/{name}')
          for name, value in matrices.items()
      }
  writer = CaptureWriter(
      root, case='synthetic', seed=7, bucket=length,
      checkpoint_sha256='0' * 64, weights=weights, chunk_size=length,
  )
  mask = np.ones((length, 1, 1, length), bool)
  bias = np.zeros((1, heads, length, length), jnp.bfloat16)
  activation = np.zeros((length, length, channels), jnp.bfloat16)
  query = np.zeros((length, length, heads, dim), jnp.bfloat16)
  for recycle in RECYCLES:
    for layer in LAYERS:
      for direction in DIRECTIONS:
        writer.write_event(
            activation, query, query, query, bias, mask, query,
            recycle, layer, 0, length, direction=direction,
        )
  manifest = writer.finalize()
  document = json.loads(manifest.read_text(encoding='utf-8'))
  if len(document['events']) != len(RECYCLES) * len(LAYERS) * len(DIRECTIONS):
    raise CaptureError('Self-check event count failed')
  return document
