#!/usr/bin/env python3
"""Benchmark warmed triangle attention on the frozen accuracy-gate captures."""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from absl import flags
import jax
import jax.numpy as jnp

import verify


ROUNDS = (1, 2, 3)
TOKAMAX_BACKENDS = ('xla', 'triton', 'cudnn')
METRIC = {'wall': 'wall_ms', 'gpu': 'gpu_kernel_sum_ms'}
OPERANDS = (*verify.QKV, 'bias', 'mask')


@dataclass(frozen=True)
class Variant:
  name: str
  implementation: str
  kernel_spec: str | None = None

  @classmethod
  def parse(cls, name):
    if name.startswith('tokamax:'):
      implementation = name.removeprefix('tokamax:')
      if implementation not in TOKAMAX_BACKENDS:
        raise argparse.ArgumentTypeError(f'Unknown Tokamax backend: {implementation!r}')
      return cls(name, implementation)
    module, separator, function = name.partition(':')
    if not separator or not function.isidentifier() or not all(
        part.isidentifier() for part in module.split('.')
    ):
      raise argparse.ArgumentTypeError('Expected tokamax:BACKEND or MODULE:FUNCTION')
    return cls(name, 'xla', name)

  def source(self):
    if self.kernel_spec is None:
      return {'name': self.name}
    verify.triangle_attention.load_kernel(self.kernel_spec)
    module = sys.modules[self.kernel_spec.partition(':')[0]]
    filename = getattr(module, '__file__', None)
    source = {'name': self.name}
    if filename and Path(filename).is_file():
      source.update(module_file=filename, source_sha256=verify.sha256(Path(filename)))
    return source


def select_events(root, baseline, smoke):
  names = ('theta',) if smoke else tuple(verify.RUNS)
  directions = ('ending',) if smoke else tuple(verify.DIRECTIONS)
  events, manifests = verify.discover(root, names, directions)
  counts = len(events), sum(len(event.indices) for event in events)
  expected = (1, 128) if smoke else (30, 1300)
  if counts != expected:
    raise ValueError(f'Expected {expected} events and indices, found {counts}')
  if baseline['version'] != verify.accuracy_gate.BASELINE_VERSION:
    raise ValueError('Unsupported frozen accuracy baseline version')
  sources = dict(manifests)
  event_hashes = {}
  for event in events:
    for path, digest in (
        (event.path, verify.sha256(event.path)),
        (event.path.with_suffix('.json'), event.record_digest),
    ):
      relative = path.relative_to(root).as_posix()
      if baseline['source_hashes'].get(relative) != digest:
        raise ValueError(f'Frozen accuracy baseline hash mismatch: {relative}')
      sources[path] = digest
      event_hashes[relative] = digest
  if not smoke and event_hashes != baseline['source_hashes']:
    raise ValueError('Full replay must match the frozen baseline event set')
  return events, {path.relative_to(root).as_posix(): digest for path, digest in sources.items()}


def prepare_events(events, device):
  prepared = []
  for event in events:
    raw = verify.load_event(event)
    operands = jax.device_put({name: raw[name] for name in OPERANDS}, device)
    jax.block_until_ready(operands)
    prepared.append((operands, float(event.record['metadata']['scale'])))
  return prepared


def wall_sample(run, operands, scale):
  jax.block_until_ready(run(**operands, scale=scale))
  start = time.perf_counter_ns()
  output = jax.block_until_ready(run(**operands, scale=scale))
  elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
  return output, {'wall_ms': elapsed_ms}


def gpu_sample(run, operands, scale):
  # The JAX profiler warms the same callable before enabling CUPTI.
  output, timings = run(**operands, scale=scale)
  if not timings:
    raise RuntimeError('CUPTI returned no kernel timing records')
  kernels = [{'name': name, 'duration_ms': duration} for name, duration in timings]
  durations = [kernel['duration_ms'] for kernel in kernels]
  total = math.fsum(durations)
  if not math.isfinite(total) or total <= 0 or any(duration < 0 for duration in durations):
    raise RuntimeError('CUPTI returned invalid kernel durations')
  return output, {'gpu_kernel_sum_ms': total, 'kernels': kernels}


def measure_suite(mode, replayers, prepared, event_ids):
  if mode == 'gpu':
    from jax.experimental.mosaic.gpu import profiler

    replayers = {
        name: profiler.measure(run, aggregate=False) for name, run in replayers.items()
    }
  sample = gpu_sample if mode == 'gpu' else wall_sample
  for round_number in ROUNDS:
    for name, run in replayers.items():
      for event_id, (operands, scale) in zip(event_ids, prepared, strict=True):
        try:
          output, timing = sample(run, operands, scale)
          if output.shape != operands['query'].shape or output.dtype != jnp.bfloat16:
            raise ValueError(f'Unexpected output shape or dtype: {output.shape}, {output.dtype}')
        except Exception as error:
          raise RuntimeError(f'{mode} round {round_number}, {name}, {event_id}: {error}') from error
        # Keep output lifetimes consistent between the wall and GPU calls.
        del output
        yield dict(mode=mode, round=round_number, variant=name, event_id=event_id, **timing)


def summarize(records, event_ids, variant_names, modes):
  observed = {}
  for row in records:
    key = row['mode'], row['round'], row['variant'], row['event_id']
    if key in observed:
      raise ValueError(f'Duplicate timing sample: {key}')
    observed[key] = row[METRIC[row['mode']]]
  if len(observed) != len(modes) * len(ROUNDS) * len(variant_names) * len(event_ids):
    raise ValueError('Timing sample count does not match the benchmark schedule')
  result = {}
  for mode in modes:
    result[METRIC[mode]] = variants = {}
    for name in variant_names:
      by_round = [
          [observed[mode, round_number, name, event_id] for event_id in event_ids]
          for round_number in ROUNDS
      ]
      variants[name] = dict(
          samples=len(ROUNDS) * len(event_ids),
          event_medians_ms=[statistics.median(values) for values in zip(*by_round, strict=True)],
          round_totals_ms=[math.fsum(values) for values in by_round],
      )
  return result


def write_json(path, data):
  path.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--variant', type=Variant.parse, action='append', required=True,
                      help='tokamax:BACKEND or MODULE:FUNCTION, in execution order')
  parser.add_argument('--timing', choices=('wall', 'gpu', 'both'), default='both',
                      help='Synchronized wall clock, CUPTI kernels, or separate passes for both')
  parser.add_argument('--smoke', action='store_true', help='Only replay theta ending, i=0')
  parser.add_argument('--capture-root', type=Path, default=verify.DEFAULT_CAPTURE_ROOT)
  parser.add_argument('--accuracy-baseline', type=Path, default=verify.DEFAULT_ACCURACY_BASELINE)
  parser.add_argument('--output-dir', required=True, type=Path)
  args = parser.parse_args(argv)
  variant_names = [variant.name for variant in args.variant]
  if len(set(variant_names)) != len(variant_names):
    parser.error('--variant values must be unique')
  if not flags.FLAGS.is_parsed():
    flags.FLAGS(sys.argv[:1])
  modes = ('wall', 'gpu') if args.timing == 'both' else (args.timing,)
  try:
    root = args.capture_root.expanduser().resolve(strict=True)
    output = args.output_dir.expanduser().resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
      raise ValueError('Output and capture directories must be separate')
    output.mkdir(parents=True, exist_ok=False)
  except (OSError, ValueError) as error:
    parser.error(str(error))

  report = dict(
      passed=False, scope='smoke' if args.smoke else 'full',
      variants=variant_names, modes=modes, rounds=ROUNDS, sample_count=0,
  )
  sources = {}
  error_message = None
  try:
    baseline_path = args.accuracy_baseline.expanduser().resolve(strict=True)
    baseline_bytes = baseline_path.read_bytes()
    baseline_digest = hashlib.sha256(baseline_bytes).hexdigest()
    report['accuracy_baseline_sha256'] = baseline_digest
    events, sources = select_events(root, json.loads(baseline_bytes), args.smoke)
    event_ids = [event.record['event_id'] for event in events]
    if len(set(event_ids)) != len(event_ids):
      raise ValueError('Duplicate event IDs in the selected capture set')
    report.update(event_ids=event_ids, event_count=len(events),
                  i_count=sum(len(event.indices) for event in events))
    try:
      device = (jax.devices('cuda') if 'gpu' in modes else jax.devices())[0]
    except (RuntimeError, IndexError) as error:
      if 'gpu' in modes:
        raise RuntimeError(f'GPU timing requires a usable JAX CUDA device: {error}') from error
      raise
    report['environment'] = dict(
        device=str(device), device_kind=device.device_kind,
        variables={name: os.environ[name] for name in (
            'CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'XLA_FLAGS',
            'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
        ) if name in os.environ},
        **{name: importlib.metadata.version(name) for name in ('jax', 'jaxlib', 'tokamax')},
    )
    report['variant_sources'] = [variant.source() for variant in args.variant]
    replayers = {
        variant.name: verify.make_replayer(variant.implementation, variant.kernel_spec)
        for variant in args.variant
    }
    prepared = prepare_events(events, device)
    records = []
    with (output / 'samples.jsonl').open('w', encoding='utf-8', buffering=1) as handle:
      for mode in modes:
        print(f'{mode}: {len(events)} events, {len(replayers)} variants, {len(ROUNDS)} rounds',
              flush=True)
        for row in measure_suite(mode, replayers, prepared, event_ids):
          handle.write(json.dumps(row, allow_nan=False) + '\n')
          # The summary only needs scalar samples. Kernel details remain in JSONL.
          records.append({key: value for key, value in row.items() if key != 'kernels'})
          report['sample_count'] += 1
    report['timings'] = summarize(records, event_ids, variant_names, modes)
  except Exception as error:
    error_message = f'{type(error).__name__}: {error}'

  if sources:
    after = {}
    for relative in sources:
      try:
        after[relative] = verify.sha256(root / relative)
      except OSError:
        after[relative] = None
    try:
      baseline_after = verify.sha256(baseline_path)
    except OSError:
      baseline_after = None
    write_json(output / 'input_hashes.json', dict(before=sources, after=after,
                                                 baseline_before=baseline_digest,
                                                 baseline_after=baseline_after))
    report['inputs_unchanged'] = sources == after and baseline_digest == baseline_after
    if not report['inputs_unchanged']:
      hash_error = 'Source hashes changed'
      error_message = f'{error_message}. {hash_error}' if error_message else hash_error
  report.update(passed=error_message is None, error=error_message)
  write_json(output / 'run_summary.json', report)
  if error_message:
    print(error_message, file=sys.stderr)
    return 1
  print(f'{report["sample_count"]} timing samples written to {output}', flush=True)
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
