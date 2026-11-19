"""Regression tests for the benchmark's frozen inputs and timing schedule."""

import json
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

import benchmark
import verify


def test_frozen_events_and_hashes():
  baseline = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())
  events, hashes = benchmark.select_events(verify.DEFAULT_CAPTURE_ROOT, baseline, smoke=False)
  assert len(events) == 30
  assert sum(len(event.indices) for event in events) == 1300
  assert len(hashes) == 63
  assert {path: digest for path, digest in hashes.items() if not path.endswith('.jsonl')} == (
      baseline['source_hashes']
  )

  smoke_events, smoke_hashes = benchmark.select_events(
      verify.DEFAULT_CAPTURE_ROOT, baseline, smoke=True,
  )
  assert smoke_events == [events[1]]
  assert len(smoke_hashes) == 3
  bad_path = smoke_events[0].path.relative_to(verify.DEFAULT_CAPTURE_ROOT).as_posix()
  baseline['source_hashes'][bad_path] = 'bad'
  with pytest.raises(ValueError, match='baseline hash mismatch'):
    benchmark.select_events(verify.DEFAULT_CAPTURE_ROOT, baseline, smoke=True)


def test_round_variant_event_order_and_summaries(monkeypatch):
  query = SimpleNamespace(shape=(1, 128, 4, 32), dtype=jnp.bfloat16)
  event_ids = ['event-1', 'event-2']
  prepared = [({'query': query}, 0.25), ({'query': query}, 0.5)]
  functions = {'second': lambda: None, 'first': lambda: None}
  sequence = iter(range(1, 13))
  calls = []

  def fake_sample(run, operands, scale):
    calls.append((run, scale))
    return operands['query'], {'wall_ms': next(sequence)}

  monkeypatch.setattr(benchmark, 'wall_sample', fake_sample)
  records = list(benchmark.measure_suite('wall', functions, prepared, event_ids))
  expected = [(r, variant, event_id) for r in (1, 2, 3)
              for variant in functions for event_id in event_ids]
  assert [(row['round'], row['variant'], row['event_id']) for row in records] == expected
  assert calls == [(function, scale) for _ in (1, 2, 3) for function in functions.values()
                   for _, scale in prepared]
  summaries = benchmark.summarize(records, event_ids, list(functions), ('wall',))['wall_ms']
  assert summaries['second'] == {
      'samples': 6, 'event_medians_ms': [5, 6], 'round_totals_ms': [3, 11, 19],
  }
  assert summaries['first']['event_medians_ms'] == [7, 8]
  with pytest.raises(ValueError, match='Duplicate timing sample'):
    benchmark.summarize([*records[:-1], records[0]], event_ids, list(functions), ('wall',))


def test_gpu_sample_uses_kernel_durations():
  output = object()
  sample, timing = benchmark.gpu_sample(
      lambda **_: (output, [('kernel-a', 0.125), ('kernel-b', 0.25)]), {}, 1.0,
  )
  assert sample is output
  assert timing == {
      'gpu_kernel_sum_ms': 0.375,
      'kernels': [dict(name='kernel-a', duration_ms=0.125), dict(name='kernel-b', duration_ms=0.25)],
  }
  with pytest.raises(RuntimeError, match='no kernel timing records'):
    benchmark.gpu_sample(lambda **_: (output, None), {}, 1.0)
  with pytest.raises(RuntimeError, match='invalid kernel durations'):
    benchmark.gpu_sample(lambda **_: (output, [('kernel', float('nan'))]), {}, 1.0)
