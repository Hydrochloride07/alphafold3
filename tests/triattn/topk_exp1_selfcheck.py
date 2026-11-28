#!/usr/bin/env python3
"""Self-contained validation of experiment-1 statistics (no full run).

Checks the pure statistics -- dropped-mass ordering / tie-break, overlap
metrics, head merging, the frequency-matched permutation control, Spearman NA
handling and the worst-ceil(1%) stable overlap -- on tiny synthetic rows, plus a
full-K FP64 reconstruction against the frozen ``verify`` reference semantics on
one real event.  Runs in seconds and never writes into the results directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _entry in (str(Path(__file__).resolve().parent), str(_REPO_ROOT / 'alphafold3'),
               str(_REPO_ROOT)):
  if _entry not in sys.path:
    sys.path.insert(0, _entry)

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402

import topk_exp1 as E  # noqa: E402
import verify  # noqa: E402


def check_metrics():
  source = np.array([True, True, False, False, False])
  target = np.array([True, False, True, False, False])
  m = E.overlap_metrics(source, target)
  assert m['source_bad'] == 2 and m['target_bad'] == 2 and m['both'] == 1, m
  assert abs(m['recall'] - 0.5) < 1e-12 and abs(m['precision'] - 0.5) < 1e-12
  assert abs(m['jaccard'] - 1 / 3) < 1e-12, m
  zero = E.overlap_metrics(np.zeros(4, bool), np.zeros(4, bool))
  assert zero['precision'] is None and zero['recall'] is None
  assert zero['jaccard'] is None and zero['prevalence'] == 0.0
  print('overlap metrics + zero-positive NA ok')


def check_head_merge():
  i = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0])
  j = np.array([0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5])
  bad = np.array([True, False, False, False, False, False, False, True,
                  False, False, True, False])
  merged = E.merge_heads(i, j, bad)
  assert list(merged) == [True, True, True], merged  # (0,0),(1,0),(0,5)
  print('head merge (i,j) OR ok')


def check_permutation():
  rng = np.random.default_rng(0)
  strata = np.tile(np.arange(4), 50)
  source = rng.random(len(strata)) < 0.3
  target = rng.random(len(strata)) < 0.3
  observed, summary, p_value = E.permutation_control(source, target, strata, 200, rng)
  assert observed['rows'] == len(strata)
  assert summary['jaccard']['low'] <= summary['jaccard']['median'] \
      <= summary['jaccard']['high']
  assert 0.0 < p_value <= 1.0
  # identical labels -> observed at/above the null upper bound, tiny p-value.
  observed2, summary2, p_value2 = E.permutation_control(source, source, strata, 200, rng)
  assert observed2['jaccard'] == 1.0 and p_value2 <= 0.02, (observed2, p_value2)
  print('permutation control ok', p_value, p_value2)


def check_spearman():
  assert abs(E.spearman(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) - 1.0) < 1e-12
  assert abs(E.spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) + 1.0) < 1e-12
  assert E.spearman(np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0])) is None
  assert E.spearman(np.array([1.0]), np.array([2.0])) is None
  # ties share the mean rank
  ranks = E.rank_average([1.0, 2.0, 2.0, 3.0])
  assert list(ranks) == [1.0, 2.5, 2.5, 4.0], ranks
  print('spearman + ties + constant/NA ok')


def check_worst_stable():
  source = np.array([0.9, 0.9, 0.9, 0.1])
  target = np.array([0.9, 0.9, 0.1, 0.9])
  i = np.array([0, 1, 2, 3])
  j = np.array([0, 0, 0, 0])
  h = np.array([0, 0, 0, 0])
  worst = E.worst_overlap_record(source, target, i, j, h, 'all')
  # ceil(0.01*4)=1 -> worst row of source is smallest (i,j,h)=(0,0,0); target too.
  assert worst['worst_count'] == 1 and worst['both'] == 1, worst
  print('worst-ceil(1%) stable overlap ok')


def check_full_k_reference():
  name, direction = 'theta', 'starting'
  events, _ = E.discover_config(name, 16, 10, direction)
  event = events[0]
  raw = verify.load_event(event)
  meta = event.record['metadata']
  scale = float(meta['scale'])
  q = verify.decode_bfloat16(raw['query'])
  k = verify.decode_bfloat16(raw['key'])
  v = verify.decode_bfloat16(raw['value'])
  bias = verify.decode_bfloat16(raw['bias'])[0]
  ids = np.flatnonzero(raw['mask'][0, 0, 0])
  query = q[0, ids].astype(np.float64)      # [n, 4, 32]
  key = k[0, ids].astype(np.float64)
  value = v[0, ids].astype(np.float64)
  keep = np.ones(len(ids), bool)
  for h in range(4):
    logits = query[:, h] @ key[:, h].T
    logits *= scale
    logits += bias[h][np.ix_(ids, ids)]
    logits -= logits.max(axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=1, keepdims=True)
    reference = verify.reference_head(
        query[:, h], key[:, h], value[:, h], bias[h][np.ix_(ids, ids)], keep, scale)
    rebuilt = logits @ value[:, h]
    assert np.allclose(rebuilt, reference, rtol=0, atol=1e-9), np.abs(
        rebuilt - reference).max()
  print('full-K FP64 reconstruction matches verify reference ok')


def main():
  check_metrics()
  check_head_merge()
  check_permutation()
  check_spearman()
  check_worst_stable()
  check_full_k_reference()
  print('topk_exp1 selfcheck passed')


if __name__ == '__main__':
  main()
