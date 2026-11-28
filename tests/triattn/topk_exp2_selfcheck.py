"""Self-contained validation of topk_shared numeric invariants (no full run)."""
import math
import sys

import numpy as np

import topk_shared as S
import verify


def tiny_case(rng=np.random.default_rng(0)):
  n, nv = 6, 5
  q = rng.standard_normal((n, 32)).astype(np.float32)
  k = rng.standard_normal((nv, 32)).astype(np.float32)
  b = rng.standard_normal((n, nv)).astype(np.float32)
  v = rng.standard_normal((nv, 32)).astype(np.float32)
  mask = np.zeros(nv, bool)
  mask[rng.choice(nv, 4, replace=False)] = True
  return q, k, b, v, mask


def main():
  # 1. Full-K FP64 reconstruction == FP64 reference O.
  q, k, b, v, mask = tiny_case()
  keys = S.valid_keys(mask)
  p, got = S.head_probabilities(q, k, b, mask, 0.5)
  assert np.array_equal(got, keys)
  vv = v[keys].astype(np.float64)
  O = S.reference_output(p, vv)
  full = S.support_outputs(p, vv, ks=(len(keys),))[len(keys)]['U']
  assert np.allclose(full, O, rtol=0, atol=1e-12), np.abs(full - O).max()
  print('full-K reconstruction ok', float(np.abs(full - O).max()))

  # 2. Tie-break: stable descending order picks smaller global key.
  p2 = np.array([[0.5, 0.5, 0.25, 0.25, 0.0]], np.float64)
  order = S.support_order(p2)[0]
  assert list(order[:2]) == [0, 1], order
  assert list(order[2:4]) == [2, 3], order
  print('tie-break ok', order.tolist())

  # 3. Compensation identity residual ~ 0.
  for K in (1, 2, 3, 4):
    out = S.support_outputs(p, vv, ks=(K,))[K]
    mean = vv.mean(axis=0)
    resid = S.compensation_identity(out['U'], O, out['eps'], mean)
    assert np.nanmax(np.abs(resid)) < 1e-12, np.nanmax(np.abs(resid))
    # renorm is U/(1-eps)
    assert np.allclose(out['renorm'] * out['retained_mass'][:, None], out['U'], atol=1e-12)
  print('compensation identity ok')

  # 4. eps = 0 returns U exactly (K = nvalid).
  out = S.support_outputs(p, vv, ks=(5,))[5]
  assert np.allclose(out['eps'], 0.0)
  assert np.allclose(out['mean_comp'], out['U'], atol=1e-15)
  print('eps=0 exact-U ok')

  # 5. mean_comp error norm == eps * ||tail - mean||.
  out = S.support_outputs(p, vv, ks=(2,))[2]
  mean = vv.mean(axis=0)
  tail = S.tail_mean(O, out['U'], out['eps'])
  gap_pred = out['eps'][:, None] * (mean[None, :] - tail)
  gap_actual = out['mean_comp'] - O
  assert np.allclose(gap_pred, gap_actual, atol=1e-12)
  print('mean_comp norm identity ok')

  # 6. All-masked / zero valid keys: mean over whole V axis, eps=1, U=0.
  allmask = np.zeros(6, bool)
  pz, kz = S.head_probabilities(q, k, b, allmask, 0.5)
  assert pz.shape == (6, 0) and S.valid_value_mean(v, allmask).shape == (32,)
  assert np.allclose(S.valid_value_mean(v, allmask), v.mean(axis=0, dtype=np.float64))
  print('all-masked ok')

  # 7. Zero-norm reference: row_errors returns relative_l2 None when error nonzero.
  e = S.row_errors(np.zeros((4, 3)), np.ones((4, 3), np.float32))
  assert e['relative_l2'] is None and e['max_abs'] == 1.0, e
  e2 = S.row_errors(np.zeros((4, 3)), np.zeros((4, 3), np.float32))
  assert e2['relative_l2'] == 0.0 and e2['max_abs'] == 0.0, e2
  print('zero-norm ok')

  # 8. BF16 rounding is idempotent and within expected tolerance.
  x = np.array([1.0, 1.0001, 3.14159, -2.71828], np.float32)
  r = S.bf16_round(x)
  assert np.array_equal(S.bf16_round(r), r)
  assert np.all(np.abs(r - x) <= 2 ** -8 * np.abs(x) + 1e-30)
  print('bf16 ok')

  # 9. verify.metrics agreement with reference_head on tiny case.
  ref = verify.reference_head(q, k, v, b, mask, 0.5)
  mine = O.astype(np.float32)
  m1, m2 = verify.metrics(ref, mine), S.row_errors(ref, mine)
  assert m1['relative_l2'] == m2['relative_l2'] and m1['max_abs'] == m2['max_abs']
  print('verify.metrics agreement ok')
  print('ALL SELFCHECKS PASSED')


if __name__ == '__main__':
  main()
