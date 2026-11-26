#!/usr/bin/env python3
"""Check residual ranges, gate endpoints, and scalar StableHLO branches."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mod.triattn import sageattention2pp_qk_quarot as quarot
from mod.triattn import sageattention2pp_qk_quarot_gated as gated


_SCALE = 32 ** -0.5
_ROLES = ('main', 'k_residual_dot', 'q_residual_dot')


def _children(region):
  return (op.operation for block in region.blocks for op in block.operations)


def _walk(op, cases=()):
  yield op, cases
  for index, region in enumerate(op.regions):
    nesting = (*cases, (op, index)) if op.name == 'stablehlo.case' else cases
    for child in _children(region):
      yield from _walk(child, nesting)


def _is_int_dot(op):
  return (
      op.name == 'stablehlo.dot_general'
      and all(str(value.type).endswith('xi8>') for value in op.operands)
      and str(op.results[0].type).endswith('xi32>')
  )


def _case_predicate(case):
  selector = case.operands[0]
  convert = selector.owner
  if str(selector.type) != 'tensor<i32>' or convert.name != 'stablehlo.convert':
    raise AssertionError(f'Expected a scalar canonical StableHLO case index: {selector}')
  return convert.operands[0]


def _branch_counts(case, matches):
  return [sum(matches(descendant)
              for nested in _children(region) for descendant, _ in _walk(nested))
          for region in case.regions]


def _inspect_hlo(module, uses_gate):
  """The two gated products must each have their own scalar comparison and branch."""
  dots = {}
  counts = Counter()
  dot_cases = {}
  quantization = {}
  for op, cases in _walk(module.operation):
    if op.name == 'stablehlo.case':
      predicate = _case_predicate(op)
      comparison = predicate.owner
      if (getattr(comparison, 'name', None) == 'stablehlo.compare'
          and all(str(value.type) == 'tensor<f32>' for value in comparison.operands)):
        carrier = str(op.results[0].type)
        role = {'tensor<64x32xi8>': 'k', 'tensor<128x32xi8>': 'q'}[carrier]
        branches = _branch_counts(op, lambda child: child.name == 'stablehlo.convert'
                                   and str(child.results[0].type) == carrier)
        direction = str(comparison.attributes['comparison_direction'])
        if str(predicate.type) != 'tensor<i1>' or branches != [0, 1] or 'GT' not in direction:
          raise AssertionError(f'Unexpected residual quantization gate: {carrier}, {branches}')
        if role in quantization:
          raise AssertionError(f'Duplicate {role} residual quantization gate')
        quantization[role] = dict(
            predicate_type=str(predicate.type), direction=direction,
            branch_int8_conversion_counts=branches,
        )
    if not _is_int_dot(op):
      continue
    location = str(op.location)
    role = next((name for name in _ROLES[1:] if name in location), 'main')
    counts[role] += 1
    comparisons = []
    for case, region_index in cases:
      if not any(scope in str(case.location) for scope in _ROLES[1:]):
        continue
      predicate = _case_predicate(case)
      branches = _branch_counts(case, _is_int_dot)
      metadata = dict(
          predicate_type=str(predicate.type), branch_index=region_index,
          branch_int8_dot_counts=branches,
      )
      if metadata['predicate_type'] != 'tensor<i1>' or region_index != 1 or branches != [0, 1]:
        raise AssertionError(f'Unexpected MSE dot branch: {metadata}')
      dot_cases[role] = case
      comparisons.append(metadata)
    if len(comparisons) != int(uses_gate and role != 'main'):
      raise AssertionError(f'{role} has unexpected MSE branch nesting: {comparisons}')
    dots[role] = dict(
        operands=[str(value.type) for value in op.operands], result=str(op.results[0].type),
        mse_branches=comparisons,
    )
  if counts != dict.fromkeys(_ROLES, 1):
    raise AssertionError(f'Unexpected compiled INT8 dots: {counts}')
  if uses_gate and dot_cases['q_residual_dot'] == dot_cases['k_residual_dot']:
    raise AssertionError('Q and K residuals share a branch')
  if tuple(dots) != _ROLES:
    raise AssertionError(f'Expected Q0K0, Q0K1, Q1K0 accumulation order, got {tuple(dots)}')
  if set(quantization) != ({'q', 'k'} if uses_gate else set()):
    raise AssertionError(f'Unexpected residual quantization branch coverage: {quantization}')
  return dots, quantization


def _check_lowering(output):
  length = 512
  qkv = jax.ShapeDtypeStruct((1, length, 4, 32), jnp.bfloat16)
  bias = jax.ShapeDtypeStruct((1, 4, length, length), jnp.bfloat16)
  mask = jax.ShapeDtypeStruct((1, 1, 1, length), jnp.bool_)
  source_root = Path(__file__).resolve().parents[2]
  reports = []
  for bits in (4, 8):
    for threshold in (None, 1e-5):
      attention = partial(gated.attention, scale=_SCALE, residual_bits=bits,
                          q_mse=threshold, k_mse=threshold)
      lowered = jax.jit(attention).lower(query=qkv, key=qkv, value=qkv, bias=bias, mask=mask)
      module = lowered.compiler_ir(dialect='stablehlo')
      dots, quantization = _inspect_hlo(module, uses_gate=threshold is not None)
      name = f'int{bits}-{"full" if threshold is None else "mse"}.stablehlo.mlir'
      assembly = module.operation.get_asm(enable_debug_info=True)
      (output / name).write_text(assembly.replace(f'{source_root}/', ''), encoding='utf-8')
      reports.append(dict(residual_bits=bits, threshold_q=threshold, threshold_k=threshold,
                          shape=list(qkv.shape), dots=dots,
                          quantization_gates=quantization, stablehlo=name))
  return reports


def _check_residual_range():
  error = jnp.asarray([[-3, -2, -0.5, 0, 0.5, 2, 3], [0] * 7], dtype=jnp.float32)
  reports = []
  for bits, limit in ((4, 7), (8, 127)):
    values, scales = gated._residual(error, float(limit))
    expected_scale = np.array([[3 / limit], [1]], dtype=np.float32)
    expected_values = np.rint(np.asarray(error) / expected_scale).astype(np.int8)
    if values.dtype != jnp.int8:
      raise AssertionError(f'Residual has unexpected carrier dtype: {values.dtype}')
    np.testing.assert_array_equal(values, expected_values)
    np.testing.assert_allclose(scales, expected_scale, rtol=1e-7, atol=0)
    reports.append(dict(residual_bits=bits, storage_dtype=str(values.dtype),
                        smallest=int(values.min()), largest=int(values.max()),
                        row_scales=np.asarray(scales).ravel().tolist()))
  return reports


def _check_scores(query, key, mask, keep):
  q = np.asarray(query[0]).transpose(1, 0, 2)
  k = np.asarray(key[0]).transpose(1, 0, 2)
  count = q.shape[1]
  matrices = quarot.rotation_matrices('hadamard', 0, dtype=np.float32)

  def score(centered):
    if not centered.shape[1]:
      return np.full(centered.shape[0], np.nan)
    rotated = centered @ matrices
    scale = np.max(np.abs(rotated), axis=-1, keepdims=True) / np.float32(127)
    scale = np.where(scale > 0, scale, 1.0)
    quantized = np.rint(np.clip(rotated / scale, -127.0, 127.0))
    return np.mean((rotated - quantized * scale) ** 2, axis=(1, 2))

  # The final Q mean uses the full padded tile, while the score excludes padding.
  q_expected = []
  for start in range(0, count, 128):
    query_tile = q[:, start:start + 128]
    mean = query_tile.sum(axis=1, keepdims=True) / np.float32(128)
    q_expected.append(score(query_tile - mean))
  k = k - k[:, keep[0]].mean(axis=1, keepdims=True)
  k_expected = [score(k[:, start:start + 64][:, keep[0, start:start + 64]])
                for start in range(0, count, 64)]
  actual = jax.jit(gated.tile_scores)(query, key, mask)
  checks = []
  for name, observed, tiles in zip(('q', 'k'), actual, (q_expected, k_expected), strict=True):
    expected = np.stack(tiles, axis=-1)
    expected = np.stack([expected, np.full_like(expected, np.nan)])
    np.testing.assert_allclose(observed, expected, atol=2e-8, rtol=1e-4, equal_nan=True)
    checks.append(dict(operand=name, shape=list(observed.shape),
                       finite_tiles=int(np.isfinite(observed).sum()),
                       max_abs=float(np.nanmax(np.abs(observed - expected)))))
  return checks


def _check_numerics():
  length = 129
  shape = (2, length, 4, 32)
  rng = np.random.default_rng(613)
  query = jnp.asarray(rng.normal(0.5, 0.9, shape), jnp.float32)
  key = jnp.asarray(rng.normal(-0.8, 1.1, shape), jnp.float32)
  value = jnp.asarray(rng.normal(0.2, 0.8, shape), jnp.float32)
  bias = jnp.asarray(rng.normal(0, 0.5, (1, 4, length, length)), jnp.float32)
  keep = np.stack([np.arange(length) % 3 != 0, np.zeros(length, dtype=bool)])
  keep[0, 64:128] = False
  mask = jnp.asarray(keep[:, None, None])
  inputs = dict(query=query, key=key, value=value, bias=bias, mask=mask)

  def reference(compensation):
    return jax.jit(partial(quarot.attention, scale=_SCALE, compensation=compensation))(**inputs)

  def candidate(bits, q_mse=None, k_mse=None):
    return jax.jit(partial(gated.attention, scale=_SCALE, residual_bits=bits,
                           q_mse=q_mse, k_mse=k_mse))(**inputs)

  def compare(name, expected, actual):
    expected = np.asarray(expected, dtype=np.float64)
    difference = np.asarray(actual, dtype=np.float64) - expected
    maximum = float(np.max(np.abs(difference)))
    relative_l2 = float(np.linalg.norm(difference) / np.linalg.norm(expected))
    if not (maximum <= 1e-3 and relative_l2 <= 1e-4):
      raise AssertionError(f'{name}: max_abs={maximum}, relative_l2={relative_l2}')
    return dict(comparison=name, exact_equal=maximum == 0, max_abs=maximum,
                relative_l2=relative_l2, over_2e_6=int((np.abs(difference) > 2e-6).sum()))

  original = {name: reference(name) for name in ('both', 'k', 'q', 'none')}
  main = original['none']
  full = {bits: candidate(bits) for bits in (4, 8)}
  tests = [compare('8-bit unconditional vs original three-term', original['both'], full[8])]
  for bits in (4, 8):
    tests.append(compare(f'{bits}-bit zero thresholds vs unconditional', full[bits],
                         candidate(bits, 0.0, 0.0)))
    tests.append(compare(f'{bits}-bit high thresholds vs main only', main,
                         candidate(bits, 1e6, 1e6)))
  tests.append(compare('8-bit Q disabled vs K-only correction', original['k'],
                       candidate(8, 1e6, None)))
  tests.append(compare('8-bit K disabled vs Q-only correction', original['q'],
                       candidate(8, None, 1e6)))
  return dict(shape=list(shape), dtype=str(query.dtype), valid_keys=keep.sum(axis=1).tolist(),
              score_checks=_check_scores(query, key, mask, keep),
              tolerance_max_abs=1e-3, tolerance_global_relative_l2=1e-4, checks=tests)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir', type=Path, required=True)
  args = parser.parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  report = dict(
      jax=jax.__version__, numpy=np.__version__, backend=jax.default_backend(),
      scope='StableHLO structure and CPU numerics. INT4 uses an INT8 container.',
      residual_range=_check_residual_range(), lowering=_check_lowering(args.output_dir),
      synthetic=_check_numerics(),
  )
  path = args.output_dir / 'checks.json'
  path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  print(path)


if __name__ == '__main__':
  main()
