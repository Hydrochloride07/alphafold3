#!/usr/bin/env python3
"""Check QuaRot's small-block numerics and compiled QK operation counts."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mod.triattn import sageattention2pp_qk_quarot as quarot


_HEADS = 4
_CHANNELS = 32
_SCALE = _CHANNELS ** -0.5
_COMPENSATIONS = {'both': 3, 'k': 2, 'q': 2, 'none': 1}


def _error(expected, actual):
  difference = np.asarray(actual, dtype=np.float64) - expected
  norm = np.linalg.norm(expected)
  return dict(
      max_abs=float(np.max(np.abs(difference))),
      relative_l2=float(np.linalg.norm(difference) / norm) if norm else None,
  )


def _probabilities(logits, array):
  weights = array.exp(logits - logits.max(axis=-1, keepdims=True))
  return weights / weights.sum(axis=-1, keepdims=True)


def _without_row_constants(logits):
  return logits - logits.mean(axis=-1, keepdims=True)


def _compare_fp64(query, key, value, bias, keep, matrices):
  key = key[:, keep]
  value = value[:, keep]
  bias = bias[:, :, keep]
  mean_q = query.mean(axis=1, keepdims=True)
  mean_k = key.mean(axis=1, keepdims=True)
  q = query - mean_q
  k = key - mean_k
  k_rotated = (k @ matrices).swapaxes(-1, -2)
  k = k.swapaxes(-1, -2)
  qk = q @ k
  qk_rotated = (q @ matrices) @ k_rotated
  correction = mean_q @ k
  correction_rotated = (mean_q @ matrices) @ k_rotated
  logits_raw = (query @ key.swapaxes(-1, -2)) * _SCALE + bias
  logits_identity = (qk + correction) * _SCALE + bias
  logits_rotated = (qk_rotated + correction) * _SCALE + bias
  probability_raw = _probabilities(logits_raw, np)
  probability_identity = _probabilities(logits_identity, np)
  probability_rotated = _probabilities(logits_rotated, np)
  result = {
      'orthogonality': _error(
          np.broadcast_to(np.eye(_CHANNELS), matrices.shape),
          matrices @ matrices.swapaxes(-1, -2),
      ),
      'centered_qk': _error(qk, qk_rotated),
      'q_mean_correction': _error(correction, correction_rotated),
      'valid_logits_raw_vs_centered_row_demeaned': _error(
          _without_row_constants(logits_raw),
          _without_row_constants(logits_identity),
      ),
      'valid_logits_identity_vs_rotated': _error(logits_identity, logits_rotated),
      'probability_raw_vs_centered': _error(probability_raw, probability_identity),
      'probability_identity_vs_rotated': _error(
          probability_identity, probability_rotated,
      ),
      'output_raw_vs_centered': _error(
          probability_raw @ value, probability_identity @ value,
      ),
      'output_identity_vs_rotated': _error(
          probability_identity @ value, probability_rotated @ value,
      ),
  }
  tolerance = 1e-12
  if any(metrics['max_abs'] > tolerance for metrics in result.values()):
    raise AssertionError(f'FP64 equivalence exceeds {tolerance}: {result}')
  return dict(tolerance_max_abs=tolerance, comparisons=result)


def _compare_fp32(query, key, value, bias, keep, matrices):
  """Use production centering and rotation with ordinary FP32 attention math."""
  valid = np.flatnonzero(keep)
  dtype = jnp.float32
  precision = jax.lax.Precision.HIGHEST

  def head(query, key, value, bias, matrix):
    q, mean_q = quarot.center_query(query)
    k = quarot.center_key(key, keep)[valid]
    correction = jnp.dot(mean_q, k.T, precision=precision)
    logits = (jnp.dot(q, k.T, precision=precision) + correction) * _SCALE + bias
    q_rotated = quarot.rotate_centered(q, matrix)
    k_rotated = quarot.rotate_centered(k, matrix)
    logits_rotated = (
        jnp.dot(q_rotated, k_rotated.T, precision=precision) + correction
    ) * _SCALE + bias
    probability = _probabilities(logits, jnp)
    probability_rotated = _probabilities(logits_rotated, jnp)
    return (
        (logits, logits_rotated),
        (probability, probability_rotated),
        (jnp.dot(probability, value, precision=precision),
         jnp.dot(probability_rotated, value, precision=precision)),
    )

  data = query, key, value[:, valid], bias[:, :, valid], matrices
  pairs = jax.jit(jax.vmap(head))(*(jnp.asarray(x, dtype) for x in data))
  comparisons = {
      name: _error(np.asarray(expected, dtype=np.float64), actual)
      for name, (expected, actual) in zip(
          ('valid_logits', 'probability', 'output'), pairs, strict=True,
      )
  }
  return dict(
      method='FP32 centering and production rotation; ordinary FP32 softmax/PV, '
             'with quantization and output casting omitted',
      comparisons=comparisons,
  )


def _check_all_masked(query, key, value, bias, seed):
  """Run the real kernel and check reduction over original V before padding."""
  query, key, value = (
      jnp.asarray(x.transpose(1, 0, 2)[None], jnp.bfloat16)
      for x in (query, key, value)
  )
  expected = np.broadcast_to(
      np.asarray(value, dtype=np.float64).mean(axis=1, keepdims=True), value.shape,
  )
  expected = np.asarray(jnp.asarray(expected, dtype=query.dtype), dtype=np.float64)
  inputs = dict(
      query=query, key=key, value=value, bias=jnp.asarray(bias[None], jnp.bfloat16),
      mask=jnp.zeros((1, 1, 1, query.shape[1]), dtype=jnp.bool_),
  )
  reports = {}
  for rotation in ('identity', 'hadamard'):
    candidate = partial(quarot.attention, scale=_SCALE, rotation=rotation,
                        rotation_seed=seed, compensation='both')
    output = jax.jit(candidate)(**inputs)
    checks = _error(expected, np.asarray(output, dtype=np.float64))
    if output.shape != query.shape or output.dtype != query.dtype:
      raise AssertionError(f'All-masked shape or dtype mismatch: {rotation}')
    if checks['max_abs'] != 0.0:
      raise AssertionError(f'All-masked output does not broadcast original V: {checks}')
    reports[rotation] = dict(shape=list(output.shape), dtype=str(output.dtype), **checks)
  return reports


def _operations(operation):
  yield operation
  for region in operation.regions:
    for block in region.blocks:
      for child in block.operations:
        yield from _operations(child.operation)


def _inspect_hlo(module, source_root):
  def is_type(tensor_type, suffix):
    return tensor_type.endswith(f'x{suffix}>')

  dots = []
  quantized = []
  scaling = Counter()
  for op in _operations(module.operation):
    if op.name not in ('stablehlo.convert', 'stablehlo.multiply', 'stablehlo.dot_general'):
      continue
    result = str(op.results[0].type)
    operands = [str(operand.type) for operand in op.operands]
    location = str(op.location).replace(f'{source_root}/', '')
    if op.name == 'stablehlo.convert':
      if is_type(result, 'i8'):
        quantized.append(result)
      elif '_pv_dot' in location and is_type(result, 'f16'):
        scaling['pv_round_to_fp16'] += 1
      continue
    if op.name == 'stablehlo.multiply':
      if '_qk_dot' in location:
        scaling['qk_fp32_dequant_multiply'] += 1
      elif 'logit_tile' in location:
        scaling['attention_logit_multiply'] += 1
      continue
    if all(is_type(operand, 'i8') for operand in operands) and is_type(result, 'i32'):
      role = 'int8_qk'
    elif 'quarot_rotation' in location or 'rotate_centered' in location:
      role = 'fp32_rotation'
    elif '_pv_dot' in location:
      role = 'fp32_pv_partial'
    elif 'q_mean_correction' in location or 'x1x32xf32>' in operands[0]:
      role = 'fp32_q_mean_correction'
    else:
      raise AssertionError(f'Unclassified dot operation: {op}')
    if role != 'int8_qk' and not all(is_type(t, 'f32') for t in (*operands, result)):
      raise AssertionError(f'Unexpected dtype for {role}: {op}')
    dots.append(dict(role=role, operands=operands, result=result, location=location))
  return dots, Counter(quantized), scaling


def _lower_grid(output, seed):
  length = 512
  qkv = jax.ShapeDtypeStruct((1, length, _HEADS, _CHANNELS), jnp.bfloat16)
  bias = jax.ShapeDtypeStruct((1, _HEADS, length, length), jnp.bfloat16)
  keep = jax.ShapeDtypeStruct((1, 1, 1, length), jnp.bool_)
  source_root = Path(__file__).resolve().parents[2]
  reports = []
  for rotation in ('identity', 'hadamard'):
    for compensation, expected_qk in _COMPENSATIONS.items():
      candidate = partial(quarot.attention, scale=_SCALE, rotation=rotation,
                          rotation_seed=seed, compensation=compensation)
      lowered = jax.jit(candidate).lower(query=qkv, key=qkv, value=qkv, bias=bias,
                                         mask=keep)
      module = lowered.compiler_ir(dialect='stablehlo')
      dots, quantized, scaling = _inspect_hlo(module, source_root)
      counts = Counter(dot['role'] for dot in dots)
      expected_counts = dict(int8_qk=expected_qk, fp32_q_mean_correction=1,
                             fp32_pv_partial=2)
      if rotation == 'hadamard':
        expected_counts['fp32_rotation'] = 2
      if counts != expected_counts:
        raise AssertionError(f'{rotation}/{compensation}: {counts} != {expected_counts}')
      expected_quantized = {
          'tensor<4x128x32xi8>': 1 + (compensation in ('both', 'q')),
          'tensor<4x8x64x32xi8>': 1 + (compensation in ('both', 'k')),
      }
      if quantized != expected_quantized:
        raise AssertionError(f'{rotation}/{compensation}: quantizers {dict(quantized)} '
                             f'!= {expected_quantized}')
      expected_scaling = dict(qk_fp32_dequant_multiply=2 * expected_qk,
                              attention_logit_multiply=1, pv_round_to_fp16=2)
      if scaling != expected_scaling:
        raise AssertionError(f'{rotation}/{compensation}: {scaling} != {expected_scaling}')
      name = f'{rotation}-{compensation}.stablehlo.mlir'
      artifact = module.operation.get_asm(enable_debug_info=True)
      (output / name).write_text(artifact.replace(f'{source_root}/', ''), encoding='utf-8')
      reports.append(dict(rotation=rotation, compensation=compensation, stablehlo=name,
                          dot_counts=dict(counts), int8_conversions=dict(quantized),
                          scaling_counts=dict(scaling), dots=dots))
  return dict(
      shape=list(qkv.shape), dtype=str(qkv.dtype), query_tile=128, key_tile=64,
      count_scope='A compiled query/key tile body; the 32-channel Q and K rotations '
                  'cover a query tile and the full centered key matrix respectively.',
      scaling='INT32 dot results cast to FP32 and multiplied by per-token INT8 scales. '
              'FP32 logits apply the attention scale before bias and masking. PV uses '
              'two 32-key FP32 dots on scaled operands, with FP16 partial accumulation.',
      runs=reports,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--rotation-seed', type=int, default=0)
  args = parser.parse_args()
  rng = np.random.default_rng(159)
  length = 67
  shape = (_HEADS, length, _CHANNELS)
  query = rng.normal(loc=0.7, scale=0.9, size=shape)
  key = rng.normal(loc=-0.8, scale=1.1, size=shape)
  value = rng.normal(loc=0.5, scale=0.7, size=shape)
  bias = rng.normal(scale=0.45, size=(_HEADS, length, length))
  keep = np.arange(length) % 5 != 0
  matrices = quarot.rotation_matrices('hadamard', args.rotation_seed, dtype=np.float64)
  args.output_dir.mkdir(parents=True, exist_ok=True)
  report = dict(
      jax_version=jax.__version__, numpy_version=np.__version__, backend=jax.default_backend(),
      rotation_seed=args.rotation_seed, fixture_seed=159, fixture_shape=list(shape),
      fixture_valid_keys=int(keep.sum()),
      fp64=_compare_fp64(query, key, value, bias, keep, matrices),
      fp32_unquantized=_compare_fp32(query, key, value, bias, keep, matrices),
      all_masked_bf16=_check_all_masked(query, key, value, bias, args.rotation_seed),
      lowering=_lower_grid(args.output_dir, args.rotation_seed),
  )
  path = args.output_dir / 'checks.json'
  path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  print(path)


if __name__ == '__main__':
  main()
