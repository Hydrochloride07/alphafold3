#!/usr/bin/env python3
"""Verify the E4M3FN operands and single QK dot of the portable FP8 replay."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mod.triattn import sageattention2pp_qk_quarot_fp8 as fp8
from quarot_checks import _operations


_SCALE = 32 ** -0.5
_FP8_TYPE = 'f8E4M3FN'
_ROTATIONS = ('identity', 'hadamard')


def _type_is(tensor, dtype):
  return str(tensor.type).endswith(f'x{dtype}>')


def _fp8_dot_operand(operand):
  """Follow a local dot operand through layouts to its FP8-to-FP32 conversion."""
  layout_operations = ('stablehlo.transpose', 'stablehlo.reshape')
  current = operand
  operations = []
  while getattr(current.owner, 'name', None) in layout_operations:
    operations.append(current.owner.name)
    current = current.owner.operands[0]
  conversion = current.owner
  if (getattr(conversion, 'name', None) != 'stablehlo.convert'
      or not _type_is(current, 'f32') or not _type_is(conversion.operands[0], _FP8_TYPE)):
    raise AssertionError(f'Expected FP8-to-FP32 QK operand conversion: {operand}')
  encoded = conversion.operands[0]
  return dict(
      dot_operand=str(operand.type), cast_input=str(encoded.type), cast_output=str(current.type),
      fp32_layout_operations=operations,
  )


def _inspect(module, source_root, rotation):
  dots = []
  encodings = {}
  for op in _operations(module.operation):
    if op.name not in ('stablehlo.convert', 'stablehlo.dot_general'):
      continue
    location = str(op.location).replace(f'{source_root}/', '')
    result = op.results[0]
    if op.name == 'stablehlo.convert':
      if _type_is(result, 'i8'):
        raise AssertionError(f'Unexpected signed integer quantization: {op}')
      if _type_is(result, _FP8_TYPE):
        roles = [operand for operand in ('q', 'k') if f'{operand}_fp8_quantization' in location]
        if len(roles) != 1 or roles[0] in encodings or not _type_is(op.operands[0], 'f32'):
          raise AssertionError(f'Unexpected FP8 encoding: {op} at {location}')
        encodings[roles[0]] = dict(input=str(op.operands[0].type), output=str(result.type))
      continue
    if not all(_type_is(value, 'f32') for value in (*op.operands, result)):
      raise AssertionError(f'Expected a portable FP32 dot, saw {op}')
    provenance = None
    if 'qk_fp8_dot' in location:
      role = 'qk_from_fp8'
      provenance = {label: _fp8_dot_operand(value)
                    for label, value in zip(('q', 'k'), op.operands, strict=True)}
      expected = ('tensor<4x128x32xf32>', 'tensor<4x32x64xf32>', 'tensor<4x128x64xf32>')
      if tuple(str(value.type) for value in (*op.operands, result)) != expected:
        raise AssertionError(f'Unexpected QK tile layout: {op}')
    elif 'q_mean_correction' in location:
      role = 'fp32_q_mean_correction'
    elif 'quarot_rotation' in location:
      role = 'fp32_rotation'
    elif '_pv_dot' in location:
      role = 'fp32_pv_partial'
    else:
      raise AssertionError(f'Unclassified dot: {op} at {location}')
    dots.append(dict(
        role=role, operands=[str(value.type) for value in op.operands], result=str(result.type),
        fp8_provenance=provenance, location=location,
    ))
  expected_encodings = {'q': 'tensor<4x128x32xf8E4M3FN>', 'k': 'tensor<4x8x64x32xf8E4M3FN>'}
  if {name: info['output'] for name, info in encodings.items()} != expected_encodings:
    raise AssertionError(f'Unexpected FP8 encodings: {encodings}')
  counts = Counter(dot['role'] for dot in dots)
  expected_counts = dict(qk_from_fp8=1, fp32_q_mean_correction=1, fp32_pv_partial=2)
  if rotation == 'hadamard':
    expected_counts['fp32_rotation'] = 2
  if counts != expected_counts:
    raise AssertionError(f'{rotation}: expected {expected_counts}, got {counts}')
  return dict(dot_counts=dict(counts), qk_encodings=encodings, dots=dots)


def _check_lowering(output):
  length = 512
  qkv = jax.ShapeDtypeStruct((1, length, 4, 32), jnp.bfloat16)
  bias = jax.ShapeDtypeStruct((1, 4, length, length), jnp.bfloat16)
  mask = jax.ShapeDtypeStruct((1, 1, 1, length), jnp.bool_)
  source_root = Path(__file__).resolve().parents[2]
  results = {}
  for rotation in _ROTATIONS:
    attention = partial(fp8.attention, scale=_SCALE, rotation=rotation, rotation_seed=0)
    compiled = jax.jit(attention).lower(query=qkv, key=qkv, value=qkv, bias=bias, mask=mask)
    module = compiled.compiler_ir(dialect='stablehlo')
    checks = _inspect(module, source_root, rotation)
    name = f'{rotation}.stablehlo.mlir'
    artifact = module.operation.get_asm(enable_debug_info=True)
    (output / name).write_text(artifact.replace(f'{source_root}/', ''), encoding='utf-8')
    results[rotation] = dict(stablehlo=name, input_shape=list(qkv.shape),
                             input_dtype=str(qkv.dtype), **checks)
  return results


def _check_quantization():
  row = np.array([-448, -432, -1.1875, -1.0625, 0, 2**-10, 3 * 2**-10,
                  1.0625, 1.1875, 416, 432, 448], dtype=np.float32)
  rounded = np.array([-448, -448, -1.25, -1, 0, 0, 2**-8,
                      1, 1.25, 416, 448, 448], dtype=np.float32)
  inputs = np.stack((row, 2 * row, np.zeros_like(row)))
  expected_codes = np.stack((rounded, rounded, np.zeros_like(rounded)))
  expected_scales = np.array([[1.0], [2.0], [1.0]], dtype=np.float32)
  codes, scales = jax.jit(fp8.quantize_fp8)(inputs)
  if codes.dtype != jnp.float8_e4m3fn or scales.dtype != jnp.float32:
    raise AssertionError(f'Unexpected encoding or scale dtype: {codes.dtype}/{scales.dtype}')
  np.testing.assert_array_equal(np.asarray(codes, dtype=np.float32), expected_codes)
  np.testing.assert_array_equal(scales, expected_scales)
  expected_qk = (expected_codes @ expected_codes.T) * expected_scales * expected_scales.T
  qk = jax.jit(fp8.qk_dot)((codes, scales), (codes, scales))
  np.testing.assert_allclose(qk, expected_qk, rtol=2e-7, atol=0)
  return dict(
      dtype=str(codes.dtype), scale_dtype=str(scales.dtype), scales=expected_scales.ravel().tolist(),
      first_input=inputs[0].tolist(), first_codes=rounded.tolist(),
      all_zero_row_codes=expected_codes[-1].tolist(),
      qk_max_abs_difference=float(np.max(np.abs(qk - expected_qk))),
  )


def _check_all_masked():
  length = 67
  shape = (1, length, 4, 32)
  value = jnp.asarray(np.arange(np.prod(shape)).reshape(shape) % 31 - 12, jnp.bfloat16)
  qk = jnp.zeros(shape, jnp.bfloat16)
  bias = jnp.zeros((1, 4, length, length), jnp.bfloat16)
  mask = jnp.zeros((1, 1, 1, length), jnp.bool_)
  expected = np.asarray(value, dtype=np.float64).mean(axis=1, keepdims=True)
  expected = jnp.broadcast_to(jnp.asarray(expected, jnp.bfloat16), shape)
  results = {}
  for rotation in _ROTATIONS:
    attention = partial(fp8.attention, scale=_SCALE, rotation=rotation, rotation_seed=0)
    actual = jax.jit(attention)(query=qk, key=qk, value=value, bias=bias, mask=mask)
    if actual.shape != shape or actual.dtype != jnp.bfloat16:
      raise AssertionError(f'{rotation}: unexpected fully masked shape or dtype')
    np.testing.assert_array_equal(actual, expected)
    results[rotation] = dict(shape=list(actual.shape), dtype=str(actual.dtype), exact=True)
  return results


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir', required=True, type=Path)
  args = parser.parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  report = dict(
      jax_version=jax.__version__, numpy_version=np.__version__, backend=jax.default_backend(),
      scope='Portable CPU replay with E4M3FN-quantized operands converted to FP32 for the dot.',
      rotation_seed=0, quantization=_check_quantization(), all_masked=_check_all_masked(),
      lowering=_check_lowering(args.output_dir),
  )
  path = args.output_dir / 'checks.json'
  path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  print(path, flush=True)


if __name__ == '__main__':
  main()
