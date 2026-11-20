"""Checks the interleaved quantization groups independently of attention."""

import jax.numpy as jnp
import numpy as np
import pytest

from mod.triattn import sageattention2pp_qk_per_thread as per_thread


@pytest.mark.parametrize(('block_rows', 'group_width', 'length'), ((32, 1, 93), (64, 2, 123)))
@pytest.mark.parametrize('limits', ((127.0,), (127.0, 7.0), (7.0, 7.0)))
def test_per_thread_scales(block_rows, group_width, length, limits):
  rng = np.random.default_rng(27)
  x = rng.normal(size=(2, length, 11)).astype(np.float32)
  terms = per_thread._quantize_per_thread(jnp.asarray(x), block_rows, group_width, limits)

  offset = np.arange(length)
  group_ids = (offset // block_rows) * (8 // group_width) + (offset % 8) // group_width
  residual = x.copy()
  assert len(terms) == len(limits)
  for (codes, scales), limit in zip(terms, limits, strict=True):
    codes, scales = np.asarray(codes), np.asarray(scales)
    assert codes.dtype == np.int8 and codes.shape == x.shape
    assert scales.shape == (2, length, 1)
    for group in np.unique(group_ids):
      indices = group_ids == group
      peak = np.max(np.abs(residual[:, indices]), axis=(1, 2), keepdims=True) / limit
      expected = np.where(peak > 0, peak, 1.0)
      expected = np.broadcast_to(expected, scales[:, indices].shape)
      np.testing.assert_allclose(scales[:, indices], expected, rtol=2e-7)
    expected_codes = np.rint(np.clip(residual / scales, -limit, limit)).astype(np.int8)
    np.testing.assert_array_equal(codes, expected_codes)
    residual -= codes.astype(np.float32) * scales
