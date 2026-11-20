"""Checks unquantized operand selection at the QK dot and wrapper levels."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mod.triattn import sageattention2pp_ablation as ablation
from mod.triattn import sageattention2pp_qk_per_thread as per_thread
from mod.triattn import sageattention2pp_qk_per_thread_fallback as fallback


@pytest.mark.parametrize(('q_float', 'k_float'), ((False, False), (True, False),
                                                 (False, True), (True, True)))
def test_qk_route_uses_the_original_operand_only_when_selected(q_float, k_float):
  q = jnp.array([[.24, -.3, 1.13], [1.84, .93, -.56]], dtype=jnp.float32)
  k = jnp.array([[2.07, .37, -.19], [1.46, -.57, -.12]], dtype=jnp.float32)
  q_main = (jnp.array([[1, -1, 5], [7, 4, -2]], dtype=jnp.int8), jnp.array([[.22], [.26]]))
  k_main = (jnp.array([[7, 1, -1], [5, -2, 0]], dtype=jnp.int8), jnp.array([[.30], [.29]]))
  actual = jax.jit(fallback._qk_dot)(q, k, q_main, k_main, q_float, k_float)
  q_used = q if q_float else np.asarray(q_main[0], np.float32) * np.asarray(q_main[1])
  k_used = k if k_float else np.asarray(k_main[0], np.float32) * np.asarray(k_main[1])
  expected = np.asarray(q_used, np.float64) @ np.asarray(k_used, np.float64).T
  np.testing.assert_allclose(actual, expected, atol=5e-7, rtol=1e-6)


@pytest.mark.parametrize(('limit', 'quantized'), (
    (127., per_thread.attention_int8_uncorrected), (7., per_thread.attention_int4_uncorrected),
))
def test_threshold_endpoints_with_query_tail_and_mask(limit, quantized):
  rng = np.random.default_rng(71)
  n = 131
  shape = (2, n, 2, 17)
  query, key, value = (jnp.asarray(rng.normal(size=shape), jnp.bfloat16) for _ in range(3))
  bias = jnp.asarray(rng.normal(size=(1, 2, n, n)), jnp.bfloat16)
  mask = jnp.zeros((2, 1, 1, n), bool).at[0, ..., ::2].set(True)

  def evaluate(kernel):
    output = jax.jit(kernel, static_argnames=('scale',))(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=0.25,
    )
    assert output.dtype == query.dtype and output.shape == shape
    return np.asarray(output, np.float32)

  mostly_fp32 = evaluate(partial(fallback._apply, thresholds=(0., 0.), limit=limit))
  all_integer = evaluate(partial(fallback._apply, thresholds=(1e10, 1e10), limit=limit))
  np.testing.assert_allclose(mostly_fp32, evaluate(ablation.attention_no_qk_pv), atol=.002, rtol=.002)
  np.testing.assert_allclose(all_integer, evaluate(quantized), atol=.002, rtol=.002)
  np.testing.assert_array_equal(mostly_fp32[1], all_integer[1])
