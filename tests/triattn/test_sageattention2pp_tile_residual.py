"""Checks tile selection and its attention limits through the AF3 wrapper."""

import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.model.components import triangle_attention
from mod.triattn import sageattention2pp_tile_residual as tiled


def test_threshold_limits_and_independence(monkeypatch):
  rng = np.random.default_rng(45)
  shape = (3, 131, 2, 17)
  q, k, v = (jnp.asarray(rng.normal(size=shape), jnp.bfloat16) for _ in range(3))
  bias = jnp.asarray(rng.normal(size=(1, 2, 131, 131)), jnp.bfloat16)
  mask = jnp.asarray(rng.uniform(size=(3, 1, 1, 131)) > 0.4).at[1].set(False)
  spec = 'mod.triattn.sageattention2pp_tile_residual:attention'

  def run(kernel_spec):
    @jax.jit
    def wrapped(q, k, v, bias, mask):
      return triangle_attention.attention(
          q, k, v, bias=bias, mask=mask, scale=0.25, implementation='xla',
          kernel_spec=kernel_spec,
      )
    return np.asarray(wrapped(q, k, v, bias, mask))

  monkeypatch.setenv(tiled.Q_THRESHOLD_ENV, '0')
  monkeypatch.setenv(tiled.K_THRESHOLD_ENV, '0')
  both = run(spec)
  np.testing.assert_array_equal(
      both, run('mod.triattn.sageattention2pp_qk_residual_ablation:attention_first_order')
  )

  monkeypatch.setenv(tiled.Q_THRESHOLD_ENV, '{"131": 1e10}')
  key_only = run(spec)
  monkeypatch.setenv(tiled.Q_THRESHOLD_ENV, '0')
  monkeypatch.setenv(tiled.K_THRESHOLD_ENV, '1e10')
  query_only = run(spec)
  monkeypatch.setenv(tiled.Q_THRESHOLD_ENV, '1e10')
  neither = run(spec)
  np.testing.assert_array_equal(neither, run('mod.triattn.sageattention2pp_ablation:attention_no_pv'))
  for selected, other in ((key_only, query_only), (query_only, key_only)):
    assert np.isfinite(selected).all()
    assert not np.array_equal(selected[0], neither[0])
    assert not np.array_equal(selected[0], other[0])
    np.testing.assert_array_equal(selected[1], both[1])


def test_residual_mse_uses_only_eligible_tokens():
  x = jnp.asarray([[1.0, 0.007, 0.4], [1.0, 0.03, 0.01], [17.0, 0.43, 0.15]], jnp.float32)
  valid = jnp.asarray([True, False, True])
  main, residual, score = tiled._primary(x, valid)
  scale = np.abs(np.asarray(x)).max(axis=-1, keepdims=True) / 127.0
  expected = np.asarray(x) - np.round(np.asarray(x) / scale) * scale
  np.testing.assert_allclose(main[1], scale, rtol=1e-7)
  np.testing.assert_allclose(residual, expected, atol=1e-7)
  np.testing.assert_allclose(score, np.mean(expected[[0, 2]] ** 2), rtol=1e-6)
  assert not tiled._quantize_tile(x, valid, score)[2]
  assert tiled._quantize_tile(x, valid, score / 2)[2]
