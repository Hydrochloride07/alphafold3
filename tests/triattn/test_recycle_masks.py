"""Regression checks for masked replay and the nonzero circular-shift control."""

import jax
import jax.numpy as jnp
import numpy as np

from mod.triattn import sageattention2pp_qk_per_thread_gated as gated
from mod.triattn import sageattention2pp_recycle as kernel
from recycle_stability import compare


def test_nonzero_shift_controls():
  rng = np.random.default_rng(8)
  for n in (3, 8, 13, 32):
    a, b = rng.random((2, 3, n))
    m = int(np.ceil(0.2 * n))
    prediction, truth = [np.argsort(-values, axis=1)[:, :m] for values in (a, b)]
    stats = compare(a, b, 4, 0.2)
    distances = np.stack(
      [abs(truth[:, :, None] - (prediction[:, None, :] + k) % n).min(axis=-1) for k in range(1, n)]
    )
    np.testing.assert_allclose(
      [stats['shift_recall'], stats['shift_near'], stats['shift_distance']],
      [(distances == 0).mean(), (distances <= 4).mean(), distances.mean()],
      atol=1e-14,
    )


def test_batch_tail_and_independent_query_masks():
  rng = np.random.default_rng(9)
  shape = (2, 145, 2, 16)
  q, k, v = [jnp.array(rng.normal(size=shape), jnp.bfloat16) for _ in range(3)]
  keep = np.zeros((2, 1, 1, 145), bool)
  keep[0, 0, 0, :131] = True
  args = dict(
    query=q,
    key=k,
    value=v,
    bias=jnp.zeros((1, 2, 145, 145), jnp.bfloat16),
    mask=jnp.array(keep),
    scale=0.25,
  )
  qm, km = jnp.ones((2, 2, 2), bool), jnp.ones((2, 2, 3), bool)
  run = jax.jit(lambda qmask: kernel.masked_attention(**args, q_keep=qmask, k_keep=km))
  full = np.asarray(run(qm), np.float32)
  baseline = gated._apply(
    **args, thresholds=(0.0, 0.0), limits=(127.0, 127.0), include_second_order=False
  )
  np.testing.assert_array_equal(full, np.asarray(baseline, np.float32))
  both = np.asarray(run(~qm), np.float32)
  first = np.asarray(run(qm.at[:, :, 0].set(False)), np.float32)
  np.testing.assert_array_equal(first, np.concatenate((both[:, :128], full[:, 128:]), axis=1))
  expected = jnp.mean(v[1].astype(jnp.float32), axis=0).astype(jnp.bfloat16)
  np.testing.assert_array_equal(
    full[1], np.broadcast_to(np.asarray(expected, np.float32), shape[1:])
  )
