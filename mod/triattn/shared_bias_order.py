"""Derive a block-shared key order before any outer row's Q, K or mask."""

import jax
import jax.numpy as jnp

from mod.triattn import sageattention2pp as base


def key_order(bias, length, query_tile):
  """Orders keys by the highest bias-only tile mass among real query rows."""
  key_tile = base._KEY_TILE
  q_ok = jnp.arange(bias.shape[-2]) < length
  k_ok = jnp.arange(bias.shape[-1]) < length
  logits = jnp.where(k_ok, bias, -jnp.inf)
  probability = jax.nn.softmax(logits, axis=-1)
  mass = probability.reshape(*bias.shape[:-1], -1, key_tile).sum(axis=-1)
  mass = jnp.where(q_ok[:, None], mass, 0.0)
  score = mass.reshape(*bias.shape[:-2], -1, query_tile, mass.shape[-1]).max(axis=-2)
  return jnp.argsort(-score, axis=-1, stable=True)
