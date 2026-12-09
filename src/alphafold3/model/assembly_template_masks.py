"""Pure masking/digest helpers for AF3 assembly templates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import hashlib

import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class AssemblyRowSpec:
  """Explicit runtime identity and permissions for one assembly row."""

  row_index: int
  slot_index: int
  chains: tuple[str, ...]
  allowed_pairs: tuple[tuple[str, str], ...]


def template_tensor_digest(templates) -> str:
  """Hashes template tensors before any embedding is applied."""
  hasher = hashlib.sha256()
  for array in (templates.aatype, templates.atom_positions, templates.atom_mask):
    native = np.asarray(array)
    hasher.update(str(native.dtype).encode("utf-8") + b"\0")
    hasher.update(str(native.shape).encode("utf-8") + b"\0")
    hasher.update(native.tobytes(order="C"))
  return f"sha256:{hasher.hexdigest()}"


def build_template_multichain_masks(
    *,
    asym_id,
    template_atom_mask,
    chain_mapping: Mapping[str, int],
    template_row_specs: Sequence[AssemblyRowSpec],
    fixed_chains: Sequence[str],
    mode: str,
    dtype,
) -> jnp.ndarray:
  """Builds stock same-chain masks plus explicit per-slot cross masks."""
  if mode not in {"intra", "cross"}:
    raise ValueError(f"Unsupported template mask mode: {mode}")
  chain_ids = tuple(
      chain_id
      for chain_id, _ in sorted(chain_mapping.items(), key=lambda item: item[1])
  )
  if len(set(chain_ids)) != len(chain_ids):
    raise ValueError("chain_mapping must contain unique chain IDs.")
  if sorted(chain_mapping.values()) != list(range(1, len(chain_ids) + 1)):
    raise ValueError(f"Invalid stock chain mapping: {chain_mapping}")
  unknown_fixed = set(fixed_chains) - set(chain_ids)
  if unknown_fixed:
    raise ValueError(f"Unknown fixed chains: {sorted(unknown_fixed)}")

  chain_index = jnp.full(len(chain_ids) + 1, -1, dtype=jnp.int32)
  for chain_id, asym_value in chain_mapping.items():
    chain_index = chain_index.at[asym_value].set(chain_ids.index(chain_id))
  query_chain_index = chain_index[asym_id]

  valid_token = jnp.any(template_atom_mask, axis=-1)
  valid_pair = valid_token[:, :, None] & valid_token[:, None, :]
  same_chain = query_chain_index[:, None] == query_chain_index[None, :]
  masks = same_chain[None, ...] & valid_pair

  if template_row_specs:
    row_indices = [spec.row_index for spec in template_row_specs]
    if len(set(row_indices)) != len(row_indices):
      raise ValueError("Assembly row indices must be unique.")
    if any(
        row_index < 0 or row_index >= valid_token.shape[0]
        for row_index in row_indices
    ):
      raise ValueError("Assembly row index is outside the template tensor.")
    for spec in template_row_specs:
      if len(set(spec.chains)) != len(spec.chains):
        raise ValueError(f"Assembly row {spec.row_index} has duplicate chains.")
      unknown = set(spec.chains) - set(chain_ids)
      if unknown:
        raise ValueError(
            f"Assembly row {spec.row_index} has unknown chains: {sorted(unknown)}"
        )
      allowed_chains = {
          (first_chain, second_chain)
          for first_chain in spec.chains
          for second_chain in spec.chains
          if first_chain != second_chain
      }
      if any(pair not in allowed_chains for pair in spec.allowed_pairs):
        raise ValueError(
            f"Assembly row {spec.row_index} permissions exceed its chains."
        )
      non_fixed = {
          chain_id for pair in spec.allowed_pairs for chain_id in pair
      } - set(fixed_chains)
      if non_fixed:
        raise ValueError(
            f"Assembly row {spec.row_index} has non-fixed cross chains: "
            f"{non_fixed}"
        )
      if mode == "cross":
        allowed_pair_mask = jnp.zeros_like(same_chain, dtype=bool)
        for first_chain, second_chain in spec.allowed_pairs:
          first_index = chain_ids.index(first_chain)
          second_index = chain_ids.index(second_chain)
          allowed_pair_mask |= (
              query_chain_index[:, None] == first_index
          ) & (query_chain_index[None, :] == second_index)
          allowed_pair_mask |= (
              query_chain_index[:, None] == second_index
          ) & (query_chain_index[None, :] == first_index)
        cross_pair = allowed_pair_mask[None, ...] & valid_pair
        row_selector = jnp.arange(valid_token.shape[0]) == spec.row_index
        masks = jnp.where(
            row_selector[:, None, None],
            masks | cross_pair,
            masks,
        )
  return masks.astype(dtype)
