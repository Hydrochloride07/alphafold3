"""Runtime support for AF3 assembly templates.

The implementation deliberately keeps every stock AF3 class and parameter
name unchanged.  It wraps template featurisation and template embedding only
while an assembly policy is active.  With ``mode=off`` or no policy, all calls
return the original stock graph.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, TYPE_CHECKING

from alphafold3.model.assembly_template_masks import AssemblyRowSpec
from alphafold3.model.assembly_template_masks import build_template_multichain_masks
from alphafold3.model.assembly_template_masks import template_tensor_digest
from alphafold3.model.components import haiku_modules as hm
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np


if TYPE_CHECKING:
  from alphafold3.common import folding_input
  from alphafold3.model import features


POLICY_SCHEMA = "af3.assembly_template_policy/v1"
_GAP_RESIDUE = 21
_STOCK_COMPUTE_FEATURES = None
_STOCK_TOKEN_FEATURES = None


@dataclasses.dataclass(frozen=True)
class Policy:
  """Validated assembly-template policy."""

  raw: Mapping[str, Any]
  path: Path

  @property
  def mode(self) -> str:
    return self.raw["mode"]

  @property
  def independent_template_copies(self) -> bool:
    return bool(self.raw["independent_template_copies"])

  @property
  def fixed_chains(self) -> tuple[str, ...]:
    return tuple(self.raw["fixed_chains"])

  @property
  def variable_chains(self) -> tuple[str, ...]:
    return tuple(self.raw["variable_chains"])

  @property
  def slot_cross_permissions(self) -> Mapping[int, tuple[tuple[str, str], ...]]:
    return {
        int(slot["slot"]): tuple(
            tuple(group) for group in slot["allowed_cross_chain_groups"]
        )
        for slot in self.raw["slots"]
        if slot["source"] == "assembly"
    }


@dataclasses.dataclass(frozen=True)
class RuntimeContext:
  """Chain mapping and policy for the current featurisation/inference."""

  policy: Policy
  chain_ids: tuple[str, ...]


_CURRENT_CONTEXT: RuntimeContext | None = None
_TOKEN_CHAIN_MAPPING: Mapping[str, int] | None = None
_TEMPLATE_ROW_SPECS: tuple[AssemblyRowSpec, ...] = ()


def load_policy(path: str | Path) -> Policy:
  policy_path = Path(path).expanduser().resolve()
  with policy_path.open("r", encoding="utf-8") as handle:
    raw = json.load(handle)
  _validate_policy(raw)
  return Policy(raw=raw, path=policy_path)


def _validate_policy(raw: Mapping[str, Any]) -> None:
  if raw.get("schema") != POLICY_SCHEMA:
    raise ValueError(f"Unsupported template-policy schema: {raw.get('schema')}")
  if raw.get("mode") not in {"off", "intra", "cross"}:
    raise ValueError(f"Unsupported template-policy mode: {raw.get('mode')}")
  if raw.get("independent_template_copies") not in {True, False}:
    raise ValueError("independent_template_copies must be a boolean.")
  if raw["mode"] != "off" and not raw["independent_template_copies"]:
    raise ValueError("intra/cross modes require independent_template_copies.")
  fixed_chains = raw.get("fixed_chains")
  variable_chains = raw.get("variable_chains")
  if not isinstance(fixed_chains, list) or not fixed_chains:
    raise ValueError("fixed_chains must be a non-empty list.")
  if not isinstance(variable_chains, list):
    raise ValueError("variable_chains must be a list.")
  if set(fixed_chains) & set(variable_chains):
    raise ValueError("fixed_chains and variable_chains must be disjoint.")
  slots = raw.get("slots")
  if not isinstance(slots, list) or not slots:
    raise ValueError("slots must be a non-empty list.")
  slot_numbers = []
  slot_permissions = {}
  for slot in slots:
    if not isinstance(slot, dict):
      raise ValueError("Each template slot must be an object.")
    slot_number = slot.get("slot")
    slot_numbers.append(slot_number)
    if not isinstance(slot_number, int) or slot_number < 0:
      raise ValueError(f"Invalid slot number: {slot_number}")
    chains = slot.get("chains")
    if not isinstance(chains, list) or not chains:
      raise ValueError(f"Slot {slot_number} has no chains.")
    if set(chains) - set(fixed_chains):
      raise ValueError(f"Slot {slot_number} includes a non-fixed chain.")
    if slot.get("source") not in {"single_chain", "assembly"}:
      raise ValueError(f"Slot {slot_number} has an invalid source.")
    if not slot.get("geometry_valid"):
      raise ValueError(f"Slot {slot_number} is not geometry-valid.")
    if source := slot.get("source"):
      if source == "single_chain" and len(chains) != 1:
        raise ValueError(
            f"Single-chain slot {slot_number} must contain exactly one chain."
        )
      if source == "assembly" and len(chains) < 2:
        raise ValueError(
            f"Assembly slot {slot_number} must contain at least two chains."
        )
    if len(set(chains)) != len(chains):
      raise ValueError(f"Slot {slot_number} has duplicate chains.")
    for field in ("templates_by_chain", "chain_map", "query_to_template"):
      field_value = slot.get(field)
      if not isinstance(field_value, dict) or set(field_value) != set(chains):
        raise ValueError(
            f"Slot {slot_number} field {field} must exactly cover {chains}."
        )
    if any(
        not isinstance(index, int) or index < 0
        for mapping in slot["query_to_template"].values()
        for index in mapping.values()
    ):
      raise ValueError(f"Slot {slot_number} has a negative template index.")
    allowed = slot.get("allowed_cross_chain_groups")
    if not isinstance(allowed, list):
      raise ValueError(
          f"Slot {slot_number} allowed_cross_chain_groups must be a list."
      )
    if slot["source"] == "single_chain" and allowed:
      raise ValueError(f"Single-chain slot {slot_number} cannot allow cross.")
    pairs = []
    for group in allowed:
      if not isinstance(group, list) or len(group) != 2 or len(set(group)) != 2:
        raise ValueError(f"Invalid cross-chain group in slot {slot_number}: {group}")
      if set(group) - set(chains):
        raise ValueError(
            f"Cross-chain group is outside slot {slot_number} chains: {group}"
        )
      if set(group) - set(fixed_chains):
        raise ValueError(f"Cross-chain group is not fixed-receptor only: {group}")
      pair = tuple(group)
      if pair in pairs or (pair[1], pair[0]) in pairs:
        raise ValueError(f"Duplicate cross-chain group in slot {slot_number}: {group}")
      pairs.append(pair)
    slot_permissions[slot_number] = tuple(pairs)
    digest = slot.get("source_digest", "")
    if not _is_sha256_digest(digest):
      raise ValueError(f"Slot {slot_number} has an invalid source digest.")
  if len(set(slot_numbers)) != len(slot_numbers):
    raise ValueError("Slot numbers must be unique.")
  aggregate_groups = [
      list(pair)
      for permissions in slot_permissions.values()
      for pair in permissions
  ]
  if raw.get("allowed_cross_chain_groups") != aggregate_groups:
    raise ValueError(
        "allowed_cross_chain_groups must be the ordered aggregate of slot groups."
    )
  digest = raw.get("template_digest", "")
  if not _is_sha256_digest(digest):
    raise ValueError("template_digest must be sha256:<hex>.")


def _is_sha256_digest(value: Any) -> bool:
  if not isinstance(value, str) or not value.startswith("sha256:"):
    return False
  hex_value = value.split(":", 1)[1]
  return len(hex_value) == 64 and all(
      character in "0123456789abcdef" for character in hex_value
  )


def canonical_template_digest(paths: Sequence[str | Path]) -> str:
  """Hashes ordered physical template files without storing their contents."""
  hasher = hashlib.sha256()
  for path_value in paths:
    path = Path(path_value).expanduser().resolve()
    hasher.update(path.name.encode("utf-8") + b"\0")
    with path.open("rb") as handle:
      while chunk := handle.read(1024 * 1024):
        hasher.update(chunk)
  return f"sha256:{hasher.hexdigest()}"


def _patched_token_features(all_tokens, **kwargs):
  from alphafold3.model import features

  token_features = _STOCK_TOKEN_FEATURES(all_tokens, **kwargs)
  if _CURRENT_CONTEXT is None:
    return token_features

  global _TOKEN_CHAIN_MAPPING
  mapping = {}
  for chain_id, asym_value in zip(
      np.asarray(all_tokens.chain_id, dtype=object),
      np.asarray(token_features.asym_id)[: all_tokens.shape[0]],
      strict=True,
  ):
    if chain_id not in mapping:
      mapping[str(chain_id)] = int(asym_value)
  if sorted(mapping.values()) != list(range(1, len(mapping) + 1)):
    raise ValueError(
        "Stock TokenFeatures produced a non-contiguous asym-ID mapping: "
        f"{mapping}"
    )
  _TOKEN_CHAIN_MAPPING = mapping
  return token_features


def set_context(fold_input: folding_input.Input, policy: Policy) -> RuntimeContext:
  chain_ids = tuple(chain.id for chain in fold_input.chains)
  _validate_runtime_chains(policy, chain_ids, fold_input)
  global _CURRENT_CONTEXT
  context = RuntimeContext(policy=policy, chain_ids=chain_ids)
  _CURRENT_CONTEXT = context
  global _TOKEN_CHAIN_MAPPING, _TEMPLATE_ROW_SPECS
  _TOKEN_CHAIN_MAPPING = None
  _TEMPLATE_ROW_SPECS = ()
  return context


def clear_context() -> None:
  global _CURRENT_CONTEXT
  _CURRENT_CONTEXT = None


def _validate_runtime_chains(
    policy: Policy,
    chain_ids: Sequence[str],
    fold_input: folding_input.Input,
) -> None:
  if len(set(chain_ids)) != len(chain_ids):
    raise ValueError("AF3 input chain IDs must be unique.")
  declared_roles = set(policy.fixed_chains) | set(policy.variable_chains)
  missing_roles = declared_roles - set(chain_ids)
  unassigned_roles = set(chain_ids) - declared_roles
  if missing_roles or unassigned_roles:
    raise ValueError(
        "Template-policy chain roles do not match the input: "
        f"missing={sorted(missing_roles)} unassigned={sorted(unassigned_roles)}"
    )
  for chain in fold_input.protein_chains:
    if chain.id in policy.variable_chains and chain.templates:
      raise ValueError(
          f"Variable/background chain {chain.id} must not receive templates."
      )
    if chain.id in policy.fixed_chains and not chain.templates:
      raise ValueError(f"Fixed chain {chain.id} has no template.")


def _concatenate_template_rows(rows: Sequence["features.Templates"]):
  from alphafold3.model import features

  if not rows:
    raise ValueError("Cannot concatenate an empty template row collection.")
  if any(row.aatype.ndim != 2 for row in rows):
    raise ValueError("Template rows must be padded to [num_templates, num_tokens].")
  num_tokens = rows[0].aatype.shape[1]
  if any(row.aatype.shape[1] != num_tokens for row in rows):
    raise ValueError("Template rows have inconsistent token dimensions.")
  return features.Templates(
      aatype=np.concatenate([row.aatype for row in rows], axis=0),
      atom_positions=np.concatenate(
          [row.atom_positions for row in rows], axis=0
      ),
      atom_mask=np.concatenate([row.atom_mask for row in rows], axis=0),
  )


def _combine_assembly_row(rows: Sequence["features.Templates"]):
  from alphafold3.model import features

  """Combines one row per fixed-chain template into an assembly row."""
  if not rows:
    raise ValueError("Assembly template has no fixed-chain rows.")
  positions = np.zeros_like(rows[0].atom_positions)
  masks = np.zeros_like(rows[0].atom_mask, dtype=bool)
  aatype = np.full_like(rows[0].aatype, _GAP_RESIDUE)
  owned = np.zeros_like(rows[0].aatype, dtype=bool)
  for row in rows:
    template_residue = row.aatype != _GAP_RESIDUE
    first_owner = template_residue & ~owned
    aatype[first_owner] = row.aatype[first_owner]
    owned |= template_residue
    valid_atoms = np.any(row.atom_mask, axis=-1)
    positions[valid_atoms] = row.atom_positions[valid_atoms]
    masks[valid_atoms] |= row.atom_mask[valid_atoms].astype(bool)
  return features.Templates(
      aatype=aatype,
      atom_positions=positions,
      atom_mask=masks,
  )


def _append_assembly_templates(
    template_features: "features.Templates",
    rows_by_chain: Mapping[str, Sequence["features.Templates"]],
    max_templates: int,
) -> "features.Templates":
  from alphafold3.model import features

  context = _require_context()
  global _TEMPLATE_ROW_SPECS
  assembly_slots = [
      slot
      for slot in context.policy.raw["slots"]
      if slot["source"] == "assembly"
  ]
  row_specs = []
  combined_row_count = template_features.aatype.shape[0]
  if not assembly_slots:
    _TEMPLATE_ROW_SPECS = ()
    return template_features

  assembly_rows = []
  for slot in assembly_slots:
    chains = tuple(slot["chains"])
    if any(chain not in rows_by_chain for chain in chains):
      raise ValueError(f"Assembly slot references an absent template: {chains}")
    if any(chain not in set(context.policy.fixed_chains) for chain in chains):
      raise ValueError(f"Assembly slot {slot['slot']} has a non-fixed chain.")
    if any(len(rows_by_chain[chain]) != 1 for chain in chains):
      raise ValueError(
          "Assembly slots require exactly one template row per fixed chain."
      )
    owned_tokens: set[tuple[int, str]] = set()
    for chain in chains:
      row = rows_by_chain[chain][0]
      valid_tokens = np.any(np.asarray(row.atom_mask, dtype=bool), axis=-1)
      if not np.any(valid_tokens):
        raise ValueError(
            f"Assembly slot {slot['slot']} chain {chain} has no valid geometry."
        )
      if not np.any(row.aatype[valid_tokens] != _GAP_RESIDUE):
        raise ValueError(
            f"Assembly slot {slot['slot']} chain {chain} has unassigned tokens."
        )
      if not np.all(np.isfinite(
          np.asarray(row.atom_positions)[np.asarray(row.atom_mask, dtype=bool)]
      )):
        raise ValueError(
            f"Assembly slot {slot['slot']} chain {chain} has non-finite coordinates."
        )
      for token_index in np.flatnonzero(valid_tokens):
        ownership = (int(token_index), chain)
        if ownership in owned_tokens:
          raise ValueError(
              f"Assembly slot {slot['slot']} declares overlapping geometry "
              f"at token {token_index}."
          )
        owned_tokens.add(ownership)
    assembly_rows.append(
        _combine_assembly_row([rows_by_chain[chain][0] for chain in chains])
    )
    row_specs.append(
        AssemblyRowSpec(
            row_index=combined_row_count + len(assembly_rows) - 1,
            slot_index=int(slot["slot"]),
            chains=chains,
            allowed_pairs=tuple(
                tuple(group) for group in slot["allowed_cross_chain_groups"]
            ),
        )
    )
  if template_features.aatype.shape[0] + len(assembly_rows) > max_templates:
    raise ValueError("Cannot append assembly rows without additional template slot.")
  _TEMPLATE_ROW_SPECS = tuple(row_specs)
  return _concatenate_template_rows([template_features, *assembly_rows])


def _require_context() -> RuntimeContext:
  if _CURRENT_CONTEXT is None:
    raise RuntimeError("Assembly-template context is not active.")
  return _CURRENT_CONTEXT


def _chain_local_template_kwargs(kwargs, chain_id: str):
  all_tokens = kwargs["all_tokens"]
  chain_token_indices = np.flatnonzero(
      np.asarray(all_tokens.chain_id, dtype=object) == chain_id
  )
  if not chain_token_indices.size:
    raise ValueError(f"Template chain {chain_id} has no input tokens.")
  standard_token_indices = np.asarray(kwargs["standard_token_idxs"])
  standard_positions = np.flatnonzero(
      np.isin(standard_token_indices, chain_token_indices)
  )
  if not standard_positions.size:
    raise ValueError(f"Template chain {chain_id} has no standard tokens.")
  global_to_local = {
      int(global_index): local_index
      for local_index, global_index in enumerate(chain_token_indices)
  }
  local_standard_indices = np.asarray(
      [global_to_local[int(standard_token_indices[position])] for position in standard_positions],
      dtype=np.int32,
  )
  local_tokens = all_tokens[chain_token_indices]
  local_padding = dataclasses.replace(
      kwargs["padding_shapes"],
      num_tokens=len(standard_positions),
      num_chains=1,
  )
  local_kwargs = {
      **kwargs,
      "all_tokens": local_tokens,
      "standard_token_idxs": local_standard_indices,
      "padding_shapes": local_padding,
  }
  return local_kwargs, standard_positions


def _scatter_template_row(row, standard_positions, num_tokens: int):
  from alphafold3.model import features

  aatype = np.full((1, num_tokens), _GAP_RESIDUE, dtype=np.int32)
  atom_positions = np.zeros(
      (1, num_tokens) + row.atom_positions.shape[2:], dtype=row.atom_positions.dtype
  )
  atom_mask = np.zeros(
      (1, num_tokens) + row.atom_mask.shape[2:], dtype=bool
  )
  aatype[0, standard_positions] = row.aatype[0]
  atom_positions[0, standard_positions] = row.atom_positions[0]
  atom_mask[0, standard_positions] = row.atom_mask[0]
  return features.Templates(
      aatype=aatype, atom_positions=atom_positions, atom_mask=atom_mask
  )


def _patched_compute_features(**kwargs) -> "features.Templates":
  from alphafold3.model import features

  context = _require_context()
  if not context.policy.independent_template_copies:
    return _STOCK_COMPUTE_FEATURES(**kwargs)

  template_map = kwargs["templates_by_chain_id"]
  if not template_map or not any(template_map.values()):
    return _STOCK_COMPUTE_FEATURES(**kwargs)

  assembly_chains = {
      chain_id
      for slot in context.policy.raw["slots"]
      if slot["source"] == "assembly"
      for chain_id in slot["chains"]
  }
  rows_by_chain = {}
  all_rows = []
  for chain_id, templates in template_map.items():
    if chain_id in assembly_chains:
      unique_templates = []
      for template in templates:
        if template not in unique_templates:
          unique_templates.append(template)
      templates = unique_templates
    if not templates:
      rows_by_chain[chain_id] = []
      continue
    scoped_templates = {
        scoped_chain_id: list(templates) if scoped_chain_id == chain_id else []
        for scoped_chain_id in template_map
    }
    local_kwargs, standard_positions = _chain_local_template_kwargs(
        {**kwargs, "templates_by_chain_id": scoped_templates}, chain_id
    )
    local_features = _STOCK_COMPUTE_FEATURES(**local_kwargs)
    valid_rows = np.any(local_features.atom_mask, axis=(-1, -2))
    if len(templates) != int(np.count_nonzero(valid_rows)):
      raise ValueError(
          f"Template featurisation returned {int(np.count_nonzero(valid_rows))} "
          f"rows for {len(templates)} templates on chain {chain_id}."
      )
    rows = []
    for index in np.flatnonzero(valid_rows):
      local_row = features.Templates(
          aatype=local_features.aatype[index : index + 1],
          atom_positions=local_features.atom_positions[index : index + 1],
          atom_mask=local_features.atom_mask[index : index + 1],
      )
      rows.append(
          _scatter_template_row(
              local_row,
              standard_positions,
              int(kwargs["padding_shapes"].num_tokens),
          )
      )
    rows_by_chain[chain_id] = rows
    all_rows.extend(rows)

  if not all_rows:
    return _STOCK_COMPUTE_FEATURES(**kwargs)
  combined = _concatenate_template_rows(all_rows)
  return _append_assembly_templates(
      combined,
      rows_by_chain,
      int(kwargs["padding_shapes"].num_templates),
  )


def install(policy: Policy) -> None:
  """Installs adapter-only wrappers for intra/cross modes."""
  if policy.mode == "off":
    return
  from alphafold3.model import features

  global _STOCK_COMPUTE_FEATURES, _STOCK_TOKEN_FEATURES
  _STOCK_COMPUTE_FEATURES = features.Templates.compute_features
  _STOCK_TOKEN_FEATURES = features.TokenFeatures.compute_features
  features.Templates.compute_features = staticmethod(_patched_compute_features)
  features.TokenFeatures.compute_features = staticmethod(_patched_token_features)
  from alphafold3.model.pipeline import pipeline
  from alphafold3.model.network import evoformer
  from alphafold3.model.network import template_modules

  template_modules._af3_assembly_context = _CURRENT_CONTEXT
  original_process_item = pipeline.WholePdbPipeline.process_item
  original_template_call = template_modules.TemplateEmbedding.__call__
  original_embed_pair = evoformer.Evoformer._embed_template_pair

  def assembly_process_item(self, *, fold_input, **kwargs):
    context = set_context(fold_input, policy)
    template_modules._af3_assembly_context = context
    template_modules._af3_assembly_chain_mapping = None
    template_modules._af3_assembly_template_row_specs = ()
    return original_process_item(self, fold_input=fold_input, **kwargs)

  def assembly_template_call(
      self,
      query_embedding,
      templates,
      padding_mask_2d,
      multichain_mask_2d,
      key,
  ):
    context = template_modules._af3_assembly_context
    if context is None:
      raise RuntimeError("Assembly-template context is not active.")
    chain_mapping = template_modules._af3_assembly_chain_mapping
    row_specs = template_modules._af3_assembly_template_row_specs
    if chain_mapping is None:
      raise RuntimeError("Missing stock TokenFeatures chain mapping.")
    masks = build_template_multichain_masks(
        asym_id=template_modules._af3_assembly_asym_id,
        template_atom_mask=templates.atom_mask,
        chain_mapping=chain_mapping,
        template_row_specs=row_specs,
        fixed_chains=context.policy.fixed_chains,
        mode=context.policy.mode,
        dtype=query_embedding.dtype,
    )
    template_digest = template_tensor_digest(templates)
    logging.info(
        "AF3 assembly template tensor digest before embedding: %s",
        template_digest,
    )
    template_modules._af3_assembly_template_tensor_digest = template_digest
    num_templates = templates.aatype.shape[0]
    subkeys = jnp.array(jax.random.split(key, num_templates))

    template_embedder = template_modules.SingleTemplateEmbedding(
        self.config, self.global_config
    )
    scan_init = jnp.zeros(
        query_embedding.shape[:-1] + (self.config.num_channels,),
        dtype=query_embedding.dtype,
    )

    def scan_fn(carry, x):
      template, template_key, mask = x
      embedding = template_embedder(
          query_embedding,
          template,
          padding_mask_2d,
          mask,
          template_key,
      )
      return carry + embedding, None

    summed, _ = hk.scan(scan_fn, scan_init, (templates, subkeys, masks))
    embedding = summed / (1e-7 + num_templates)
    embedding = jax.nn.relu(embedding)
    embedding = hm.Linear(
        query_embedding.shape[-1],
        initializer="relu",
        name="output_linear",
    )(embedding)
    return embedding

  def assembly_embed_pair(self, batch, pair_activations, pair_mask, key):
    template_modules._af3_assembly_asym_id = batch.token_features.asym_id
    template_modules._af3_assembly_chain_mapping = _TOKEN_CHAIN_MAPPING
    template_modules._af3_assembly_template_row_specs = _TEMPLATE_ROW_SPECS
    try:
      return original_embed_pair(self, batch, pair_activations, pair_mask, key)
    finally:
      template_modules._af3_assembly_asym_id = None

  template_modules.TemplateEmbedding.__call__ = assembly_template_call
  evoformer.Evoformer._embed_template_pair = assembly_embed_pair
  pipeline.WholePdbPipeline.process_item = assembly_process_item

