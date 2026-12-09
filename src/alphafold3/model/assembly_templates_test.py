"""CPU tests for assembly-template masking and matched-mode tensors."""

from dataclasses import dataclass
import copy

from alphafold3.model import assembly_templates
from alphafold3.model.assembly_template_masks import AssemblyRowSpec
from alphafold3.model.assembly_template_masks import build_template_multichain_masks
from alphafold3.model.assembly_template_masks import template_tensor_digest
import jax.numpy as jnp
import numpy as np
import sys
import types


@dataclass(frozen=True)
class _Templates:
  aatype: np.ndarray
  atom_positions: np.ndarray
  atom_mask: np.ndarray


@dataclass(frozen=True)
class _PaddingShapes:
  num_tokens: int
  msa_size: int
  num_chains: int
  num_templates: int
  num_atoms: int


@dataclass(frozen=True)
class _FeatureModule:
  Templates = _Templates


class _FakeTokens:
  def __init__(self, chain_id):
    self.chain_id = np.asarray(chain_id, dtype=object)

  @property
  def shape(self):
    return self.chain_id.shape

  def __getitem__(self, indices):
    return _FakeTokens(self.chain_id[indices])


def _base_policy(mode: str) -> dict:
  slots = [
      {
          "slot": 0,
          "source": "single_chain",
          "chains": ["A"],
          "templates_by_chain": {"A": "a.mmcif"},
          "chain_map": {"A": "A"},
          "query_to_template": {"A": {}},
          "allowed_cross_chain_groups": [],
          "geometry_valid": True,
          "source_digest": "sha256:" + "0" * 64,
      },
      {
          "slot": 1,
          "source": "assembly",
          "chains": ["A", "A2"],
          "templates_by_chain": {"A": "a.mmcif", "A2": "a2.mmcif"},
          "chain_map": {"A": "A", "A2": "B"},
          "query_to_template": {"A": {}, "A2": {}},
          "allowed_cross_chain_groups": [["A", "A2"]],
          "geometry_valid": True,
          "source_digest": "sha256:" + "1" * 64,
      },
      {
          "slot": 2,
          "source": "assembly",
          "chains": ["A2", "A3"],
          "templates_by_chain": {"A2": "a2.mmcif", "A3": "a3.mmcif"},
          "chain_map": {"A2": "A", "A3": "B"},
          "query_to_template": {"A2": {}, "A3": {}},
          "allowed_cross_chain_groups": [],
          "geometry_valid": True,
          "source_digest": "sha256:" + "2" * 64,
      },
      {
          "slot": 3,
          "source": "assembly",
          "chains": ["A3", "A"],
          "templates_by_chain": {"A3": "a3.mmcif", "A": "a.mmcif"},
          "chain_map": {"A3": "A", "A": "B"},
          "query_to_template": {"A3": {}, "A": {}},
          "allowed_cross_chain_groups": [["A3", "A"]],
          "geometry_valid": True,
          "source_digest": "sha256:" + "3" * 64,
      },
  ]
  return {
      "schema": assembly_templates.POLICY_SCHEMA,
      "mode": mode,
      "independent_template_copies": True,
      "parent_assembly_id": "fixture",
      "fixed_chains": ["A", "A2", "A3"],
      "variable_chains": ["B"],
      "allowed_cross_chain_groups": [["A", "A2"], ["A3", "A"]],
      "slots": slots,
      "template_digest": "sha256:" + "4" * 64,
  }


def _fake_stock_features(**kwargs):
  template_map = kwargs["templates_by_chain_id"]
  target_chain = next(
      chain_id for chain_id, templates in template_map.items() if templates
  )
  coordinates = {
      "A": [1.0, 2.0, 3.0],
      "A2": [4.0, 5.0, 6.0],
      "A3": [7.0, 8.0, 9.0],
  }[target_chain]
  num_tokens = kwargs["padding_shapes"].num_tokens
  aatype = np.full((3, num_tokens), assembly_templates._GAP_RESIDUE, dtype=np.int32)
  atom_positions = np.zeros((3, num_tokens, 1, 3), dtype=np.float32)
  atom_mask = np.zeros((3, num_tokens, 1), dtype=bool)
  aatype[0, 0] = 0
  atom_positions[0, 0, 0] = coordinates
  atom_mask[0, 0, 0] = True
  return _Templates(
      aatype=aatype,
      atom_positions=atom_positions,
      atom_mask=atom_mask,
  )


def test_intra_and_cross_have_identical_template_tensors():
  kwargs = {
      "all_tokens": _FakeTokens(["A", "A", "A2", "A2", "A3", "A3"]),
      "templates_by_chain_id": {"A": ["a"], "A2": ["a2"], "A3": ["a3"]},
      "padding_shapes": _PaddingShapes(
          num_tokens=6,
          msa_size=0,
          num_chains=4,
          num_templates=6,
          num_atoms=6,
      ),
      "standard_token_idxs": np.arange(6),
      "max_templates": 6,
      "logging_name": "fixture",
  }
  original_stock = assembly_templates._STOCK_COMPUTE_FEATURES
  original_context = assembly_templates._CURRENT_CONTEXT
  original_features = sys.modules.get("alphafold3.model.features")
  try:
    assembly_templates._STOCK_COMPUTE_FEATURES = _fake_stock_features
    sys.modules["alphafold3.model.features"] = _FeatureModule
    intra_raw = _base_policy("intra")
    cross_raw = _base_policy("cross")
    assembly_templates._validate_policy(intra_raw)
    assembly_templates._validate_policy(cross_raw)
    intra = assembly_templates.Policy(intra_raw, None)
    cross = assembly_templates.Policy(cross_raw, None)
    assembly_templates._CURRENT_CONTEXT = assembly_templates.RuntimeContext(
        policy=intra,
        chain_ids=("A", "A2", "A3", "B"),
    )
    intra_features = assembly_templates._patched_compute_features(**kwargs)
    intra_specs = assembly_templates._TEMPLATE_ROW_SPECS
    assembly_templates._CURRENT_CONTEXT = assembly_templates.RuntimeContext(
        policy=cross,
        chain_ids=("A", "A2", "A3", "B"),
    )
    cross_features = assembly_templates._patched_compute_features(**kwargs)
    cross_specs = assembly_templates._TEMPLATE_ROW_SPECS
  finally:
    assembly_templates._STOCK_COMPUTE_FEATURES = original_stock
    assembly_templates._CURRENT_CONTEXT = original_context
    if original_features is None:
      sys.modules.pop("alphafold3.model.features", None)
    else:
      sys.modules["alphafold3.model.features"] = original_features

  np.testing.assert_array_equal(intra_features.aatype, cross_features.aatype)
  np.testing.assert_array_equal(
      intra_features.atom_positions, cross_features.atom_positions
  )
  np.testing.assert_array_equal(intra_features.atom_mask, cross_features.atom_mask)
  assert (
      template_tensor_digest(intra_features)
      == template_tensor_digest(cross_features)
  )
  assert [
      (spec.row_index, spec.chains) for spec in intra_specs
  ] == [(spec.row_index, spec.chains) for spec in cross_specs]
  assert [(spec.row_index, spec.chains) for spec in intra_specs] == [
      (3, ("A", "A2")),
      (4, ("A2", "A3")),
      (5, ("A3", "A")),
  ]
  assert intra_features.aatype.shape == (6, 6)


def test_slot_local_permissions_have_no_cross_slot_leakage():
  chain_mapping = {"A": 1, "A2": 2, "A3": 3, "B": 4}
  asym_id = jnp.asarray([1, 1, 2, 2, 3, 4, 0], dtype=jnp.int32)
  atom_mask = np.zeros((4, 7, 1), dtype=bool)
  atom_mask[0, :2, 0] = True
  atom_mask[1, [0, 1, 2, 3], 0] = True
  atom_mask[2, [2, 3, 4], 0] = True
  atom_mask[3, [4, 0], 0] = True
  specs = [
      assembly_templates.AssemblyRowSpec(
          row_index=1,
          slot_index=1,
          chains=("A", "A2"),
          allowed_pairs=(("A", "A2"),),
      ),
      assembly_templates.AssemblyRowSpec(
          row_index=2,
          slot_index=2,
          chains=("A2", "A3"),
          allowed_pairs=(),
      ),
      assembly_templates.AssemblyRowSpec(
          row_index=3,
          slot_index=3,
          chains=("A3", "A"),
          allowed_pairs=(("A3", "A"),),
      ),
  ]
  common = {
      "asym_id": asym_id,
      "template_atom_mask": jnp.asarray(atom_mask),
      "chain_mapping": chain_mapping,
      "template_row_specs": specs,
      "fixed_chains": ("A", "A2", "A3"),
      "dtype": jnp.float32,
  }
  intra = build_template_multichain_masks(mode="intra", **common)
  cross = build_template_multichain_masks(mode="cross", **common)

  assert bool(cross[1, 0, 2])
  assert not bool(intra[1, 0, 2])
  assert not bool(cross[1, 2, 4])
  assert not bool(cross[1, 0, 4])
  np.testing.assert_array_equal(intra[2], cross[2])
  assert bool(cross[3, 4, 0])
  assert not bool(intra[3, 4, 0])
  assert not bool(cross[3, 4, 2])
  np.testing.assert_array_equal(cross[:, 5, :], False)
  np.testing.assert_array_equal(cross[:, :, 5], False)
  np.testing.assert_array_equal(cross[:, 6, :], False)
  np.testing.assert_array_equal(cross[:, :, 6], False)


def test_empty_cross_permissions_and_runtime_role_validation():
  raw = _base_policy("cross")
  raw["allowed_cross_chain_groups"] = []
  for slot in raw["slots"]:
    slot["allowed_cross_chain_groups"] = []
  assembly_templates._validate_policy(raw)

  invalid = copy.deepcopy(raw)
  invalid["slots"][1]["geometry_valid"] = False
  try:
    assembly_templates._validate_policy(invalid)
  except ValueError as error:
    assert "geometry-valid" in str(error)
  else:
    raise AssertionError("Invalid declared geometry was accepted")

  class _Chain:
    def __init__(self, chain_id):
      self.id = chain_id
      self.templates = ()

  class _Input:
    chains = (_Chain("A"), _Chain("A2"), _Chain("A3"), _Chain("UNASSIGNED"))
    protein_chains = chains

  policy = assembly_templates.Policy(raw, None)
  try:
    assembly_templates._validate_runtime_chains(
        policy, tuple(chain.id for chain in _Input.chains), _Input
    )
  except ValueError as error:
    assert "unassigned" in str(error)
  else:
    raise AssertionError("Unassigned input role was accepted")
