#!/usr/bin/env python
"""Explicit synthetic CPU harness; never imported by the production launcher.

This host's installed AF3 extension predates several source bindings.  The
harness loads that genuine extension plus clearly disclosed Python fallbacks
from scripts/af3_assembly_cpu_harness/cpp.  It is not evidence for a real GPU
run or a stock/native-disabled comparison.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HARNESS_CPP = ROOT / "scripts/af3_assembly_cpu_harness/cpp"
RUNTIME_OVERLAY = Path("/tmp/af3-assembly-cpu-runtime-overlay")
ATOM_NAMES = ("N", "CA", "C", "O", "CB")


def _bootstrap():
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  sys.path.insert(0, str(RUNTIME_OVERLAY))
  sys.meta_path = [
      finder
      for finder in sys.meta_path
      if type(finder).__name__ != "ScikitBuildRedirectingFinder"
  ]
  import alphafold3

  if Path(alphafold3.__file__).resolve().is_relative_to(ROOT / "src"):
    pass
  else:
    raise RuntimeError(f"Unexpected AF3 source origin: {alphafold3.__file__}")
  spec = importlib.util.spec_from_file_location(
      "alphafold3.cpp",
      HARNESS_CPP / "__init__.py",
      submodule_search_locations=[str(HARNESS_CPP)],
  )
  module = importlib.util.module_from_spec(spec)
  sys.modules["alphafold3.cpp"] = module
  spec.loader.exec_module(module)
  print(f"CPU HARNESS AF3_SOURCE={alphafold3.__file__} REALPATH={Path(alphafold3.__file__).resolve()}")
  print(f"CPU HARNESS NATIVE_EXTENSION={module._native.__file__}")
  print(
      "CPU HARNESS PYTHON_STAND_INS=indexing,membership object/array support,"
      "selected_* mask array conversion,map_residue_keys"
  )


def _chain_offsets(chain_index):
  return np.asarray([7.0 * chain_index, 3.0 * chain_index, 2.0 * chain_index])


def _atom_coords(chain_index, residue_index):
  center = np.asarray([4.0 * residue_index, 0.25 * residue_index, 0.0])
  center += _chain_offsets(chain_index)
  return np.asarray(
      [
          center + [-1.2, 0.0, 0.0],
          center,
          center + [1.2, 0.3, 0.0],
          center + [1.6, -0.5, 0.2],
          center + [0.0, 1.5, 0.5],
      ]
  )


def _fixture_cif(chains=("A", "A2", "B"), perturbed=False, rigid=False):
  canonical_indices = {"A": 0, "A2": 1, "B": 2}
  chain_index = {chain_id: canonical_indices[chain_id] for chain_id in chains}
  residues = {
      chain_id: ["ALA"] * 5 if chain_id != "B" else ["CYS"] * 5
      for chain_id in chains
  }
  entities = {"A": 1, "A2": 1, "B": 2}
  lines = ["data_af3_assembly_fixture", "#", "loop_", "_entity.id", "_entity.type", "_entity.pdbx_description"]
  lines.extend(["1 polymer receptor", "2 polymer background", "#"])
  lines.extend([
      "loop_", "_entity_poly.entity_id", "_entity_poly.type",
      "_entity_poly.pdbx_seq_one_letter_code", "_entity_poly.pdbx_strand_id",
      "1 'polypeptide(L)' AAAAA 'A,A2'", "2 'polypeptide(L)' CCCCC B", "#",
      "loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.num",
      "_entity_poly_seq.mon_id", "_entity_poly_seq.hetero",
  ])
  for entity_id, residue_name in ((1, "ALA"), (2, "CYS")):
    for residue_index in range(1, 6):
      lines.append(f"{entity_id} {residue_index} {residue_name} n")
  lines.extend(["#", "loop_", "_struct_asym.id", "_struct_asym.entity_id"])
  lines.extend(f"{chain_id} {entities[chain_id]}" for chain_id in chains)
  lines.extend([
      "#", "_pdbx_audit_revision_history.revision_date 1989-11-17", "#",
      "loop_", "_pdbx_poly_seq_scheme.asym_id", "_pdbx_poly_seq_scheme.entity_id",
      "_pdbx_poly_seq_scheme.seq_id", "_pdbx_poly_seq_scheme.mon_id",
      "_pdbx_poly_seq_scheme.ndb_seq_num", "_pdbx_poly_seq_scheme.pdb_seq_num",
      "_pdbx_poly_seq_scheme.auth_seq_num", "_pdbx_poly_seq_scheme.pdb_mon_id",
      "_pdbx_poly_seq_scheme.auth_mon_id", "_pdbx_poly_seq_scheme.pdb_strand_id",
      "_pdbx_poly_seq_scheme.pdb_ins_code", "_pdbx_poly_seq_scheme.hetero",
  ])
  for chain_id in chains:
    for residue_index, residue_name in enumerate(residues[chain_id], start=1):
      lines.append(
          f"{chain_id} {entities[chain_id]} {residue_index} {residue_name} "
          f"{residue_index} {residue_index} {residue_index} {residue_name} "
          f"{residue_name} {chain_id} ? n"
      )
  lines.extend([
      "#", "loop_", "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol",
      "_atom_site.label_atom_id", "_atom_site.label_alt_id", "_atom_site.label_comp_id",
      "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id",
      "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x", "_atom_site.Cartn_y",
      "_atom_site.Cartn_z", "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
      "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
      "_atom_site.auth_atom_id", "_atom_site.pdbx_formal_charge", "_atom_site.pdbx_PDB_model_num",
  ])
  rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
  atom_id = 0
  for chain_id in chains:
    for residue_index, residue_name in enumerate(residues[chain_id]):
      coords = _atom_coords(chain_index[chain_id], residue_index)
      if perturbed and chain_id == "A2":
        coords = coords + np.asarray([8.0, -3.0, 2.0])
      if rigid and chain_id != "B":
        coords = coords @ rotation.T + np.asarray([11.0, -5.0, 4.0])
      for atom_name, coord in zip(ATOM_NAMES, coords, strict=True):
        atom_id += 1
        element = "N" if atom_name == "N" else "O" if atom_name == "O" else "C"
        lines.append(
            f"ATOM {atom_id} {element} {atom_name} . {residue_name} {chain_id} "
            f"{entities[chain_id]} {residue_index + 1} ? "
            f"{coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f} 1.00 0.00 "
            f"{residue_index + 1} {residue_name} {chain_id} {atom_name} ? 1"
        )
  lines.append("#")
  return "\n".join(lines) + "\n"


def _policy(mode):
  return {
      "schema": "af3.assembly_template_policy/v1",
      "mode": mode,
      "independent_template_copies": mode != "off",
      "parent_assembly_id": "synthetic-benign-receptor",
      "fixed_chains": ["A", "A2"],
      "variable_chains": ["B"],
      "allowed_cross_chain_groups": [["A", "A2"]],
      "slots": [
          {
              "slot": 0, "source": "single_chain", "chains": ["A"],
              "templates_by_chain": {"A": "A.mmcif"}, "chain_map": {"A": "A"},
              "query_to_template": {"A": {}}, "allowed_cross_chain_groups": [],
              "geometry_valid": True, "source_digest": "sha256:" + "0" * 64,
          },
          {
              "slot": 1, "source": "single_chain", "chains": ["A2"],
              "templates_by_chain": {"A2": "A2.mmcif"}, "chain_map": {"A2": "A2"},
              "query_to_template": {"A2": {}}, "allowed_cross_chain_groups": [],
              "geometry_valid": True, "source_digest": "sha256:" + "3" * 64,
          },
          {
              "slot": 2, "source": "assembly", "chains": ["A", "A2"],
              "templates_by_chain": {"A": "A.mmcif", "A2": "A2.mmcif"},
              "chain_map": {"A": "A", "A2": "A2"},
              "query_to_template": {"A": {}, "A2": {}},
              "allowed_cross_chain_groups": [["A", "A2"]], "geometry_valid": True,
              "source_digest": "sha256:" + "1" * 64,
          },
      ],
      "template_digest": "sha256:" + "2" * 64,
  }


def _feature_case(perturbed=False, rigid=False, mode="cross"):
  from alphafold3.common import folding_input
  from alphafold3.constants import mmcif_names
  from alphafold3.model import assembly_templates
  from alphafold3.model import atom_layout
  from alphafold3.model import features

  cifs = {
      chain_id: _fixture_cif((chain_id,), perturbed=perturbed, rigid=rigid)
      for chain_id in ("A", "A2")
  }
  all_tokens = atom_layout.atom_layout.AtomLayout(
      atom_name=np.asarray(["CA"] * 15, dtype=object),
      atom_element=np.asarray(["C"] * 15, dtype=object),
      res_id=np.asarray(list(range(1, 6)) * 3, dtype=np.int32),
      res_name=np.asarray(["ALA"] * 10 + ["CYS"] * 5, dtype=object),
      chain_type=np.asarray([mmcif_names.PROTEIN_CHAIN] * 15, dtype=object),
      chain_id=np.asarray(["A"] * 5 + ["A2"] * 5 + ["B"] * 5, dtype=object),
  )
  padding = features.PaddingShapes(17, 0, 3, 4, 15)
  template_a = folding_input.Template(
      mmcif=cifs["A"], query_to_template_map={i: i for i in range(5)}
  )
  template_a2 = folding_input.Template(
      mmcif=cifs["A2"], query_to_template_map={i: i for i in range(5)}
  )
  template_map = {
      "A": [template_a, template_a],
      "A2": [template_a2, template_a2],
      "B": [],
  }
  assembly_templates._STOCK_COMPUTE_FEATURES = features.Templates.compute_features
  assembly_templates._STOCK_TOKEN_FEATURES = features.TokenFeatures.compute_features
  assembly_templates._CURRENT_CONTEXT = assembly_templates.RuntimeContext(
      policy=assembly_templates.Policy(_policy(mode), ROOT), chain_ids=("A", "A2", "B")
  )
  token_features = assembly_templates._patched_token_features(all_tokens, padding_shapes=padding)
  kwargs = dict(
      all_tokens=all_tokens,
      standard_token_idxs=np.arange(15, dtype=np.int32),
      padding_shapes=padding,
      templates_by_chain_id=template_map,
      max_templates=4,
      logging_name="synthetic_cpu",
  )
  result = assembly_templates._patched_compute_features(**kwargs)
  specs = assembly_templates._TEMPLATE_ROW_SPECS
  return result, specs, token_features, assembly_templates._TOKEN_CHAIN_MAPPING, kwargs


def _test_real_features():
  from alphafold3.constants import atom_types
  from alphafold3.model import features

  base, specs, tokens, mapping, kwargs = _feature_case()
  assert [(spec.row_index, spec.chains) for spec in specs] == [(2, ("A", "A2"))]
  assert mapping == {"A": 1, "A2": 2, "B": 3}
  ca = atom_types.ATOM14_ORDER["ALA"]["CA"]
  a_expected = _atom_coords(0, 0)[1]
  a2_expected = _atom_coords(1, 0)[1]
  np.testing.assert_allclose(base.atom_positions[0, 0, ca], a_expected, atol=1e-6)
  np.testing.assert_allclose(base.atom_positions[1, 5, ca], a2_expected, atol=1e-6)
  np.testing.assert_array_equal(base.atom_mask[:, 10:15], False)
  np.testing.assert_array_equal(base.atom_positions[:, 10:15], 0)
  np.testing.assert_array_equal(base.atom_mask[:, 15:], False)
  np.testing.assert_array_equal(base.atom_positions[:, 15:], 0)

  from alphafold3.common import folding_input
  swapped_map = dict(kwargs["templates_by_chain_id"])
  swapped_map["A"], swapped_map["A2"] = swapped_map["A2"], swapped_map["A"]
  swapped = __import__("alphafold3.model.assembly_templates", fromlist=["_patched_compute_features"])._patched_compute_features(
      **{**kwargs, "templates_by_chain_id": swapped_map}
  )
  np.testing.assert_allclose(swapped.atom_positions[0, :5], base.atom_positions[1, 5:10])
  np.testing.assert_allclose(swapped.atom_positions[1, 5:10], base.atom_positions[0, :5])
  np.testing.assert_array_equal(swapped.atom_mask[0, 5:], False)
  np.testing.assert_array_equal(swapped.atom_mask[1, :5], False)
  token_features_2 = features.TokenFeatures.compute_features(kwargs["all_tokens"], kwargs["padding_shapes"])
  for field in ("entity_id", "asym_id", "sym_id", "aatype"):
    np.testing.assert_array_equal(getattr(tokens, field), getattr(token_features_2, field))
  print("PASS real feature copy-swap, stock asym mapping, B/padding zero")


def _template_row(features, row=2):
  return type(features)(features.aatype[row], features.atom_positions[row], features.atom_mask[row])


def _test_real_embedding():
  from alphafold3.model import assembly_template_masks
  from alphafold3.model import model_config
  from alphafold3.model import features as af3_features
  from alphafold3.model.network import modules
  from alphafold3.model.network import template_modules
  import haiku as hk
  import jax
  import jax.numpy as jnp

  base, specs, tokens, mapping, _ = _feature_case()
  intra_features, intra_specs, _, _, _ = _feature_case(mode="intra")
  digest = assembly_template_masks.template_tensor_digest(base)
  assert digest == assembly_template_masks.template_tensor_digest(intra_features)
  assert specs == intra_specs
  perturbed, _, _, _, _ = _feature_case(perturbed=True)
  rigid, _, _, _, _ = _feature_case(rigid=True)
  common = dict(
      asym_id=jnp.asarray(tokens.asym_id),
      template_atom_mask=jnp.asarray(base.atom_mask),
      chain_mapping=mapping,
      template_row_specs=specs,
      fixed_chains=("A", "A2"),
      dtype=jnp.float32,
  )
  intra = assembly_template_masks.build_template_multichain_masks(mode="intra", **common)[2]
  cross = assembly_template_masks.build_template_multichain_masks(mode="cross", **common)[2]
  config = template_modules.TemplateEmbedding.Config(
      template_stack=modules.PairFormerIteration.Config(num_layer=0), num_channels=4
  )
  global_config = model_config.GlobalConfig(
      bfloat16="none", final_init="linear", flash_attention_implementation="xla"
  )
  query = jnp.asarray(np.linspace(-0.2, 0.2, 17 * 17 * 3, dtype=np.float32).reshape(17, 17, 3))
  padding = jnp.asarray(tokens.mask[:, None] * tokens.mask[None, :], dtype=jnp.float32)

  def forward(template, mask):
    module = template_modules.SingleTemplateEmbedding(config, global_config)
    return module(query, template, padding, mask, jax.random.PRNGKey(7))

  transformed = hk.transform(forward)
  base_template = _template_row(base)
  params = transformed.init(jax.random.PRNGKey(11), base_template, intra)
  intra_base = transformed.apply(params, jax.random.PRNGKey(11), base_template, intra)
  intra_perturbed = transformed.apply(params, jax.random.PRNGKey(11), _template_row(perturbed), intra)
  cross_base = transformed.apply(params, jax.random.PRNGKey(11), base_template, cross)
  cross_perturbed = transformed.apply(params, jax.random.PRNGKey(11), _template_row(perturbed), cross)
  intra_rigid = transformed.apply(params, jax.random.PRNGKey(11), _template_row(rigid), intra)
  cross_rigid = transformed.apply(params, jax.random.PRNGKey(11), _template_row(rigid), cross)
  np.testing.assert_allclose(intra_base, intra_perturbed, atol=1e-5, rtol=1e-5)
  assert float(np.max(np.abs(cross_base - cross_perturbed))) > 1e-6
  np.testing.assert_allclose(intra_base, intra_rigid, atol=1e-5, rtol=1e-5)
  np.testing.assert_allclose(cross_base, cross_rigid, atol=1e-5, rtol=1e-5)
  assert np.isfinite(np.asarray(cross_base)).all()
  rigid_delta = max(
      float(np.max(np.abs(intra_base - intra_rigid))),
      float(np.max(np.abs(cross_base - cross_rigid))),
  )
  print(
      f"PASS real SingleTemplateEmbedding: tensor_digest={digest} "
      f"intra_delta={float(np.max(np.abs(intra_base - intra_perturbed))):.6g} "
      f"cross_delta={float(np.max(np.abs(cross_base - cross_perturbed))):.6g} "
      f"common_rigid_max_delta={rigid_delta:.6g}"
  )


def _load_prepare():
  spec = importlib.util.spec_from_file_location(
      "prepare_af3_assembly_templates", ROOT / "scripts/prepare_af3_assembly_templates.py"
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _test_cli(tmp):
  from alphafold3 import structure
  from alphafold3.model import assembly_templates

  prepare = _load_prepare()
  source = tmp / "benign_receptor_with_background.cif"
  source.write_text(_fixture_cif(), encoding="utf-8")
  source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
  input_json = tmp / "input.json"
  input_json.write_text(json.dumps({"sequences": [
      {"protein": {"id": "A", "sequence": "AAAAA"}},
      {"protein": {"id": "A2", "sequence": "AAAAA"}},
      {"protein": {"id": "B", "sequence": "CCCCC", "templates": []}},
  ]}), encoding="utf-8")
  policies = {}
  assets = {}
  for mode in ("intra", "cross"):
    out = tmp / mode
    policy_path = out / "policy.json"
    args = [
        "--assembly-cif", str(source), "--input-json", str(input_json),
        "--parent-assembly-id", "synthetic-benign-receptor",
        "--fixed-chain", "A", "--fixed-chain", "A2",
        "--allowed-cross", "A,A2", "--mode", mode,
        "--output-dir", str(out), "--policy-out", str(policy_path),
    ]
    prepare.main(args)
    policies[mode] = json.loads(policy_path.read_text())
    assets[mode] = {}
    for chain_id in ("A", "A2"):
      path = out / "chains" / f"{chain_id}.mmcif"
      assets[mode][chain_id] = path.read_bytes()
      parsed = structure.from_mmcif(path.read_text())
      assert set(parsed.chain_id) == {chain_id}
      assert set(parsed.atom_name) <= set(ATOM_NAMES)
      assert "B" not in set(parsed.chain_id)
  assert assets["intra"] == assets["cross"]
  intra_without_mode = {**policies["intra"], "mode": "cross"}
  assert intra_without_mode == policies["cross"]
  for policy in policies.values():
    assert len(policy["slots"]) == 3
    assert policy["slots"][-1]["source"] == "assembly"
    assert policy["template_digest"] == policies["intra"]["template_digest"]
    for chain_id in ("A", "A2"):
      assert any(slot["source"] == "single_chain" and chain_id in slot["templates_by_chain"] and slot["templates_by_chain"][chain_id] == policy["slots"][-1]["templates_by_chain"][chain_id] for slot in policy["slots"])
  assembly_templates._validate_policy(_policy("cross"))
  closed = _policy("cross")
  closed["allowed_cross_chain_groups"] = []
  closed["slots"][-1]["allowed_cross_chain_groups"] = []
  assembly_templates._validate_policy(closed)
  assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
  print("PASS CLI receptor-only matched intra/cross assets, role/source audit, empty-permission dual slot")


def _test_stock_disabled():
  from alphafold3.model import assembly_templates
  from alphafold3.model import features
  from alphafold3.model.network import template_modules

  before = features.Templates.compute_features.__func__
  before_embedding = template_modules.TemplateEmbedding.__call__
  policy = assembly_templates.Policy(_policy("off"), ROOT)
  assembly_templates._validate_policy(policy.raw)
  assembly_templates.install(policy)
  assert features.Templates.compute_features.__func__ is before
  assert template_modules.TemplateEmbedding.__call__ is before_embedding
  print("PASS stock mode=off leaves real feature/embedding methods untouched")


def main():
  _bootstrap()
  tmp = Path(tempfile.mkdtemp(prefix="af3-assembly-cpu-"))
  print(f"CPU HARNESS OUTPUTS={tmp}")
  _test_real_features()
  _test_real_embedding()
  _test_cli(tmp)
  _test_stock_disabled()
  print("ALL SYNTHETIC CPU FIXTURES PASSED; REAL GPU/STOCK NATIVE COMPARISON REMAINS")


if __name__ == "__main__":
  main()
