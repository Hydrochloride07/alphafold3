"""Synthetic-only tests for benign AF3 assembly preparation and scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_af3_assembly_dataset as prepare
import score_af3_assembly as scoring
from af3_assembly_dataset_lib import canonical_json, native_interfaces, parse_cif, read_atoms, sha256_file, write_json_if_changed


def _cif(path: Path, chains: dict[str, list[tuple[str, str, tuple[float, float, float]]]], sequences: dict[str, str]) -> Path:
  lines = ["data_fixture", "loop_", "_entity_poly.entity_id", "_entity_poly.seq_one_letter_code_can"]
  for entity, sequence in sequences.items():
    lines.append(f"{entity} {sequence}")
  lines.extend(["loop_", "_struct_asym.id", "_struct_asym.entity_id"])
  for chain, entity in zip(chains, [str(index) for index in range(1, len(chains) + 1)]):
    lines.append(f"{chain} {entity}")
  lines.extend(["loop_", "_atom_site.label_atom_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_seq_id", "_atom_site.auth_seq_id", "_atom_site.pdbx_PDB_ins_code", "_atom_site.type_symbol", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z"])
  for chain, residues in chains.items():
    for label_seq, (atom_name, comp, xyz) in enumerate(residues, 1):
      lines.append(" ".join([atom_name, comp, chain, str(label_seq), str(label_seq), "?", atom_name[0], f"{xyz[0]}", f"{xyz[1]}", f"{xyz[2]}"]))
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


def _af3_cif(
  path: Path,
  chains: dict[str, list[tuple[str, str, tuple[float, float, float]]]],
  sequences: dict[str, str],
  *,
  omit_entity_poly_seq: bool = False,
) -> Path:
  lines = ["data_fixture"]
  lines.extend(["loop_", "_entity_poly.entity_id", "_entity_poly.pdbx_strand_id", "_entity_poly.type"])
  chain_entities = {chain: str(index) for index, chain in enumerate(chains, 1)}
  for entity, sequence in sequences.items():
    chain = next(chain for chain, value in chain_entities.items() if value == entity)
    lines.append(f"{entity} {chain} polypeptide(L)")
  if not omit_entity_poly_seq:
    lines.extend(["loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.hetero", "_entity_poly_seq.mon_id", "_entity_poly_seq.num"])
    three_letter = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
        "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
        "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
        "W": "TRP", "Y": "TYR",
    }
    for entity, sequence in sequences.items():
      for number, one_letter in enumerate(sequence, 1):
        lines.append(f"{entity} n {three_letter[one_letter]} {number}")
  lines.extend(["loop_", "_struct_asym.entity_id", "_struct_asym.id"])
  for chain, entity in chain_entities.items():
    lines.append(f"{entity} {chain}")
  lines.extend(["loop_", "_atom_site.label_atom_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_seq_id", "_atom_site.auth_seq_id", "_atom_site.pdbx_PDB_ins_code", "_atom_site.type_symbol", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z"])
  for chain, residues in chains.items():
    for label_seq, (atom_name, comp, xyz) in enumerate(residues, 1):
      lines.append(" ".join([atom_name, comp, chain, str(label_seq), str(label_seq), "?", atom_name[0], f"{xyz[0]}", f"{xyz[1]}", f"{xyz[2]}"]))
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return path


def _protein_fixture(tmp_path: Path, identical_receptor: bool = False) -> tuple[Path, dict, dict]:
  receptor_sequence = "AAAA"
  second_sequence = "AAAA" if identical_receptor else "CCCC"
  chains = {
      "A": [("CA", "ALA", (float(index), 0.0, 0.0)) for index in range(4)],
      "B": [("CA", "ALA" if identical_receptor else "CYS", (10.0 + index, 0.0, 0.0)) for index in range(4)],
      "C": [("CA", "ALA", (1.5 + index, 0.0, 0.0)) for index in range(4)],
  }
  sequences = {"1": receptor_sequence, "2": second_sequence, "3": "AAAA"}
  reference = _cif(tmp_path / "native.cif", chains, sequences)
  chain_map = {
      "schema_version": 1,
      "target_id": "synthetic",
      "partner_type": "protein",
      "receptor_chains": ["A", "B"],
      "partner_chains": ["C"],
      "chains": [
          {"label_asym_id": "A", "sequence": receptor_sequence, "modifications": []},
          {"label_asym_id": "B", "sequence": second_sequence, "modifications": []},
          {"label_asym_id": "C", "sequence": "AAAA", "modifications": []},
      ],
      "native_interfaces": native_interfaces(read_atoms(reference), ["A", "B"], ["C"]),
      "reference": {"sha256": sha256_file(reference)},
  }
  return reference, chain_map, chains


def _write_chain_map(tmp_path: Path, chain_map: dict) -> Path:
  path = tmp_path / "chain_map.json"
  write_json_if_changed(path, chain_map)
  return path


def _score_args(reference: Path, chain_map: Path, model: Path, tmp_path: Path, **overrides) -> argparse.Namespace:
  values = {
      "reference": reference,
      "chain_map": chain_map,
      "model": model,
      "model_chain_map": None,
      "partner_type": None,
      "ccd": tmp_path / "unused.cif",
      "model_ccd": None,
      "dockq_executable": None,
      "expected_dockq_version": None,
      "allow_missing_dockq": True,
      "max_automorphisms": 10000,
      "self_check": False,
      "run_dir": None,
      "output": tmp_path / "score.json",
  }
  values.update(overrides)
  return argparse.Namespace(**values)


def _fake_dockq(tmp_path: Path) -> str:
  path = tmp_path / "fake-dockq"
  path.write_text(
      f"#!{sys.executable}\n"
      "import json, sys\n"
      "if '--version' in sys.argv:\n"
      " print('DockQ 2.1.3')\n"
      "elif '--help' in sys.argv:\n"
      " print('--json --small-molecule')\n"
      "else:\n"
      " small = '--small-molecule' in sys.argv\n"
      " print(json.dumps({'DockQ': None, 'LRMSD': 0.0} if small else {'DockQ': 1.0, 'Fnat': 1.0, 'iRMSD': 0.0, 'Fnonnat': 0.0}))\n",
      encoding="utf-8",
  )
  path.chmod(0o755)
  return str(path)


def test_parser_and_native_interface_filter(tmp_path: Path) -> None:
  reference, chain_map, _ = _protein_fixture(tmp_path)
  assert parse_cif(reference.read_text())["fixture"]["_entity_poly.entity_id"] == ["1", "2", "3"]
  interfaces = native_interfaces(read_atoms(reference), ["A", "B"], ["C"])
  assert len(interfaces) == 1
  assert interfaces[0]["receptor_chain"] == "A"
  assert interfaces[0]["receptor_contact_residues"] >= 3
  assert chain_map["native_interfaces"][0]["partner_chain"] == "C"


def test_af3_entity_poly_seq_reconstructs_missing_one_letter_sequences(tmp_path: Path) -> None:
  reference, chain_map, chains = _protein_fixture(tmp_path)
  model = _af3_cif(tmp_path / "af3-model.cif", chains, {"1": "AAAA", "2": "CCCC", "3": "AAAA"})
  entities, chain_entities, _ = scoring._model_sequences(model)
  assert entities == {"1": "AAAA", "2": "CCCC", "3": "AAAA"}
  assert chain_entities == {"A": "1", "B": "2", "C": "3"}
  args = _score_args(
      reference, _write_chain_map(tmp_path, chain_map), model, tmp_path,
      dockq_executable=_fake_dockq(tmp_path), expected_dockq_version="2.1.3",
  )
  result = scoring._score(args)
  assert result["status"] == "ok"
  assert result["global_chain_map_native_to_model"] == {"A": "A", "B": "B", "C": "C"}


def test_af3_missing_complete_sequence_metadata_is_an_error(tmp_path: Path) -> None:
  reference, chain_map, chains = _protein_fixture(tmp_path)
  model = _af3_cif(
      tmp_path / "missing-sequence-metadata.cif", chains, {"1": "AAAA", "2": "CCCC", "3": "AAAA"},
      omit_entity_poly_seq=True,
  )
  args = _score_args(reference, _write_chain_map(tmp_path, chain_map), model, tmp_path)
  result = scoring._safe_score(args, model, 0)
  assert result["status"] == "missing_model_sequence"
  assert result["protein_interface_dockq_mean"] is None


def test_native_protein_self_score_and_rank_free_metrics(tmp_path: Path) -> None:
  reference, chain_map, _ = _protein_fixture(tmp_path)
  chain_map_path = _write_chain_map(tmp_path, chain_map)
  args = _score_args(
      reference, chain_map_path, reference, tmp_path,
      dockq_executable=_fake_dockq(tmp_path),
      expected_dockq_version="2.1.3",
      self_check=True,
  )
  result = scoring._score(args)
  assert result["status"] == "ok"
  assert result["self_check"]["passed"] is True
  assert result["protein_interface_dockq_mean"] == 1.0
  own = result["partner_metrics"]["partner_ca_rmsd_receptor_aligned_no_partner_realignment_angstrom"]
  assert own < 1e-6
  assert result["independent_receptor_alignment"]["ligand_or_partner_used_for_receptor_alignment"] is False


def test_partner_is_not_independently_realigned(tmp_path: Path) -> None:
  reference, chain_map, chains = _protein_fixture(tmp_path)
  moved = dict(chains)
  moved["C"] = [(name, comp, (xyz[0] + 5.0, xyz[1], xyz[2])) for name, comp, xyz in chains["C"]]
  model = _cif(tmp_path / "moved.cif", moved, {"1": "AAAA", "2": "CCCC", "3": "AAAA"})
  args = _score_args(reference, _write_chain_map(tmp_path, chain_map), model, tmp_path)
  result = scoring._score(args)
  own = result["partner_metrics"]["partner_ca_rmsd_receptor_aligned_no_partner_realignment_angstrom"]
  assert own == pytest.approx(5.0)


def test_wrong_chain_map_and_missing_partner_are_not_zero_scores(tmp_path: Path) -> None:
  reference, chain_map, chains = _protein_fixture(tmp_path)
  chain_map_path = _write_chain_map(tmp_path, chain_map)
  model = _cif(tmp_path / "model.cif", chains, {"1": "AAAA", "2": "CCCC", "3": "AAAA"})
  wrong = tmp_path / "wrong-map.json"
  wrong.write_text(json.dumps({"A": "B", "B": "A", "C": "C"}), encoding="utf-8")
  args = _score_args(reference, chain_map_path, model, tmp_path, model_chain_map=wrong)
  rejected = scoring._safe_score(args, model, 0)
  assert rejected["status"] == "invalid_chain_map"
  assert rejected["protein_interface_dockq_mean"] is None
  missing_chains = {key: value for key, value in chains.items() if key != "C"}
  missing = _cif(tmp_path / "missing.cif", missing_chains, {"1": "AAAA", "2": "CCCC"})
  args = _score_args(reference, chain_map_path, missing, tmp_path)
  result = scoring._safe_score(args, missing, 0)
  assert result["status"] == "missing_model_chain"
  assert result["protein_interface_dockq_mean"] is None


def _ligand_fixture(tmp_path: Path) -> tuple[Path, dict, Path, dict]:
  chains = {
      "A": [("CA", "ALA", (float(index), 0.0, 0.0)) for index in range(4)],
      "L": [("C1", "LIG", (1.0, 0.0, 0.0)), ("C2", "LIG", (2.0, 0.0, 0.0))],
  }
  reference = _cif(tmp_path / "ligand-native.cif", chains, {"1": "AAAA"})
  ccd = tmp_path / "LIG.cif"
  ccd.write_text(
      "data_LIG\n_chem_comp.id LIG\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "C1 C 0 N\nC2 C 0 N\n"
      "loop_\n_chem_comp_bond.atom_id\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
      "C1 C2 SING N\n",
      encoding="utf-8",
  )
  chain_map = {
      "schema_version": 1,
      "target_id": "ligand-synthetic",
      "partner_type": "ligand",
      "receptor_chains": ["A"],
      "partner_chains": ["L"],
      "chains": [
          {"label_asym_id": "A", "sequence": "AAAA", "modifications": []},
          {"label_asym_id": "L", "sequence": "", "modifications": []},
      ],
      "native_interfaces": native_interfaces(read_atoms(reference), ["A"], ["L"]),
      "reference": {"sha256": sha256_file(reference)},
  }
  return reference, chain_map, ccd, chains


def test_ligand_self_score_has_no_dockq_scalar(tmp_path: Path) -> None:
  reference, chain_map, ccd, _ = _ligand_fixture(tmp_path)
  args = _score_args(
      reference, _write_chain_map(tmp_path, chain_map), reference, tmp_path,
      ccd=ccd, dockq_executable=_fake_dockq(tmp_path), expected_dockq_version="2.1.3", self_check=True,
  )
  result = scoring._score(args)
  assert result["status"] == "ok"
  assert result["self_check"]["passed"] is True
  metrics = result["interfaces"][0]["metrics"]
  assert metrics["dockq_scalar"] is None
  assert metrics["lrmsd_angstrom"] == 0.0
  own = result["partner_metrics"]
  assert own["heavy_atom_symmetry_corrected_rmsd_receptor_aligned_angstrom"] < 1e-6
  assert own["top1_success_rmsd_le_2_angstrom"] is True
  assert result["protein_interface_dockq_mean"] is None


def test_ligand_chemical_graph_automorphism_is_symmetry_corrected(tmp_path: Path) -> None:
  reference, chain_map, ccd, chains = _ligand_fixture(tmp_path)
  swapped = dict(chains)
  swapped["L"] = [("C1", "LIG", chains["L"][1][2]), ("C2", "LIG", chains["L"][0][2])]
  model = _cif(tmp_path / "swapped-ligand.cif", swapped, {"1": "AAAA"})
  args = _score_args(reference, _write_chain_map(tmp_path, chain_map), model, tmp_path, ccd=ccd)
  result = scoring._score(args)
  assert result["status"] == "partial"
  own = result["partner_metrics"]["heavy_atom_symmetry_corrected_rmsd_receptor_aligned_angstrom"]
  assert own < 1e-6


def test_missing_dockq_is_partial_not_zero(tmp_path: Path) -> None:
  reference, chain_map, _ = _protein_fixture(tmp_path)
  args = _score_args(reference, _write_chain_map(tmp_path, chain_map), reference, tmp_path)
  result = scoring._score(args)
  assert result["status"] == "partial"
  assert result["external_error"]["reason"] == "dependency_missing"
  assert result["protein_interface_dockq_mean"] is None


def test_dockq_requires_exact_full_version_pin(tmp_path: Path) -> None:
  executable = _fake_dockq(tmp_path)
  with pytest.raises(scoring.ScoringError) as unpinned:
    scoring._probe_dockq(executable, "2")
  assert unpinned.value.reason == "dependency_version_not_pinned"
  with pytest.raises(scoring.ScoringError) as mismatch:
    scoring._probe_dockq(executable, "2.1.4")
  assert mismatch.value.reason == "dependency_version_mismatch"


def test_receptor_symmetry_uses_one_global_mapping(tmp_path: Path) -> None:
  reference, chain_map, _ = _protein_fixture(tmp_path, identical_receptor=True)
  args = _score_args(reference, _write_chain_map(tmp_path, chain_map), reference, tmp_path)
  result = scoring._score(args)
  assert result["chain_map_audit"]["allowed_global_maps"] == 2
  assert result["global_chain_map_native_to_model"] == {"A": "A", "B": "B", "C": "C"}
  assert result["partner_metrics"]["partner_ca_rmsd_receptor_aligned_no_partner_realignment_angstrom"] < 1e-6


def _prepare_args(data_root: Path, pdb_id: str) -> argparse.Namespace:
  return argparse.Namespace(
      data_root=data_root, pdb_id=pdb_id, assembly_id=1,
      candidate_id="cdk4_cyclin_d1", receptor_chains="A,B", partner_chain="C",
      partner_type="protein", ccd_id=None, target_id=None, retries=0, timeout=1,
      background_policy="common_nonwater", offline=False, refreeze_derived=False,
  )


def test_actual_fixture_freezes_common_group_idempotently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  data_root = tmp_path / "dataset"
  partner_sequences = {"6P8E": ("DDDD", "ASP"), "6P8H": ("EEEE", "GLU")}

  def fake_download(url: str, destination: Path, retries: int, timeout: int, offline: bool = False) -> dict:
    sidecar = destination.with_name(destination.name + ".source.json")
    if destination.exists():
      source = json.loads(sidecar.read_text(encoding="utf-8"))
      assert sha256_file(destination) == source["sha256"]
      return source
    pdb_id = destination.parent.name
    if destination.name == "entry.json":
      content = json.dumps({"rcsb_entry_container_identifiers": {"assembly_ids": ["1"]}, "rcsb_accession_info": {"initial_release_date": "2019-01-01T00:00:00Z"}}).encode()
    elif destination.name == "entry.cif":
      content = b"data_synthetic_entry\n#\n"
    elif destination.name == "assembly-1.json":
      content = json.dumps({"rcsb_id": f"{pdb_id}-1"}).encode()
    elif destination.name == "assembly-1.cif":
      sequence, comp = partner_sequences[pdb_id]
      path = _cif(
          destination,
          {
              "A": [("CA", "ALA", (float(index), 0.0, 0.0)) for index in range(3)],
              "B": [("CA", "CYS", (5.0 + index, 0.0, 0.0)) for index in range(3)],
              "C": [("CA", comp, (1.0 + index, 0.0, 0.0)) for index in range(3)],
          },
          {"1": "AAA", "2": "CCC", "3": sequence},
      )
      path.write_text(path.read_text(encoding="utf-8") + "_refine.ls_d_res_high 2.0\n", encoding="utf-8")
      content = path.read_bytes()
    elif destination.name == "entry.fasta":
      sequence = partner_sequences[pdb_id][0]
      content = f">synthetic_A\nAAA\n>synthetic_B\nCCC\n>synthetic_C\n{sequence}\n".encode()
    else:
      content = b"synthetic source asset\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    source = {"url": url, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    write_json_if_changed(sidecar, source)
    return source

  monkeypatch.setattr(prepare, "_download", fake_download)
  first = prepare._prepare(_prepare_args(data_root, "6P8E"))
  assert first["group_status"] == "singleton_reference_only"
  second = prepare._prepare(_prepare_args(data_root, "6P8H"))
  assert second["group_status"] == "eligible"
  assert first["assembly_group_id"] == second["assembly_group_id"]
  targets = [json.loads(line) for line in (data_root / "manifest/targets.jsonl").read_text().splitlines()]
  assert len(targets) == 2
  assert targets[0]["partner_id"] != targets[1]["partner_id"]
  assert all(row["assets"]["assembly-1.cif"]["sha256"] for row in targets)
  assemblies = [json.loads(line) for line in (data_root / "manifest/assemblies.jsonl").read_text().splitlines()]
  frozen_group = next(row for row in assemblies if row["assembly_group_id"] == first["assembly_group_id"])
  assert all(row["cropping"] == [1, len(row["sequence"])] for row in frozen_group["receptor"])
  eligibility = [json.loads(line) for line in (data_root / "manifest/eligibility.jsonl").read_text().splitlines()]
  admitted = next(row for row in eligibility if row["candidate_id"] == "cdk4_cyclin_d1")
  assert admitted["declared_partner_type"] == "protein"
  assert admitted["review"]["authoritative_source_check"] == "passed_for_listed_reference_target_ids"
  before = (data_root / "manifest/targets.jsonl").read_bytes()
  assert prepare._prepare(_prepare_args(data_root, "6P8E")) == first | {"group_status": "eligible"}
  assert (data_root / "manifest/targets.jsonl").read_bytes() == before


def test_init_is_idempotent_and_contains_no_viral_candidates(tmp_path: Path) -> None:
  data_root = tmp_path / "dataset"
  args = argparse.Namespace(data_root=data_root)
  prepare._init(args)
  path = data_root / "manifest/eligibility.jsonl"
  before = path.read_bytes()
  prepare._init(args)
  assert path.read_bytes() == before
  text = path.read_text(encoding="utf-8")
  assert "HIV" not in text and "4HLA" not in text and "1HXB" not in text
  assert "6P8E" in text and "6C9Y" in text
  assert (data_root / "manifest/targets.jsonl").read_bytes() == b""
  assert (data_root / "manifest/assemblies.jsonl").read_bytes() == b""


def test_download_retry_verifies_sha_and_preserves_raw_asset(tmp_path: Path) -> None:
  source = tmp_path / "source.bin"
  source.write_bytes(b"synthetic raw asset\x00\xff")
  destination = tmp_path / "raw" / "asset.bin"
  args = (source.as_uri(), destination, 0, 1)
  first = prepare._download(*args)
  assert destination.stat().st_mode & 0o777 == 0o444
  assert first["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
  sidecar = destination.with_name(destination.name + ".source.json")
  before = sidecar.read_bytes()
  second = prepare._download(*args)
  assert second == first
  assert sidecar.read_bytes() == before


def test_immutable_jsonl_compares_json_canonical_values(tmp_path: Path) -> None:
  path = tmp_path / "records.jsonl"
  stored = {"target_id": "synthetic", "instances": [["A", "1"]]}
  prepare._update_jsonl(path, stored, "target_id")
  before = path.read_bytes()
  prepare._immutable_jsonl_update(path, {"target_id": "synthetic", "instances": [("A", "1")]}, "target_id")
  assert path.read_bytes() == before


def test_offline_missing_asset_never_opens_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  destination = tmp_path / "missing.bin"
  def forbidden(*args, **kwargs):
    raise AssertionError("network was opened")
  monkeypatch.setattr(prepare.urllib.request, "urlopen", forbidden)
  with pytest.raises(RuntimeError, match="no network connection was opened"):
    prepare._download("https://example.invalid/missing", destination, 2, 1, True)
  assert not destination.exists()


def test_af3_ranking_score_ties_use_sample_id(tmp_path: Path) -> None:
  run_dir = tmp_path / "run"
  run_dir.mkdir()
  for sample, score in [(1, 0.9), (0, 0.9), (2, 1.0)]:
    model = run_dir / f"fold_x_model_{sample}.cif"
    model.write_text("data_model\n", encoding="utf-8")
    summary = run_dir / f"fold_x_model_{sample}_summary_confidences.json"
    summary.write_text(json.dumps({"ranking_score": score}), encoding="utf-8")
  ranked = scoring._ranking_samples(run_dir)
  assert [row["sample_id"] for row in ranked] == [2, 0, 1]


def test_run_output_has_top1_status_and_oracle(tmp_path: Path) -> None:
  reference, chain_map, _ = _protein_fixture(tmp_path)
  run_dir = tmp_path / "run"
  run_dir.mkdir()
  for sample, score in [(0, 0.9), (1, 0.8)]:
    model = run_dir / f"fold_x_model_{sample}.cif"
    model.write_bytes(reference.read_bytes())
    (run_dir / f"fold_x_model_{sample}_summary_confidences.json").write_text(json.dumps({"ranking_score": score}), encoding="utf-8")
  args = _score_args(
      reference, _write_chain_map(tmp_path, chain_map), reference, tmp_path,
      run_dir=run_dir, dockq_executable=_fake_dockq(tmp_path), expected_dockq_version="2.1.3",
  )
  result = scoring._score_run(args)
  assert result["status"] == "ok"
  assert result["selection"]["selected_sample_id"] == 0
  assert result["oracle_diagnostic"]["diagnostic_only"] is True
  assert len(result["all_samples"]) == 2
