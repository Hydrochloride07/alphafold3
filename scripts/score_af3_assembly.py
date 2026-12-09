#!/usr/bin/env python3
"""Score protein and ligand B entities against frozen experimental assemblies."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from af3_assembly_dataset_lib import (
    Atom,
    canonical_json,
    first_block,
    loop_rows,
    native_interfaces,
    read_atoms,
    sha256_file,
    write_json_if_changed,
)

import numpy as np


class ScoringError(Exception):
  def __init__(self, reason: str, message: str):
    super().__init__(message)
    self.reason = reason


_AMINO_ACID_ONE_LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "UNK": "X",
}


def _load_chain_map(path: Path) -> dict[str, Any]:
  value = json.loads(path.read_text(encoding="utf-8"))
  required = {"receptor_chains", "partner_chains", "partner_type", "chains", "native_interfaces"}
  missing = sorted(required - set(value))
  if missing:
    raise ScoringError("invalid_chain_map", f"Missing chain-map keys: {missing}")
  if len(value["partner_chains"]) != 1:
    raise ScoringError("unsupported_multi_partner", "Scoring currently requires exactly one B chain")
  if not value["receptor_chains"]:
    raise ScoringError("invalid_chain_map", "No receptor chains")
  return value


def _sequence_value(value: str | None) -> str:
  if value is None:
    return ""
  sequence = re.sub(r"\s+", "", value).upper()
  return "" if sequence in {"", ".", "?"} else sequence


def _entity_poly_sequences(block: dict[str, list[str]]) -> dict[str, str]:
  entities = {}
  polymer_types = {}
  for row in loop_rows(block, "_entity_poly."):
    entity_id = row.get("entity_id")
    if not entity_id or entity_id in {".", "?"}:
      continue
    polymer_types[entity_id] = row.get("type", "")
    sequence = _sequence_value(
        row.get("pdbx_seq_one_letter_code_can", row.get("seq_one_letter_code_can"))
    )
    if sequence:
      entities[entity_id] = sequence

  if "_entity_poly_seq.entity_id" not in block:
    return entities
  required = {
      "_entity_poly_seq.entity_id",
      "_entity_poly_seq.num",
      "_entity_poly_seq.mon_id",
  }
  missing = sorted(required - set(block))
  if missing:
    raise ScoringError("invalid_model_sequence", f"Incomplete _entity_poly_seq columns: {missing}")
  grouped: dict[str, list[dict[str, str]]] = {}
  for row in loop_rows(block, "_entity_poly_seq."):
    entity_id = row.get("entity_id", "")
    if not entity_id or entity_id in {".", "?"}:
      raise ScoringError("invalid_model_sequence", "_entity_poly_seq has a missing entity_id")
    grouped.setdefault(entity_id, []).append(row)

  for entity_id, rows in grouped.items():
    if entity_id in entities:
      continue
    polymer_type = polymer_types.get(entity_id, "").upper()
    if polymer_type and not polymer_type.startswith("POLYPEPTIDE"):
      continue
    ordered = []
    for row in rows:
      number = row.get("num", "").strip()
      monomer = row.get("mon_id", "").strip().upper()
      if not number.isdigit() or monomer in {"", ".", "?"}:
        raise ScoringError(
            "invalid_model_sequence",
            f"Malformed _entity_poly_seq row for entity {entity_id}",
        )
      ordered.append((int(number), monomer))
    ordered.sort()
    numbers = [number for number, _ in ordered]
    if numbers != list(range(1, len(ordered) + 1)):
      raise ScoringError(
          "invalid_model_sequence",
          f"_entity_poly_seq numbering for entity {entity_id} is not contiguous from 1",
      )
    try:
      entities[entity_id] = "".join(_AMINO_ACID_ONE_LETTER[monomer] for _, monomer in ordered)
    except KeyError as error:
      raise ScoringError(
          "invalid_model_sequence",
          f"Unsupported polymer monomer {error.args[0]!r} in _entity_poly_seq",
      ) from error
  return entities


def _model_sequences(path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
  block = first_block(path)
  entities = _entity_poly_sequences(block)
  chain_entities = {row["id"]: row["entity_id"] for row in loop_rows(block, "_struct_asym.")}
  modifications: dict[str, list[str]] = {}
  for row in loop_rows(block, "_atom_site."):
    comp = row["label_comp_id"]
    if comp not in {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}:
      modifications.setdefault(row["label_asym_id"], []).append(comp)
  return entities, chain_entities, {chain: sorted(set(values)) for chain, values in modifications.items()}


def _candidate_chain_maps(
  chain_map: dict[str, Any],
  model_path: Path,
  supplied_path: Path | None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
  entities, chain_entities, modifications = _model_sequences(model_path)
  native_chains = {row["label_asym_id"]: row for row in chain_map["chains"]}
  receptor = chain_map["receptor_chains"]
  partner = chain_map["partner_chains"][0]
  required = receptor + [partner]
  supplied = None
  if supplied_path is not None:
    supplied = json.loads(supplied_path.read_text(encoding="utf-8"))
    if set(supplied) != set(required) or len(set(supplied.values())) != len(required):
      raise ScoringError("invalid_chain_map", "Model map must be a bijection over receptor and B chains")
    base = {native: supplied[native] for native in required}
    candidates = [base]
  else:
    missing = [chain for chain in required if chain not in chain_entities]
    if missing:
      raise ScoringError("missing_model_chain", f"Model lacks chains and no map was supplied: {missing}")
    base = {chain: chain for chain in required}
    candidates = [base]
    groups: dict[str, list[str]] = {}
    for chain in receptor:
      row = native_chains[chain]
      fingerprint = canonical_json([row["sequence"], row.get("modifications", [])])
      groups.setdefault(fingerprint, []).append(chain)
    for equal_chains in groups.values():
      if len(equal_chains) > 1:
        expanded = []
        for mapping in candidates:
          for permutation in itertools.permutations(equal_chains):
            candidate = dict(mapping)
            for native, model in zip(equal_chains, permutation):
              candidate[native] = mapping[model]
            expanded.append(candidate)
        candidates = expanded
  validated = []
  for mapping in candidates:
    for native_chain in required:
      model_chain = mapping[native_chain]
      if model_chain not in chain_entities:
        raise ScoringError("missing_model_chain", f"Model chain {model_chain} is absent")
      if chain_map["partner_type"] == "protein" or native_chain in receptor:
        entity = chain_entities[model_chain]
        if entity not in entities:
          raise ScoringError("missing_model_sequence", f"Model chain {model_chain} lacks entity_poly sequence")
        native_sequence = native_chains[native_chain]["sequence"]
        if entities[entity] != native_sequence:
          raise ScoringError("invalid_chain_map", f"Sequence mismatch for native {native_chain} -> model {model_chain}")
        native_modifications = native_chains[native_chain].get("modifications", [])
        if modifications.get(model_chain, []) != native_modifications:
          raise ScoringError("invalid_chain_map", f"Modification mismatch for native {native_chain} -> model {model_chain}")
    validated.append(mapping)
  unique = {canonical_json(item): item for item in validated}
  return list(unique.values()), {
      "allowed_global_maps": len(unique),
      "symmetry_permutations_enabled": supplied_path is None,
      "selection_rule": "minimum_receptor_aligned_partner_rmsd",
  }


def _residue_index(atoms: list[Atom], chain: str) -> dict[tuple[str, str], list[Atom]]:
  grouped: dict[tuple[str, str], list[Atom]] = {}
  for atom in atoms:
    if atom.label_asym_id == chain:
      position = atom.label_seq_id if atom.label_seq_id.isdigit() else f"auth:{atom.auth_seq_id}:{atom.insertion_code}"
      grouped.setdefault((position, atom.comp_id), []).append(atom)
  return grouped


def _ca_pairs(
  native_atoms: list[Atom],
  model_atoms: list[Atom],
  native_chain: str,
  model_chain: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
  native_residues = _residue_index(native_atoms, native_chain)
  model_residues = _residue_index(model_atoms, model_chain)
  pairs = []
  for key in sorted(native_residues.keys() & model_residues.keys()):
    native_ca = [atom for atom in native_residues[key] if atom.atom_id == "CA"]
    model_ca = [atom for atom in model_residues[key] if atom.atom_id == "CA"]
    if len(native_ca) == 1 and len(model_ca) == 1:
      pairs.append((np.array(native_ca[0].xyz), np.array(model_ca[0].xyz)))
  return pairs


def _kabsch_transform(native: np.ndarray, model: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
  native_center = native.mean(axis=0)
  model_center = model.mean(axis=0)
  native_centered = native - native_center
  model_centered = model - model_center
  covariance = model_centered.T @ native_centered
  left, _, right_transposed = np.linalg.svd(covariance)
  correction = np.eye(3)
  correction[2, 2] = np.sign(np.linalg.det(left @ right_transposed))
  rotation = left @ correction @ right_transposed
  translation = native_center - model_center @ rotation
  fitted = model_centered @ rotation
  rmsd = float(np.sqrt(np.mean(np.sum((fitted - native_centered) ** 2, axis=1))))
  return rotation, translation, rmsd


def _receptor_alignment(
  native_atoms: list[Atom],
  model_atoms: list[Atom],
  chain_map: dict[str, Any],
  mapping: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
  pairs = []
  for native_chain in chain_map["receptor_chains"]:
    pairs.extend(_ca_pairs(native_atoms, model_atoms, native_chain, mapping[native_chain]))
  if len(pairs) < 3:
    raise ScoringError("insufficient_alignment_atoms", f"Only {len(pairs)} common receptor CA atoms")
  native = np.array([pair[0] for pair in pairs])
  model = np.array([pair[1] for pair in pairs])
  rotation, translation, rmsd = _kabsch_transform(native, model)
  return rotation, translation, {
      "receptor_ca_atoms": len(pairs),
      "receptor_ca_rmsd_after_independent_alignment_angstrom": rmsd,
      "ligand_or_partner_used_for_receptor_alignment": False,
  }


def _protein_partner_metrics(
  native_atoms: list[Atom],
  model_atoms: list[Atom],
  chain_map: dict[str, Any],
  mapping: dict[str, str],
  rotation: np.ndarray,
  translation: np.ndarray,
) -> dict[str, Any]:
  partner = chain_map["partner_chains"][0]
  pairs = _ca_pairs(native_atoms, model_atoms, partner, mapping[partner])
  if not any(atom.label_asym_id == mapping[partner] for atom in model_atoms):
    raise ScoringError("missing_partner", f"Model has no atoms for B chain {mapping[partner]}")
  if len(pairs) < 3:
    raise ScoringError("insufficient_partner_atoms", f"Only {len(pairs)} common partner CA atoms")
  native = np.array([pair[0] for pair in pairs])
  model = np.array([pair[1] for pair in pairs]) @ rotation + translation
  rmsd = float(np.sqrt(np.mean(np.sum((model - native) ** 2, axis=1))))
  return {
      "partner_ca_atoms": len(pairs),
      "partner_ca_rmsd_receptor_aligned_no_partner_realignment_angstrom": rmsd,
  }


def _ligand_atoms(atoms: list[Atom], chain: str) -> dict[str, Atom]:
  selected = [atom for atom in atoms if atom.label_asym_id == chain and atom.element not in {"H", "D", "T"}]
  if not selected:
    raise ScoringError("missing_partner", f"No ligand heavy atoms for chain {chain}")
  by_name: dict[str, Atom] = {}
  for atom in selected:
    if atom.atom_id in by_name:
      raise ScoringError("ambiguous_ligand_atoms", f"Duplicate atom name {atom.atom_id} in chain {chain}")
    by_name[atom.atom_id] = atom
  return by_name


def _ccd_graph(path: Path, expected_id: str) -> tuple[Any, str]:
  try:
    from rdkit import Chem
    from rdkit.Chem import rdchem
  except ImportError as error:
    raise ScoringError("dependency_missing", "RDKit is required for CCD graph scoring") from error
  block = first_block(path)
  ids = block.get("_chem_comp.id", [])
  if ids and ids[0] != expected_id:
    raise ScoringError("chemistry_mismatch", f"CCD ID {ids[0]} does not match ligand {expected_id}")
  rows = loop_rows(block, "_chem_comp_atom.")
  mol = rdchem.RWMol()
  indices = {}
  ideal_coordinates = {}
  for row in rows:
    atom = rdchem.Atom(row["type_symbol"].upper())
    atom.SetFormalCharge(int(row["charge"]) if row.get("charge", "?").lstrip("-").isdigit() else 0)
    atom.SetProp("atom_name", row["atom_id"])
    indices[row["atom_id"]] = mol.AddAtom(atom)
    coordinate_keys = ("pdbx_model_cartn_x", "pdbx_model_cartn_y", "pdbx_model_cartn_z")
    if all(row.get(key, ".") not in {".", "?"} for key in coordinate_keys):
      ideal_coordinates[row["atom_id"]] = [float(row[key]) for key in coordinate_keys]
  aromatic_atoms = set()
  for row in loop_rows(block, "_chem_comp_bond."):
    if row["atom_id"] not in indices or row["atom_id_2"] not in indices:
      continue
    aromatic = row.get("pdbx_aromatic_flag", "N").upper() == "Y"
    order = row.get("value_order", "SING").upper()
    bond_type = rdchem.BondType.AROMATIC if aromatic else {"SING": rdchem.BondType.SINGLE, "DOUB": rdchem.BondType.DOUBLE, "TRIP": rdchem.BondType.TRIPLE}.get(order, rdchem.BondType.UNSPECIFIED)
    bond_index = mol.AddBond(indices[row["atom_id"]], indices[row["atom_id_2"]], bond_type)
    mol.GetBondWithIdx(bond_index - 1).SetIsAromatic(aromatic)
    if aromatic:
      aromatic_atoms.update((indices[row["atom_id"]], indices[row["atom_id_2"]]))
  for index in aromatic_atoms:
    mol.GetAtomWithIdx(index).SetIsAromatic(True)
  mol.UpdatePropertyCache(strict=False)
  Chem.SanitizeMol(mol)
  stereo_atoms = {row["atom_id"] for row in rows if row.get("pdbx_stereo_config", "?") not in {"?", ".", "N"}}
  if ideal_coordinates:
    conformer = rdchem.Conformer(mol.GetNumAtoms())
    for atom_name, coordinates in ideal_coordinates.items():
      conformer.SetAtomPosition(indices[atom_name], coordinates)
    mol.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
  elif stereo_atoms:
    raise ScoringError("chemistry_mismatch", f"Stereochemical CCD {expected_id} lacks ideal coordinates for stereo assignment")
  heavy_mol = Chem.RemoveHs(mol)
  return heavy_mol, Chem.MolToSmiles(heavy_mol, isomericSmiles=True)


def _ligand_partner_metrics(
  native_atoms: list[Atom],
  model_atoms: list[Atom],
  chain_map: dict[str, Any],
  mapping: dict[str, str],
  rotation: np.ndarray,
  translation: np.ndarray,
  ccd_path: Path,
  model_ccd_path: Path | None,
  max_matches: int,
) -> dict[str, Any]:
  native_chain = chain_map["partner_chains"][0]
  model_chain = mapping[native_chain]
  native_by_name = _ligand_atoms(native_atoms, native_chain)
  model_by_name = _ligand_atoms(model_atoms, model_chain)
  native_components = {atom.comp_id for atom in native_by_name.values()}
  model_components = {atom.comp_id for atom in model_by_name.values()}
  if len(native_components) != 1 or len(model_components) != 1:
    raise ScoringError("unsupported_ligand_instances", "Each selected B chain must contain one CCD component")
  native_graph, native_smiles = _ccd_graph(ccd_path, next(iter(native_components)))
  model_graph, model_smiles = _ccd_graph(model_ccd_path or ccd_path, next(iter(model_components)))
  if native_smiles != model_smiles:
    raise ScoringError("chemistry_mismatch", "Reference and model ligands have different canonical chemistry")
  matches = native_graph.GetSubstructMatches(
      model_graph, uniquify=False, useChirality=True, maxMatches=max_matches
  )
  if not matches:
    raise ScoringError("chemistry_mismatch", "No CCD-graph atom mapping")
  native_names = {index: atom.GetProp("atom_name") for index, atom in enumerate(native_graph.GetAtoms())}
  model_names = {index: atom.GetProp("atom_name") for index, atom in enumerate(model_graph.GetAtoms())}
  best = None
  considered = 0
  for match in matches:
    pairs = []
    complete = True
    for native_index, model_index in enumerate(match):
      native_name = native_names[native_index]
      model_name = model_names[model_index]
      if native_name not in native_by_name or model_name not in model_by_name:
        if native_name in native_by_name or model_name in model_by_name:
          complete = False
          break
        continue
      native = np.array(native_by_name[native_name].xyz)
      model = np.array(model_by_name[model_name].xyz) @ rotation + translation
      pairs.append((native_name, model_name, native, model))
    if not complete:
      continue
    if len({pair[0] for pair in pairs}) != len(native_by_name) or len({pair[1] for pair in pairs}) != len(model_by_name):
      continue
    native = np.array([pair[2] for pair in pairs])
    model = np.array([pair[3] for pair in pairs])
    rmsd = float(np.sqrt(np.mean(np.sum((model - native) ** 2, axis=1))))
    considered += 1
    candidate = (rmsd, [pair[:2] for pair in pairs])
    if best is None or candidate < best:
      best = candidate
  if best is None:
    raise ScoringError("incomplete_ligand_atoms", "No graph mapping covers every observed heavy atom")
  return {
      "heavy_atoms": len(best[1]),
      "heavy_atom_symmetry_corrected_rmsd_receptor_aligned_angstrom": best[0],
      "atom_mapping": dict(best[1]),
      "atom_mapping_basis": "CCD_chemical_graph_including_stereochemistry",
      "graph_automorphisms_found": len(matches),
      "complete_atom_mappings_considered": considered,
      "automorphism_search_truncated": len(matches) >= max_matches,
      "top1_success_rmsd_le_2_angstrom": best[0] <= 2.0,
      "canonical_isomeric_smiles": native_smiles,
  }


def _probe_dockq(executable: str, expected_version: str) -> dict[str, Any]:
  resolved = shutil.which(executable)
  if resolved is None:
    raise ScoringError("dependency_missing", f"DockQ executable not found: {executable}")
  try:
    version = subprocess.run([resolved, "--version"], text=True, capture_output=True, timeout=30, check=False)
    help_result = subprocess.run([resolved, "--help"], text=True, capture_output=True, timeout=30, check=False)
  except (OSError, subprocess.TimeoutExpired) as error:
    raise ScoringError("dependency_error", f"DockQ probe failed: {error}") from error
  version_text = (version.stdout + version.stderr).strip()
  help_text = help_result.stdout + help_result.stderr
  if not re.fullmatch(r"\d+\.\d+\.\d+(?:[0-9A-Za-z.]+)?", expected_version):
    raise ScoringError("dependency_version_not_pinned", f"DockQ requires an exact full version, got {expected_version!r}")
  actual_versions = re.findall(r"\b\d+\.\d+\.\d+(?:[0-9A-Za-z.]+)?\b", version_text)
  version_method = "cli_version_output"
  if not actual_versions:
    python = Path(resolved).parent / "python"
    try:
      metadata_version = subprocess.run(
          [str(python), "-c", "from importlib.metadata import version; print(version('DockQ'))"],
          text=True, capture_output=True, timeout=30, check=False,
      )
    except (OSError, subprocess.TimeoutExpired) as error:
      raise ScoringError("dependency_error", f"DockQ metadata version probe failed: {error}") from error
    version_text = (metadata_version.stdout + metadata_version.stderr).strip()
    actual_versions = re.findall(r"\b\d+\.\d+\.\d+(?:[0-9A-Za-z.]+)?\b", version_text)
    version_method = "importlib.metadata"
  if expected_version not in actual_versions:
    raise ScoringError("dependency_version_mismatch", f"Expected DockQ {expected_version}, got: {version_text!r}")
  if help_result.returncode or "--json" not in help_text:
    raise ScoringError("dependency_incompatible", "DockQ --help does not document --json")
  small = re.search(r"--small[-_]molecule", help_text)
  return {
      "executable": resolved,
      "version": expected_version,
      "version_output": version_text,
      "version_probe": version_method,
      "help_sha256": hashlib.sha256(help_text.encode()).hexdigest(),
      "small_molecule_flag": small.group(0) if small else None,
  }


def _write_dockq_cif(path: Path, atoms: list[Atom], chains: set[str], mapping: dict[str, str] | None) -> None:
  lines = [f"data_{path.stem}", "loop_", "_atom_site.id", "_atom_site.group_PDB", "_atom_site.label_atom_id", "_atom_site.label_alt_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id", "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.occupancy", "_atom_site.B_iso_or_equiv", "_atom_site.type_symbol", "_atom_site.pdbx_PDB_model_num", "_atom_site.auth_atom_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id"]
  for serial, atom in enumerate(atoms, 1):
    native_chain = atom.label_asym_id
    if mapping is not None:
      native_to_model = {native: model for native, model in mapping.items()}
      if native_chain not in native_to_model.values():
        continue
      native_chain = next(native for native, model in mapping.items() if model == atom.label_asym_id)
      display_chain = native_chain
    else:
      display_chain = native_chain
      if display_chain not in chains:
        continue
    standard_amino_acids = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}
    label_seq_id = atom.label_seq_id if atom.label_seq_id.isdigit() else atom.auth_seq_id
    values = [str(serial), "ATOM" if atom.comp_id in standard_amino_acids else "HETATM", atom.atom_id, "?", atom.comp_id, display_chain, "?", label_seq_id, atom.insertion_code, f"{atom.xyz[0]:.3f}", f"{atom.xyz[1]:.3f}", f"{atom.xyz[2]:.3f}", "1.0", "0.0", atom.element, "1", atom.atom_id, display_chain, atom.auth_seq_id]
    lines.append(" ".join(values))
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _find_metrics(value: Any) -> dict[str, Any]:
  leaves = []
  def visit(item):
    if isinstance(item, dict):
      normalized = {str(key).lower(): number for key, number in item.items() if isinstance(number, (int, float)) and not isinstance(number, bool)}
      if normalized.keys() & {"dockq", "fnat", "irmsd", "lrmsd"}:
        leaves.append(normalized)
      for child in item.values():
        visit(child)
    elif isinstance(item, list):
      for child in item:
        visit(child)
  visit(value)
  if not leaves:
    raise ScoringError("dependency_output_error", "DockQ JSON contains no DockQ/Fnat/iRMSD/LRMSD metrics")
  richest = [leaf for leaf in leaves if len(leaf) == max(len(candidate) for candidate in leaves)]
  if len(richest) != 1:
    raise ScoringError("dependency_output_error", f"Ambiguous DockQ metrics: {leaves}")
  return richest[0]


def _decode_json_output(text: str) -> Any:
  decoder = json.JSONDecoder()
  for match in re.finditer(r"[{\[]", text):
    try:
      value, _ = decoder.raw_decode(text[match.start():])
      return value
    except json.JSONDecodeError:
      continue
  raise ScoringError("dependency_output_error", f"DockQ emitted no JSON: {text[:500]!r}")


def _dockq_pair(
  probe: dict[str, Any],
  native_atoms: list[Atom],
  model_atoms: list[Atom],
  native_chains: set[str],
  mapping: dict[str, str],
  small_molecule: bool,
) -> dict[str, Any]:
  if small_molecule and not probe["small_molecule_flag"]:
    raise ScoringError("dependency_incompatible", "DockQ help lacks a small-molecule switch")
  directory = Path(tempfile.mkdtemp(prefix="af3-assembly-dockq-"))
  native_path = directory / "native.cif"
  model_path = directory / "model.cif"
  json_path = directory / "dockq.json"
  _write_dockq_cif(native_path, native_atoms, native_chains, None)
  _write_dockq_cif(model_path, model_atoms, native_chains, mapping)
  command = [probe["executable"], str(model_path), str(native_path), "--json", str(json_path)]
  if small_molecule:
    command.append(probe["small_molecule_flag"])
  try:
    result = subprocess.run(command, text=True, capture_output=True, timeout=120, check=False)
  except (OSError, subprocess.TimeoutExpired) as error:
    raise ScoringError("dependency_error", f"DockQ execution failed: {error}") from error
  if result.returncode:
    raise ScoringError("dependency_error", f"DockQ exited {result.returncode}: {result.stderr[:1000]}")
  output_text = json_path.read_text(encoding="utf-8") if json_path.exists() else result.stdout + "\n" + result.stderr
  metrics = _find_metrics(_decode_json_output(output_text))
  if small_molecule:
    if "lrmsd" not in metrics:
      raise ScoringError("dependency_output_error", "Small-molecule DockQ output lacks LRMSD")
    return {
        "dockq_scalar": None,
        "lrmsd_angstrom": float(metrics["lrmsd"]),
        "alignment_method": "DockQ receptor-interface alignment without ligand realignment; graph-isomorphism corrected",
        "small_molecule_flag": probe["small_molecule_flag"],
        "dockq_work_dir": str(directory),
    }
  missing = {"dockq", "fnat", "irmsd"} - metrics.keys()
  if missing:
    raise ScoringError("dependency_output_error", f"Protein DockQ output lacks {sorted(missing)}")
  return {
      "dockq": float(metrics["dockq"]),
      "fnat": float(metrics["fnat"]),
      "irmsd_angstrom": float(metrics["irmsd"]),
      "fnonnat": float(metrics["fnonnat"]) if "fnonnat" in metrics else None,
      "dockq_work_dir": str(directory),
  }


def _select_global_mapping(
  native_atoms: list[Atom],
  model_atoms: list[Atom],
  chain_map: dict[str, Any],
  candidates: list[dict[str, str]],
  args: argparse.Namespace,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
  best = None
  for mapping in candidates:
    rotation, translation, alignment = _receptor_alignment(native_atoms, model_atoms, chain_map, mapping)
    if chain_map["partner_type"] == "protein":
      partner = _protein_partner_metrics(native_atoms, model_atoms, chain_map, mapping, rotation, translation)
      objective = partner["partner_ca_rmsd_receptor_aligned_no_partner_realignment_angstrom"]
    else:
      partner = _ligand_partner_metrics(
          native_atoms, model_atoms, chain_map, mapping, rotation, translation,
          args.ccd, args.model_ccd, args.max_automorphisms,
      )
      objective = partner["heavy_atom_symmetry_corrected_rmsd_receptor_aligned_angstrom"]
    candidate = (objective, canonical_json(mapping), mapping, partner, alignment, rotation, translation)
    if best is None or candidate[:2] < best[:2]:
      best = candidate
  return best[2], best[3], best[4], best[5], best[6]


def _score(args: argparse.Namespace) -> dict[str, Any]:
  chain_map = _load_chain_map(args.chain_map)
  expected_hash = chain_map.get("reference", {}).get("sha256")
  actual_hash = sha256_file(args.reference)
  if expected_hash and actual_hash != expected_hash:
    raise ScoringError("reference_hash_mismatch", "Reference SHA-256 differs from frozen chain_map.json")
  if args.self_check and sha256_file(args.model) != actual_hash:
    raise ScoringError("self_check_reference_mismatch", "--self-check requires model and reference to be byte-identical")
  native_atoms = read_atoms(args.reference)
  model_atoms = read_atoms(args.model)
  interfaces = native_interfaces(
      native_atoms, chain_map["receptor_chains"], chain_map["partner_chains"]
  )
  if not interfaces:
    raise ScoringError("no_experimental_interface", "No native B-receptor contacts <=4.5 A; cannot define true interfaces")
  candidates, mapping_audit = _candidate_chain_maps(chain_map, args.model, args.model_chain_map)
  mapping, partner_metrics, alignment, rotation, translation = _select_global_mapping(
      native_atoms, model_atoms, chain_map, candidates, args
  )
  probe = None
  external_error = None
  if args.dockq_executable:
    try:
      probe = _probe_dockq(args.dockq_executable, args.expected_dockq_version)
    except ScoringError as error:
      if not args.allow_missing_dockq:
        raise
      external_error = {"reason": error.reason, "message": str(error)}
  else:
    external_error = {"reason": "dependency_missing", "message": "No DockQ executable supplied"}
  scored_interfaces = []
  if probe is not None:
    for interface in interfaces:
      try:
        native_chains = {interface["receptor_chain"], interface["partner_chain"]}
        metrics = _dockq_pair(
            probe, native_atoms, model_atoms, native_chains, mapping,
            chain_map["partner_type"] == "ligand",
        )
        scored_interfaces.append({**interface, "kind": "B_receptor", "status": "ok", "metrics": metrics})
      except ScoringError as error:
        external_error = {"reason": error.reason, "message": str(error)}
        scored_interfaces.append({**interface, "kind": "B_receptor", "status": error.reason, "metrics": None})
  else:
    for interface in interfaces:
      scored_interfaces.append({**interface, "kind": "B_receptor", "status": external_error["reason"], "metrics": None})
  internal_interfaces = []
  if probe is not None and len(chain_map["receptor_chains"]) > 1:
    contacts = native_interfaces(native_atoms, chain_map["receptor_chains"], chain_map["receptor_chains"])
    seen = set()
    for contact in contacts:
      pair = tuple(sorted((contact["receptor_chain"], contact["partner_chain"])))
      if pair[0] == pair[1] or pair in seen:
        continue
      seen.add(pair)
      try:
        metrics = _dockq_pair(probe, native_atoms, model_atoms, set(pair), mapping, False)
        internal_interfaces.append({**contact, "kind": "receptor_internal", "status": "ok", "metrics": metrics})
      except ScoringError as error:
        internal_interfaces.append({**contact, "kind": "receptor_internal", "status": error.reason, "metrics": None})
  valid = [row for row in scored_interfaces if row["status"] == "ok"]
  mean_dockq = None
  if chain_map["partner_type"] == "protein" and valid:
    mean_dockq = float(np.mean([row["metrics"]["dockq"] for row in valid]))
  self_check = None
  if args.self_check:
    own_rmsd = (
        partner_metrics["partner_ca_rmsd_receptor_aligned_no_partner_realignment_angstrom"]
        if chain_map["partner_type"] == "protein"
        else partner_metrics["heavy_atom_symmetry_corrected_rmsd_receptor_aligned_angstrom"]
    )
    if chain_map["partner_type"] == "protein":
        external_ok = len(valid) == len(scored_interfaces) and all(abs(row["metrics"]["dockq"] - 1.0) <= 1e-6 for row in valid)
    else:
        external_ok = len(valid) == len(scored_interfaces) and all(abs(row["metrics"]["lrmsd_angstrom"]) <= 1e-6 for row in valid)
    internal_ok = all(
        row["status"] == "ok" and abs(row["metrics"]["dockq"] - 1.0) <= 1e-6
        for row in internal_interfaces
    )
    self_check = {
        "passed": own_rmsd <= 1e-6 and external_ok and internal_ok,
        "native_own_rmsd_angstrom": own_rmsd,
        "native_external_interfaces_passed": external_ok,
        "native_receptor_internal_interfaces_passed": internal_ok,
        "tolerance_angstrom_or_dockq": 1e-6,
    }
  return {
      "schema_version": 1,
      "target_id": chain_map.get("target_id"),
      "status": "ok" if probe is not None and len(valid) == len(scored_interfaces) else "partial",
      "partner_type": chain_map["partner_type"],
      "model_path": str(args.model),
      "model_sha256": sha256_file(args.model),
      "reference_sha256": actual_hash,
      "global_chain_map_native_to_model": mapping,
      "chain_map_audit": mapping_audit,
      "independent_receptor_alignment": alignment,
      "partner_metrics": partner_metrics,
      "interfaces": scored_interfaces,
      "receptor_internal_interfaces": internal_interfaces,
      "protein_interface_dockq_mean": mean_dockq,
      "coverage": {
          "native_B_receptor_interfaces": len(scored_interfaces),
          "scored_B_receptor_interfaces": len(valid),
          "receptor_chains_with_true_interface": sorted({row["receptor_chain"] for row in interfaces}),
          "non_native_chain_pairs_excluded": True,
          "receptor_internal_metrics_excluded_from_B_score": True,
      },
      "dockq": probe,
      "external_error": external_error,
      "self_check": self_check,
  }


def _ranking_samples(run_dir: Path) -> list[dict[str, Any]]:
  samples = []
  for summary in sorted(run_dir.rglob("*summary_confidences*.json")):
    stem = summary.stem
    legacy = re.search(r"_summary_confidences_(\d+)$", stem)
    current = re.search(r"_model_(\d+)_summary_confidences$", stem)
    if legacy:
      sample = int(legacy.group(1))
      prefix = stem[:legacy.start()]
      model = summary.with_name(f"{prefix}_model_{sample}.cif")
      candidates = [model]
    elif current:
      sample = int(current.group(1))
      prefix = stem[:current.start()]
      candidates = [summary.with_name(f"{prefix}_model_{sample}.cif"), summary.with_name(prefix + "_model.cif")]
    else:
      directory_sample = re.search(r"(?:sample|model)[_-](\d+)", str(summary.parent.name))
      if not directory_sample:
        raise ScoringError("ranking_schema_error", f"Cannot infer sample ID from {summary}")
      sample = int(directory_sample.group(1))
      prefix = stem.removesuffix("_summary_confidences")
      candidates = [summary.with_name(prefix + ".cif"), summary.with_name(prefix + "_model.cif")]
    model = next((path for path in candidates if path.exists()), None)
    if model is None:
      raise ScoringError("missing_model_file", f"No model CIF for ranking summary {summary}")
    value = json.loads(summary.read_text(encoding="utf-8"))
    score = value.get("ranking_score")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not np.isfinite(score):
      raise ScoringError("ranking_schema_error", f"Invalid ranking_score in {summary}")
    samples.append({"sample_id": sample, "ranking_score": float(score), "ranking_path": summary, "model_path": model})
  if not samples:
    raise ScoringError("ranking_schema_error", f"No AF3 summary_confidences JSON files under {run_dir}")
  return sorted(samples, key=lambda row: (-row["ranking_score"], row["sample_id"]))


def _safe_score(args: argparse.Namespace, model_path: Path, sample_id: int) -> dict[str, Any]:
  chain_map = _load_chain_map(args.chain_map)
  try:
    result = _score(args)
    result["sample_id"] = sample_id
    return result
  except ScoringError as error:
    return {
        "schema_version": 1,
        "target_id": chain_map.get("target_id"),
        "sample_id": sample_id,
        "status": error.reason,
        "model_path": str(model_path),
        "interfaces": [],
        "protein_interface_dockq_mean": None,
        "partner_metrics": None,
        "error": str(error),
    }


def _score_run(args: argparse.Namespace) -> dict[str, Any]:
  ranked = _ranking_samples(args.run_dir)
  partner_type = _load_chain_map(args.chain_map)["partner_type"]
  selected = ranked[0]
  all_samples = []
  for sample in ranked:
    sample_args = argparse.Namespace(**{**vars(args), "model": sample["model_path"], "self_check": False})
    result = _safe_score(sample_args, sample["model_path"], sample["sample_id"])
    result["ranking_score"] = sample["ranking_score"]
    result["ranking_path"] = str(sample["ranking_path"])
    all_samples.append(result)
  top1 = next(row for row in all_samples if row["sample_id"] == selected["sample_id"])
  oracle = None
  valid = [row for row in all_samples if row["status"] == "ok"]
  if valid:
    if partner_type == "protein":
        oracle = max(valid, key=lambda row: (row["protein_interface_dockq_mean"], -row["sample_id"]))
        oracle_metric = {"protein_interface_dockq_mean": oracle["protein_interface_dockq_mean"]}
    else:
        oracle = min(valid, key=lambda row: (row["interfaces"][0]["metrics"]["lrmsd_angstrom"], row["sample_id"]))
        oracle_metric = {"lrmsd_angstrom": oracle["interfaces"][0]["metrics"]["lrmsd_angstrom"]}
    oracle = {"sample_id": oracle["sample_id"], "metric": oracle_metric, "diagnostic_only": True}
  return {
      "schema_version": 1,
      "target_id": top1.get("target_id"),
      "status": top1["status"],
      "selection": {
          "rule": "maximum_AF3_ranking_score_then_minimum_sample_id",
          "selected_sample_id": selected["sample_id"],
          "selected_ranking_score": selected["ranking_score"],
          "selection_frozen_before_experimental_scoring": True,
          "top1_path": str(selected["model_path"]),
      },
      "top1": top1,
      "all_samples": all_samples,
      "oracle_diagnostic": oracle,
  }


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reference", type=Path, required=True)
  parser.add_argument("--chain-map", type=Path, required=True)
  parser.add_argument("--model", type=Path)
  parser.add_argument("--model-chain-map", type=Path)
  parser.add_argument("--partner-type", choices=("protein", "ligand"))
  parser.add_argument("--ccd", type=Path)
  parser.add_argument("--model-ccd", type=Path)
  parser.add_argument("--dockq-executable")
  parser.add_argument("--expected-dockq-version")
  parser.add_argument("--allow-missing-dockq", action="store_true")
  parser.add_argument("--max-automorphisms", type=int, default=10000)
  parser.add_argument("--self-check", action="store_true")
  parser.add_argument("--run-dir", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  chain_map = _load_chain_map(args.chain_map)
  if args.partner_type and args.partner_type != chain_map["partner_type"]:
    parser.error("--partner-type differs from chain_map.json")
  if chain_map["partner_type"] == "ligand" and args.ccd is None:
    parser.error("--ccd is required for ligand scoring")
  if args.run_dir is not None:
    if args.model is not None or args.self_check:
      parser.error("--run-dir cannot be combined with --model or --self-check")
  elif args.model is None:
    parser.error("--model is required without --run-dir")
  return args


def main() -> int:
  args = _parse_args()
  try:
    result = _score_run(args) if args.run_dir is not None else _safe_score(args, args.model, 0)
    write_json_if_changed(args.output, result)
    print(canonical_json(result))
    if args.self_check and not result.get("self_check", {}).get("passed", False):
      return 1
    return 0 if result.get("status") == "ok" else 3
  except (OSError, ValueError, KeyError, ScoringError) as error:
    failure = {
        "schema_version": 1,
        "status": getattr(error, "reason", type(error).__name__),
        "error": str(error),
        "metrics": None,
    }
    print(canonical_json(failure), file=sys.stderr)
    return 2


if __name__ == "__main__":
  raise SystemExit(main())
