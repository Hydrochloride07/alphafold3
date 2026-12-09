#!/usr/bin/env python3
"""Prepare and freeze documented, non-viral AF3 assembly references."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from af3_assembly_dataset_lib import (
    Atom,
    category_rows,
    canonical_json,
    chain_entities,
    entity_sequences,
    first_block,
    loop_rows,
    native_interfaces,
    read_atoms,
    residue_key,
    sha256_bytes,
    sha256_file,
    write_json_if_changed,
)


SCHEMA_VERSION = 1
STANDARD_AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

# Only the runbook's non-viral candidates are eligible for source checks.
NONVIRAL_CANDIDATES = {
    "cdk4_cyclin_d1": ("protein", ("6P8E", "6P8H")),
    "yeast_tubulin_stu2": ("protein", ("4FFB", "4U3J")),
    "hsp90_gr_fkbp": ("protein", ("8FFV", "8FFW")),
    "fc": ("protein", ("5VU0", "9OUV", "4W4O")),
    "hyhel5": ("protein", ("1YQV", "2IFF", "1BQL")),
    "cdk2_cyclin_a": ("protein_or_ligand", ("1JSU", "1FVV", "1H1R", "1H1S", "1VYW", "9ET2")),
    "glun": ("ligand", ("3QEL", "3QEM", "5EWL", "5EWM", "6E7U", "5B3J", "5TPZ")),
    "ttr": ("ligand", ("3TCT", "3D2T", "3KGU", "8PM9", "9WPB")),
    "idh1_bovine_tubulin": ("ligand", ("8T7N", "8T7O", "4O2A", "4O2B")),
    "ecoli_rnapolymerase": ("reference", ("6C9Y", "8HKC")),
}


def _utc_now() -> str:
  return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_lines(path: Path) -> list[dict[str, Any]]:
  if not path.exists():
    return []
  records = []
  for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if line.strip():
      item = json.loads(line)
      if not isinstance(item, dict):
        raise ValueError(f"Non-object JSONL row at {path}:{number}")
      records.append(item)
  return records


def _write_new_or_identical(path: Path, content: bytes) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists():
    if path.read_bytes() != content:
      raise FileExistsError(f"Refusing to overwrite different existing file: {path}")
    return
  with path.open("xb") as handle:
    handle.write(content)
    handle.flush()
    os.fsync(handle.fileno())


def _update_jsonl(path: Path, record: dict[str, Any], key: str) -> None:
  records = _json_lines(path)
  replacement = []
  inserted = False
  for existing in records:
    if existing.get(key) != record[key]:
      replacement.append(existing)
    elif inserted:
      raise ValueError(f"Duplicate {key} in {path}: {record[key]}")
    else:
      replacement.append(record)
      inserted = True
  if not inserted:
    replacement.append(record)
  replacement.sort(key=lambda item: str(item.get(key, "")))
  content = "".join(canonical_json(item) + "\n" for item in replacement).encode()
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists() and path.read_bytes() == content:
    return
  temporary = path.with_name(f".{path.name}.part-{uuid.uuid4().hex}")
  with temporary.open("xb") as handle:
    handle.write(content)
    handle.flush()
    os.fsync(handle.fileno())
  os.replace(temporary, path)


def _immutable_jsonl_update(path: Path, record: dict[str, Any], key: str) -> None:
  for existing in _json_lines(path):
    if existing.get(key) == record[key] and canonical_json(existing) != canonical_json(record):
      raise ValueError(f"Conflicting immutable {key} in {path}: {record[key]}")
  _update_jsonl(path, record, key)


def _replace_derived_json(path: Path, value: dict[str, Any]) -> str | None:
  staged = None
  if path.exists():
    content = (canonical_json(value) + "\n").encode()
    if path.read_bytes() == content:
      return None
    staged = path.with_name(f".{path.name}.superseded.{uuid.uuid4().hex}")
    os.replace(path, staged)
  write_json_if_changed(path, value)
  return str(staged) if staged is not None else None


def _download(url: str, destination: Path, retries: int, timeout: int, offline: bool = False) -> dict[str, Any]:
  destination.parent.mkdir(parents=True, exist_ok=True)
  sidecar = destination.with_name(destination.name + ".source.json")
  if destination.exists():
    if not sidecar.exists():
      raise FileExistsError(f"Existing raw asset lacks source sidecar: {destination}")
    source = json.loads(sidecar.read_text(encoding="utf-8"))
    if source.get("url") != url:
      raise ValueError(f"Source URL changed for {destination}")
    actual = sha256_file(destination)
    if actual != source["sha256"]:
      raise ValueError(f"SHA-256 mismatch for {destination}: {actual}")
    return source
  if sidecar.exists():
    raise FileExistsError(f"Source sidecar exists without raw asset: {sidecar}")
  if offline:
    raise RuntimeError(f"Offline snapshot is missing {destination}; no network connection was opened")
  errors = []
  for attempt in range(retries + 1):
    try:
      request = urllib.request.Request(url, headers={"User-Agent": "benign-af3-assembly-dataset/1"})
      with urllib.request.urlopen(request, timeout=timeout) as response:
        content = response.read()
        final_url = response.geturl()
        headers = {
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
        }
      if not content:
        raise ValueError("Empty download")
      with destination.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
      destination.chmod(0o444)
      source = {
          "url": url,
          "resolved_url": final_url,
          "retrieved_utc": _utc_now(),
          "response_headers": headers,
          "sha256": sha256_bytes(content),
          "bytes": len(content),
      }
      write_json_if_changed(sidecar, source)
      return source
    except (OSError, ValueError, urllib.error.URLError) as error:
      errors.append(f"{type(error).__name__}: {error}")
      if attempt < retries:
        continue
  raise RuntimeError("; ".join(errors))


def _assembly_chain_record(
  chain: str,
  atoms: list[Atom],
  entities: dict[str, dict[str, str]],
  chain_map: dict[str, str],
  polymer: bool = True,
) -> dict[str, Any]:
  chain_atoms = [atom for atom in atoms if atom.label_asym_id == chain]
  if not chain_atoms:
    raise ValueError(f"Assembly chain {chain} has no coordinates")
  residues: dict[tuple[str, str, str, str, str], list[Atom]] = {}
  for atom in chain_atoms:
    residues.setdefault(residue_key(atom), []).append(atom)
  entity_id = chain_map[chain]
  if entity_id not in entities and polymer:
    raise ValueError(f"Chain {chain} lacks entity_poly sequence")
  sequence = entities[entity_id]["sequence"] if entity_id in entities else ""

  def residue_sort_key(key: tuple[str, str, str, str, str]) -> tuple[int, int, str]:
    numeric = int(key[1]) if key[1].isdigit() else 10**9
    auth_numeric = int(key[2]) if key[2].lstrip("-").isdigit() else 10**9
    return numeric, auth_numeric, key[4]

  ordered = sorted(residues, key=residue_sort_key)
  observed = [
      {
          "label_seq_id": key[1],
          "auth_seq_id": key[2],
          "insertion_code": key[3],
          "comp_id": key[4],
      }
      for key in ordered
  ]
  modifications = [row for row in observed if row["comp_id"] not in STANDARD_AMINO_ACIDS]
  label_ids = [int(key[1]) for key in ordered if key[1].isdigit()]
  missing = sorted(set(range(min(label_ids), max(label_ids) + 1)) - set(label_ids)) if label_ids else []
  auth_ids = [int(key[2]) for key in ordered if key[2].lstrip("-").isdigit()]
  return {
      "label_asym_id": chain,
      "auth_asym_id_values": sorted({atom.auth_asym_id for atom in chain_atoms}),
      "entity_id": entity_id,
      "sequence": sequence,
      "observed_residues": observed,
      "modifications": modifications,
      "coverage": {
          "entity_residues": len(sequence),
          "observed_residues": len(observed),
          "label_seq_range": [min(label_ids), max(label_ids)] if label_ids else None,
          "auth_seq_range": [min(auth_ids), max(auth_ids)] if auth_ids else None,
          "missing_internal_label_seq_ids": missing,
      },
  }


def _background_components(atoms: list[Atom], excluded_chains: set[str]) -> list[dict[str, Any]]:
  grouped: dict[tuple[str, str], list[Atom]] = {}
  for atom in atoms:
    if atom.label_asym_id not in excluded_chains:
      grouped.setdefault((atom.label_asym_id, atom.comp_id), []).append(atom)
  return [
      {
          "label_asym_id": chain,
          "comp_id": comp,
          "instance_key": sorted({(atom.auth_asym_id, atom.auth_seq_id) for atom in group}),
          "atom_count": len(group),
      }
      for (chain, comp), group in sorted(grouped.items())
  ]


def _fixed_background_components(components: list[dict[str, Any]], policy: str) -> list[dict[str, Any]]:
  if policy == "record_and_exclude":
    return []
  return [row for row in components if row["comp_id"] != "HOH"]


def _ligand_identity(ccd_id: str, ccd_path: Path) -> dict[str, Any]:
  block = first_block(ccd_path)
  atoms = [
      {
          "atom_id": row["atom_id"],
          "element": row.get("type_symbol", "?"),
          "charge": row.get("charge", "?"),
          "leaving": row.get("pdbx_leaving_atom_flag", "?"),
      }
      for row in loop_rows(block, "_chem_comp_atom.")
  ]
  bonds = [
      {
          "begin": row["atom_id"],
          "end": row["atom_id_2"],
          "order": row.get("value_order", "?"),
          "aromatic": row.get("pdbx_aromatic_flag", "?"),
          "stereo": row.get("pdbx_stereo_config", "?"),
      }
      for row in loop_rows(block, "_chem_comp_bond.")
  ]
  atoms.sort(key=lambda row: row["atom_id"])
  bonds.sort(key=lambda row: canonical_json(row))
  descriptor = {"ccd_id": ccd_id, "atoms": atoms, "bonds": bonds}
  identity = hashlib.sha256(canonical_json(descriptor).encode()).hexdigest()
  return {"identity_sha256": identity, "ccd_graph": descriptor}


def _download_sources(args: argparse.Namespace, pdb_id: str) -> tuple[Path, dict[str, Any]]:
  raw_dir = args.data_root / "raw" / "pdb" / pdb_id
  raw_dir.mkdir(parents=True, exist_ok=True)
  specs = {
      "entry.json": f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}",
      f"assembly-{args.assembly_id}.json": f"https://data.rcsb.org/rest/v1/core/assembly/{pdb_id}/{args.assembly_id}",
      "entry.cif": f"https://files.rcsb.org/download/{pdb_id}.cif",
      f"assembly-{args.assembly_id}.cif": f"https://files.rcsb.org/download/{pdb_id}-assembly{args.assembly_id}.cif",
      "entry.fasta": f"https://www.rcsb.org/fasta/entry/{pdb_id}/display",
      "validation.xml.gz": f"https://files.wwpdb.org/pub/pdb/validation_reports/{pdb_id[1:3].lower()}/{pdb_id.lower()}/{pdb_id.lower()}_validation.xml.gz",
  }
  sources = {}
  for filename, url in specs.items():
    sources[filename] = _download(url, raw_dir / filename, args.retries, args.timeout, args.offline)
  if args.ccd_id:
    ccd_id = args.ccd_id.upper()
    ccd_path = args.data_root / "raw" / "ccd" / f"{ccd_id}.cif"
    ccd_path.parent.mkdir(parents=True, exist_ok=True)
    sources[f"ccd/{ccd_id}.cif"] = _download(
        f"https://files.rcsb.org/ligands/download/{ccd_id}.cif", ccd_path, args.retries, args.timeout, args.offline
    )
  return raw_dir, sources


def _validate_assembly(args: argparse.Namespace, raw_dir: Path, pdb_id: str) -> None:
  entry = json.loads((raw_dir / "entry.json").read_text(encoding="utf-8"))
  metadata = json.loads((raw_dir / f"assembly-{args.assembly_id}.json").read_text(encoding="utf-8"))
  assembly_ids = entry.get("rcsb_entry_container_identifiers", {}).get("assembly_ids", [])
  if assembly_ids and str(args.assembly_id) not in assembly_ids:
    raise ValueError(f"Assembly {args.assembly_id} absent from entry metadata: {assembly_ids}")
  metadata_id = str(metadata.get("rcsb_id", "")).upper()
  if metadata_id not in {"", f"{pdb_id}-{args.assembly_id}"}:
    raise ValueError(f"Unexpected assembly metadata identity: {metadata_id}")
  block = first_block(raw_dir / "entry.cif")
  assembly_rows = category_rows(block, "_pdbx_struct_assembly.")
  if assembly_rows and not any(row.get("id") == str(args.assembly_id) for row in assembly_rows):
    raise ValueError("Assembly mmCIF does not contain the requested assembly ID")
  release = entry.get("rcsb_accession_info", {}).get("initial_release_date")
  if not release:
    raise ValueError("RCSB metadata lacks initial release date")
  return entry


def _build_records(
  args: argparse.Namespace,
  raw_dir: Path,
  sources: dict[str, Any],
  entry: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
  pdb_id = args.pdb_id.upper()
  assembly_path = raw_dir / f"assembly-{args.assembly_id}.cif"
  block = first_block(assembly_path)
  atoms = read_atoms(assembly_path)
  entities = entity_sequences(block)
  chain_map = chain_entities(block)
  receptor_chains = [item.strip() for item in args.receptor_chains.split(",") if item.strip()]
  if len(receptor_chains) != len(set(receptor_chains)) or not receptor_chains:
    raise ValueError("Receptor chains must be nonempty and unique")
  if args.partner_chain in receptor_chains:
    raise ValueError("Partner chain cannot also be a receptor chain")
  chains = receptor_chains + [args.partner_chain]
  chain_records = [
      _assembly_chain_record(
          chain, atoms, entities, chain_map,
          polymer=args.partner_type == "protein" or chain != args.partner_chain,
      )
      for chain in chains
    ]
  interfaces = native_interfaces(atoms, receptor_chains, [args.partner_chain])
  partner_record = chain_records[-1]
  if args.partner_type == "protein":
    partner_identity = {
        "sequence": partner_record["sequence"],
        "modifications": partner_record["modifications"],
    }
    partner_id = "protein_" + hashlib.sha256(canonical_json(partner_identity).encode()).hexdigest()[:24]
  else:
    if not args.ccd_id:
      raise ValueError("--ccd-id is required for ligand partners")
    ligand_identity = _ligand_identity(args.ccd_id.upper(), args.data_root / "raw" / "ccd" / f"{args.ccd_id.upper()}.cif")
    partner_identity = ligand_identity
    partner_id = "ligand_" + ligand_identity["identity_sha256"][:24]
  receptor_descriptor = [
      {
          "role": f"A{index}",
          "label_asym_id": record["label_asym_id"],
          "sequence": record["sequence"],
          "modifications": record["modifications"],
          "cropping": [1, len(record["sequence"])],
          "copy_count": 1,
      }
      for index, record in enumerate(chain_records[:-1], 1)
  ]
  observed_background = _background_components(atoms, set(chains))
  background = _fixed_background_components(observed_background, args.background_policy)
  group_material = {
      "receptor": receptor_descriptor,
      "ordered_receptor_chains": receptor_chains,
      "fixed_background": background,
  }
  group_hash = hashlib.sha256(canonical_json(group_material).encode()).hexdigest()[:20]
  assembly_group_id = "af3a_" + group_hash
  target_id = args.target_id or f"{args.candidate_id}_{pdb_id.lower()}_a{args.assembly_id}"
  entry_block = first_block(raw_dir / "entry.cif")
  operation_rows = category_rows(entry_block, "_pdbx_struct_oper_list.")
  generation_rows = category_rows(entry_block, "_pdbx_struct_assembly_gen.")
  resolution = entry_block.get("_refine.ls_d_res_high") or entry_block.get("_reflns.d_resolution_high")
  resolution_value = float(resolution[0]) if resolution else None
  chain_map_record = {
      "schema_version": SCHEMA_VERSION,
      "target_id": target_id,
      "candidate_id": args.candidate_id,
      "pdb_id": pdb_id,
      "assembly_id": args.assembly_id,
      "assembly_group_id": assembly_group_id,
      "partner_id": partner_id,
      "partner_type": args.partner_type,
      "receptor_chains": receptor_chains,
      "partner_chains": [args.partner_chain],
      "roles": {
          "receptor": [{"chain_id": record["label_asym_id"], "role": f"A{index}"} for index, record in enumerate(chain_records[:-1], 1)],
          "partner": {"chain_id": args.partner_chain, "identity": "B"},
      },
      "chains": chain_records,
      "native_interfaces": interfaces,
      "interface_status": "present" if interfaces else "missing_in_experimental_coordinates",
      "cross_chain_pocket": any(item["cross_chain_pocket"] for item in interfaces),
      "assembly": {
          "id": args.assembly_id,
          "operations": operation_rows,
          "generation": generation_rows,
          "coordinate_frame": "selected_biological_assembly_no_added_symmetry",
      },
      "reference": {"path": "experimental.cif", "sha256": sha256_file(assembly_path)},
  }
  reasons = ["actual_assembly_sequence_and_chemistry_frozen"]
  if not interfaces:
    reasons.append("experimental_interface_missing")
  if resolution_value is not None and resolution_value >= 3.0:
    reasons.append("low_resolution_flow_control")
  target_record = {
      "schema_version": SCHEMA_VERSION,
      "target_id": target_id,
      "candidate_id": args.candidate_id,
      "pdb_id": pdb_id,
      "initial_release_date": entry["rcsb_accession_info"]["initial_release_date"],
      "assembly_id": args.assembly_id,
      "assembly_group_id": assembly_group_id,
      "partner_id": partner_id,
      "partner_type": args.partner_type,
      "partner_identity": partner_identity,
      "resolution_angstrom": resolution_value,
      "chains": chain_records,
      "fixed_background_components": background,
      "observed_background_components": observed_background,
      "background_policy": args.background_policy,
      "native_interface_count": len(interfaces),
      "interface_status": chain_map_record["interface_status"],
      "cross_chain_pocket": chain_map_record["cross_chain_pocket"],
      "assets": sources,
      "eligibility_reasons": reasons,
  }
  return target_record, chain_map_record, receptor_descriptor, background


def _validate_fasta(args: argparse.Namespace, raw_dir: Path) -> None:
  sequences = set()
  current = []
  for line in (raw_dir / "entry.fasta").read_text(encoding="utf-8").splitlines():
    if line.startswith(">"):
      if current:
        sequences.add("".join(current))
        current = []
    else:
      current.append(line.strip())
  if current:
    sequences.add("".join(current))
  block = first_block(raw_dir / f"assembly-{args.assembly_id}.cif")
  expected = {row["sequence"] for row in entity_sequences(block).values()}
  missing = sorted(sequence for sequence in expected if sequence and sequence not in sequences)
  if missing:
    raise ValueError("FASTA sequences do not match assembly entity_poly records")


def _freeze_group(args: argparse.Namespace, assembly_group_id: str, receptor_descriptor: list[dict[str, Any]], background: list[dict[str, Any]]) -> str:
  targets = _json_lines(args.data_root / "manifest" / "targets.jsonl")
  group_targets = [item for item in targets if item["assembly_group_id"] == assembly_group_id]
  member_ids = sorted(item["target_id"] for item in group_targets)
  distinct_partners = {item["partner_id"] for item in group_targets}
  if len(distinct_partners) < 2:
    group_status = "singleton_reference_only"
    reasons = ["fewer_than_two_distinct_partner_entities"]
  else:
    group_status = "eligible"
    reasons = ["actual_common_receptor_assembly_and_two_distinct_partners"]
  assembly_record = {
      "schema_version": SCHEMA_VERSION,
      "assembly_group_id": assembly_group_id,
      "candidate_id": args.candidate_id,
      "status": group_status,
      "reference_target_ids": member_ids,
      "distinct_partner_ids": sorted(distinct_partners),
      "receptor": receptor_descriptor,
      "ordered_receptor_chains": [row["label_asym_id"] for row in receptor_descriptor],
      "fixed_background_components": background,
      "reasons": reasons,
      "steps_3_to_5_eligible": group_status == "eligible",
  }
  _update_jsonl(args.data_root / "manifest" / "assemblies.jsonl", assembly_record, "assembly_group_id")
  eligibility_record = {
      "schema_version": SCHEMA_VERSION,
      "candidate_id": args.candidate_id,
      "pdb_ids": list(NONVIRAL_CANDIDATES[args.candidate_id][1]),
      "declared_partner_type": NONVIRAL_CANDIDATES[args.candidate_id][0],
      "status": group_status,
      "reasons": reasons,
      "reference_target_ids": member_ids,
      "assembly_group_id": assembly_group_id,
      "review": {
          "admission_meaning": "only_listed_reference_target_ids_have_completed_actual_source_and_assembly_checks",
          "authoritative_source_check": "passed_for_listed_reference_target_ids",
          "authoritative_evidence_obtained": [
              "RCSB entry and selected biological-assembly metadata",
              "raw entry and selected biological-assembly mmCIF",
              "RCSB entry FASTA",
              "wwPDB validation XML gzip",
          ],
          "coverage_and_crop_identity": "observed_coordinate_coverage_is_separate_from_full_polymer_crop_identity",
          "background_policy": args.background_policy,
          "runbook_listing_is_not_admission_evidence": True,
      },
  }
  _update_jsonl(args.data_root / "manifest" / "eligibility.jsonl", eligibility_record, "candidate_id")
  return group_status


def _prepare(args: argparse.Namespace) -> dict[str, Any]:
  pdb_id = args.pdb_id.upper()
  if pdb_id not in NONVIRAL_CANDIDATES[args.candidate_id][1]:
    raise ValueError(f"{pdb_id} is not documented for {args.candidate_id}")
  try:
    raw_dir, sources = _download_sources(args, pdb_id)
    entry = _validate_assembly(args, raw_dir, pdb_id)
    _validate_fasta(args, raw_dir)
  except (OSError, RuntimeError, ValueError, KeyError) as error:
    eligibility_path = args.data_root / "manifest" / "eligibility.jsonl"
    previous = next((row for row in _json_lines(eligibility_path) if row.get("candidate_id") == args.candidate_id), {})
    record = {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": args.candidate_id,
        "pdb_ids": list(NONVIRAL_CANDIDATES[args.candidate_id][1]),
        "status": "blocked",
        "reasons": ["source_download_or_verification_failed"],
        "error": str(error),
        "reference_target_ids": previous.get("reference_target_ids", []),
        "assembly_group_id": previous.get("assembly_group_id"),
    }
    _update_jsonl(eligibility_path, record, "candidate_id")




    raise
  target_record, chain_map_record, receptor_descriptor, background = _build_records(args, raw_dir, sources, entry)
  target_id = target_record["target_id"]
  assembly_group_id = target_record["assembly_group_id"]
  reference_dir = args.data_root / "reference" / target_id
  reference_dir.mkdir(parents=True, exist_ok=True)
  _write_new_or_identical(reference_dir / "experimental.cif", (raw_dir / f"assembly-{args.assembly_id}.cif").read_bytes())
  refreeze = getattr(args, "refreeze_derived", False)
  superseded = _replace_derived_json(reference_dir / "chain_map.json", chain_map_record) if refreeze else None
  superseded_targets = None
  if not refreeze:
    write_json_if_changed(reference_dir / "chain_map.json", chain_map_record)
    _immutable_jsonl_update(args.data_root / "manifest" / "targets.jsonl", target_record, "target_id")
  else:
    targets_path = args.data_root / "manifest" / "targets.jsonl"
    if targets_path.exists():
      superseded_targets = targets_path.with_name(f".{targets_path.name}.superseded.{uuid.uuid4().hex}")
      _write_new_or_identical(superseded_targets, targets_path.read_bytes())
    _update_jsonl(targets_path, target_record, "target_id")
    assemblies_path = args.data_root / "manifest" / "assemblies.jsonl"
    for old_group in _json_lines(assemblies_path):
      if old_group.get("candidate_id") == args.candidate_id and old_group.get("assembly_group_id") != assembly_group_id and old_group.get("reference_target_ids") == [target_id]:
        old_group.update({"status": "superseded_derived_schema_correction", "superseded_by": assembly_group_id, "steps_3_to_5_eligible": False})
        _update_jsonl(assemblies_path, old_group, "assembly_group_id")
  group_status = _freeze_group(args, assembly_group_id, receptor_descriptor, background)
  return {"target_id": target_id, "assembly_group_id": assembly_group_id, "group_status": group_status, "superseded_chain_map": superseded, "superseded_targets": str(superseded_targets) if superseded_targets else None}


def _init(args: argparse.Namespace) -> None:
  path = args.data_root / "manifest" / "eligibility.jsonl"
  existing = {row["candidate_id"]: row for row in _json_lines(path)}
  for candidate_id, (partner_type, pdb_ids) in sorted(NONVIRAL_CANDIDATES.items()):
    status = existing.get(candidate_id, {}).get("status")
    if status not in {None, "unverified", "blocked"}:
      continue
    record = {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "pdb_ids": list(pdb_ids),
        "declared_partner_type": partner_type,
        "status": "unverified",
        "reasons": ["actual_assemblies_sequences_and_chemistry_not_yet_verified"],
        "reference_target_ids": [],
    }
    if candidate_id in existing:
      record = existing[candidate_id]
    record["review"] = {
        "admission_meaning": "candidate_only_until_RCSB_and_assembly_checks_pass",
        "runbook_listing_is_not_admission_evidence": True,
        "authoritative_source_check": "failed" if status == "blocked" else "not_run",
        "authoritative_evidence_obtained": [],
        "required_next_evidence": [
            "RCSB entry and selected biological-assembly metadata",
            "raw mmCIF and FASTA with SHA-256",
            "actual chain sequences, modifications, coverage and fixed chemistry",
            "native reference and role map",
        ],
        "admitted_target_count": len(record.get("reference_target_ids", [])),
    }
    _update_jsonl(path, record, "candidate_id")
  for filename in ("targets.jsonl", "assemblies.jsonl"):
    manifest_path = args.data_root / "manifest" / filename
    if not manifest_path.exists():
      _write_new_or_identical(manifest_path, b"")


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data-root", type=Path, required=True)
  subparsers = parser.add_subparsers(dest="command", required=True)
  init = subparsers.add_parser("init")
  init.set_defaults(function=_init)
  prepare = subparsers.add_parser("prepare")
  prepare.add_argument("--pdb-id", required=True)
  prepare.add_argument("--assembly-id", type=int, required=True)
  prepare.add_argument("--candidate-id", required=True, choices=sorted(NONVIRAL_CANDIDATES))
  prepare.add_argument("--receptor-chains", required=True)
  prepare.add_argument("--partner-chain", required=True)
  prepare.add_argument("--partner-type", required=True, choices=("protein", "ligand"))
  prepare.add_argument("--background-policy", choices=("common_nonwater", "record_and_exclude"), default="common_nonwater")
  prepare.add_argument("--refreeze-derived", action="store_true", help="Replace derived target records while preserving superseded chain maps")
  prepare.add_argument("--ccd-id")
  prepare.add_argument("--target-id")
  prepare.add_argument("--offline", action="store_true", help="Use only existing verified snapshot assets; never open a network connection when missing")
  prepare.add_argument("--retries", type=int, default=2)
  prepare.add_argument("--timeout", type=int, default=60)
  prepare.set_defaults(function=_prepare)
  return parser.parse_args()


def main() -> int:
  args = _parse_args()
  try:
    result = args.function(args)
    if result is not None:
      print(json.dumps(result, sort_keys=True))
    return 0
  except (OSError, RuntimeError, ValueError, KeyError) as error:
    print(json.dumps({"status": "error", "error_type": type(error).__name__, "message": str(error)}, sort_keys=True), file=sys.stderr)
    return 2


if __name__ == "__main__":
  raise SystemExit(main())
