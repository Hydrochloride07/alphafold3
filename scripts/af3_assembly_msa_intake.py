#!/usr/bin/env python3
"""Offline validation for frozen AlphaFold Server paired/unpaired MSA exports."""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping


INTAKE_SCHEMA = "af3.assembly_server_msa_intake/v1"
SERVER_SOURCE = "alphafold_server"
CONSTRUCTS = {"full", "a_only", "monomer"}
TEMPLATE_POLICIES = {"no_structure_templates", "server_default_templates"}


class MsaIntakeError(ValueError):
  """Raised when frozen Server MSA provenance or content is not admissible."""


def _canonical_json(value: Any) -> str:
  return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest_object(value: Any) -> str:
  return "sha256:" + hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
  hasher = hashlib.sha256()
  with path.open("rb") as handle:
    while chunk := handle.read(1024 * 1024):
      hasher.update(chunk)
  return "sha256:" + hasher.hexdigest()


def _sha256_identity(value: Any, field: str) -> str:
  if not isinstance(value, str) or re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value) is None:
    raise MsaIntakeError(f"{field} must be a full lowercase SHA-256 identity")
  return value if value.startswith("sha256:") else "sha256:" + value


def _first_record(path: Path) -> tuple[str, str]:
  with path.open("r", encoding="utf-8") as handle:
    header = handle.readline()
    if not header.startswith(">"):
      raise MsaIntakeError(f"MSA first record is not FASTA/A3M: {path}")
    header_id = header[1:].strip().split(maxsplit=1)[0] if header[1:].strip() else ""
    if not header_id:
      raise MsaIntakeError(f"MSA first record has no identifier: {path}")
    sequence_lines = []
    for line in handle:
      if line.startswith(">"):
        break
      sequence_lines.append(line.strip())
  sequence = "".join(sequence_lines)
  if not sequence or "-" in sequence:
    raise MsaIntakeError(f"MSA query record is empty or gapped: {path}")
  return header_id, sequence


def _input_proteins(value: Mapping[str, Any]) -> list[dict[str, Any]]:
  proteins = []
  for entry in value.get("sequences", []):
    protein = entry.get("protein")
    if protein is not None:
      proteins.append(protein)
  if not proteins:
    raise MsaIntakeError("Input has no protein chains")
  return proteins


def _chain_profile(chain: Mapping[str, Any]) -> dict[str, Any]:
  return {"id": str(chain["id"]), "sequence": str(chain["sequence"]),
          "modifications": copy.deepcopy(chain.get("modifications", []))}


def _validate_chain_profile(base_input: Mapping[str, Any], chains: list[dict[str, Any]], label: str) -> None:
  expected = [_chain_profile(protein) for protein in _input_proteins(base_input)]
  actual = [_chain_profile(chain) for chain in chains]
  if actual != expected:
    raise MsaIntakeError(f"{label} chain identity, sequence, order, or modifications differ from the exact input")
  for chain in chains:
    templates = chain.get("templates")
    if (templates is not None and templates != []) or chain.get("mmcifPath"):
      raise MsaIntakeError(f"{label} attempts to transfer Server template assets for chain {chain['id']}")


def _asset_root(manifest_path: Path, value: Mapping[str, Any]) -> Path:
  configured = value.get("asset_root", ".")
  if not isinstance(configured, str) or not configured:
    raise MsaIntakeError("asset_root must be a non-empty path relative to the intake manifest")
  root = (manifest_path.parent / configured).resolve()
  if not root.is_dir():
    raise MsaIntakeError(f"MSA asset_root does not exist: {root}")
  return root


def _validate_asset(value: Any, field: str, asset_root: Path, manifest_path: Path) -> dict[str, str]:
  if not isinstance(value, Mapping) or not isinstance(value.get("path"), str) or not value["path"]:
    raise MsaIntakeError(f"{field}.path is required")
  candidate = Path(value["path"])
  candidate = candidate if candidate.is_absolute() else manifest_path.parent / candidate
  candidate = candidate.resolve()
  try:
    candidate.relative_to(asset_root)
  except ValueError as error:
    raise MsaIntakeError(f"{field} escapes asset_root: {candidate}") from error
  if not candidate.is_file() or candidate.stat().st_size == 0:
    raise MsaIntakeError(f"{field} is not a non-empty regular file: {candidate}")
  expected = _sha256_identity(value.get("sha256"), f"{field}.sha256")
  actual = _file_digest(candidate)
  if actual != expected:
    raise MsaIntakeError(f"{field} content hash mismatch at {candidate}")
  header, sequence = _first_record(candidate)
  return {"path": str(candidate), "sha256": actual, "first_record_header": header,
          "first_record_sequence_sha256": _digest_object(sequence)}


def _content_identity(construct: str, construct_id: str, input_hash: str,
                      provenance: Mapping[str, Any], chains: list[dict[str, Any]]) -> str:
  def asset_identity(asset: Mapping[str, str]) -> dict[str, str]:
    return {key: value for key, value in asset.items() if key != "path"}

  material = {"schema": INTAKE_SCHEMA, "construct": construct, "construct_id": construct_id,
              "input_hash": input_hash, "provenance": dict(provenance),
              "chains": [{"id": chain["id"], "sequence": chain["sequence"],
                          "modifications": chain["modifications"],
                          "unpaired": asset_identity(chain["unpaired_msa"]),
                          "paired": asset_identity(chain["paired_msa"])} for chain in chains]}
  return _digest_object(material)


def _normalized_provenance(provenance: Mapping[str, Any], input_hash: str) -> dict[str, Any]:
  value = {"source": SERVER_SOURCE, "job_id": provenance.get("job_id"), "input_sha256": input_hash,
           "retrieved_utc": provenance.get("retrieved_utc"),
           "matching_method": provenance.get("matching_method", "exact_input")}
  for field in ("archive_sha256", "submission_sha256", "job_request_sha256"):
    if provenance.get(field) is not None:
      value[field] = _sha256_identity(provenance[field], f"provenance.{field}")
  if value["matching_method"] not in {"exact_input", "ordered_protein_profile"}:
    raise MsaIntakeError(f"Unsupported MSA provenance matching method: {value['matching_method']!r}")
  if value["matching_method"] == "ordered_protein_profile" and "archive_sha256" not in value:
    raise MsaIntakeError("Archive-derived MSA provenance requires archive_sha256")
  model_seeds = provenance.get("model_seeds")
  if model_seeds != [1]:
    raise MsaIntakeError(f"{provenance.get('job_id', 'Server MSA')} must bind modelSeeds exactly to [1]")
  value["model_seeds"] = [1]
  for field in ("server_dialect", "server_version"):
    if provenance.get(field) is not None:
      if not isinstance(provenance[field], str) or not provenance[field].strip():
        raise MsaIntakeError(f"provenance.{field} must be a non-empty string")
      value[field] = provenance[field]
  policy = provenance.get("template_policy")
  if not isinstance(policy, Mapping):
    raise MsaIntakeError("Server MSA provenance must expose the bound template_policy")
  mode = policy.get("mode")
  if mode not in TEMPLATE_POLICIES:
    raise MsaIntakeError(f"Unsupported Server structure-template policy: {mode!r}")
  flags = policy.get("chain_use_structure_template")
  if not isinstance(flags, list) or not all(isinstance(flag, bool) for flag in flags):
    raise MsaIntakeError("template_policy.chain_use_structure_template must be an ordered boolean list")
  if (mode == "no_structure_templates" and any(flags)) or (mode == "server_default_templates" and not all(flags)):
    raise MsaIntakeError("Server structure-template policy differs from its ordered chain settings")
  binding_source = policy.get("binding_source", "job_request")
  if binding_source != "job_request":
    raise MsaIntakeError("Server template policy must be bound to the archived job_request")
  value["template_policy"] = {"mode": mode, "chain_use_structure_template": list(flags),
                              "server_structural_templates_bound": any(flags),
                              "binding_source": binding_source}
  for field in ("server_output_asset_counts", "server_output_assets_sha256"):
    if provenance.get(field) is not None:
      if not isinstance(provenance[field], Mapping):
        raise MsaIntakeError(f"provenance.{field} must be an object")
      value[field] = copy.deepcopy(dict(provenance[field]))
  return value


def _source_identity(provenance: Mapping[str, Any]) -> str:
  for field in ("archive_sha256", "submission_sha256"):
    if provenance.get(field) is not None:
      return str(provenance[field])
  return str(provenance["job_id"])


def _validate_entry(entry: Any, asset_root: Path, manifest_path: Path) -> tuple[tuple[str, str, str], dict[str, Any]]:
  if not isinstance(entry, Mapping):
    raise MsaIntakeError("Each MSA export entry must be an object")
  construct = entry.get("construct")
  if construct not in CONSTRUCTS:
    raise MsaIntakeError(f"Unsupported MSA construct: {construct!r}")
  construct_id = entry.get("construct_id")
  if not isinstance(construct_id, str) or not construct_id.strip():
    raise MsaIntakeError("construct_id is required")
  input_hash = _sha256_identity(entry.get("input_hash"), "input_hash")
  provenance = entry.get("provenance")
  if not isinstance(provenance, Mapping) or provenance.get("source") != SERVER_SOURCE:
    raise MsaIntakeError(f"{construct}:{construct_id} lacks alphafold_server provenance")
  job_id = provenance.get("job_id")
  if not isinstance(job_id, str) or not job_id.strip():
    raise MsaIntakeError(f"{construct}:{construct_id} lacks a Server job_id")
  if _sha256_identity(provenance.get("input_sha256"), "provenance.input_sha256") != input_hash:
    raise MsaIntakeError(f"{construct}:{construct_id} Server input hash differs from the exact local input")
  retrieved = provenance.get("retrieved_utc")
  if not isinstance(retrieved, str):
    raise MsaIntakeError(f"{construct}:{construct_id} lacks retrieved_utc")
  try:
    dt.datetime.fromisoformat(retrieved.replace("Z", "+00:00"))
  except ValueError as error:
    raise MsaIntakeError(f"{construct}:{construct_id} has invalid retrieved_utc") from error
  raw_chains = entry.get("chains")
  if not isinstance(raw_chains, list) or not raw_chains:
    raise MsaIntakeError(f"{construct}:{construct_id} has no protein chains")
  chains = []
  for index, chain in enumerate(raw_chains):
    if not isinstance(chain, Mapping):
      raise MsaIntakeError(f"{construct}:{construct_id} chain {index} is not an object")
    profile = _chain_profile(chain)
    assets = {}
    for kind in ("unpaired", "paired"):
      asset = _validate_asset(chain.get(f"{kind}_msa"), f"{construct}:{construct_id}:{profile['id']}:{kind}",
                              asset_root, manifest_path)
      if asset["first_record_sequence_sha256"] != _digest_object(profile["sequence"]):
        raise MsaIntakeError(f"{construct}:{construct_id}:{profile['id']} {kind} first record differs from the query sequence")
      assets[kind] = asset
    chains.append({**profile, "unpaired_msa": assets["unpaired"], "paired_msa": assets["paired"]})
  normalized_provenance = _normalized_provenance({**provenance, "job_id": job_id,
                                                  "input_sha256": input_hash, "retrieved_utc": retrieved}, input_hash)
  if len(normalized_provenance["template_policy"]["chain_use_structure_template"]) != len(chains):
    raise MsaIntakeError(f"{construct}:{construct_id} template policy chain count differs from its ordered protein chains")
  identity = _content_identity(construct, construct_id, input_hash, normalized_provenance, chains)
  record = {"schema": INTAKE_SCHEMA, "construct": construct, "construct_id": construct_id,
            "input_hash": input_hash, "provenance": normalized_provenance,
            "chains": chains, "content_identity": identity}
  return (construct, construct_id, input_hash, _source_identity(normalized_provenance)), record


class ServerMsaIntake:
  def __init__(self, manifest_path: Path):
    self.manifest_path = manifest_path.expanduser().resolve()
    try:
      value = json.loads(self.manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
      raise MsaIntakeError(f"Cannot read Server MSA intake {self.manifest_path}: {error}") from error
    if not isinstance(value, dict) or value.get("schema") != INTAKE_SCHEMA or value.get("source") != SERVER_SOURCE:
      raise MsaIntakeError(f"Unsupported Server MSA intake schema or source: {self.manifest_path}")
    exports = value.get("exports")
    if not isinstance(exports, list):
      raise MsaIntakeError("Server MSA intake exports must be a list")
    asset_root = _asset_root(self.manifest_path, value)
    self.records: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for entry in exports:
      key, record = _validate_entry(entry, asset_root, self.manifest_path)
      if key in self.records:
        raise MsaIntakeError(f"Duplicate Server MSA source for {key[0]}:{key[1]}:{key[2]}:{key[3]}")
      self.records[key] = record

  def require(self, construct: str, construct_id: str, base_input: Mapping[str, Any], input_hash: str, *,
              template_policy: str | None = None, archive_sha256: str | None = None) -> dict[str, Any]:
    candidates = [record for key, record in self.records.items() if key[:3] == (construct, construct_id, input_hash)]
    if template_policy is not None:
      candidates = [record for record in candidates
                    if record["provenance"]["template_policy"]["mode"] == template_policy]
    if archive_sha256 is not None:
      wanted = _sha256_identity(archive_sha256, "archive_sha256")
      candidates = [record for record in candidates if record["provenance"].get("archive_sha256") == wanted]
    if len(candidates) != 1:
      available = sorted(record["provenance"].get("archive_sha256", record["provenance"]["job_id"]) for record in candidates)
      raise MsaIntakeError(
          f"Expected exactly one frozen Server MSA source for {construct}:{construct_id}:{input_hash}; "
          f"template_policy={template_policy!r}, archive_sha256={archive_sha256!r}, available={available}")
    record = candidates[0]
    _validate_chain_profile(base_input, record["chains"], f"{construct}:{construct_id}")
    return copy.deepcopy(record)


def revalidate_intake_record(record: Mapping[str, Any], base_input: Mapping[str, Any]) -> dict[str, Any]:
  if not isinstance(record, Mapping) or record.get("schema") != INTAKE_SCHEMA:
    raise MsaIntakeError("Invalid frozen MSA intake record")
  construct = record.get("construct")
  construct_id = record.get("construct_id")
  input_hash = _sha256_identity(record.get("input_hash"), "input_hash")
  if construct not in CONSTRUCTS or not isinstance(construct_id, str):
    raise MsaIntakeError("Frozen MSA intake record has an invalid construct")
  provenance = record.get("provenance")
  if not isinstance(provenance, Mapping) or provenance.get("source") != SERVER_SOURCE:
    raise MsaIntakeError("Frozen MSA intake record lost Server provenance")
  raw_chains = record.get("chains")
  if not isinstance(raw_chains, list):
    raise MsaIntakeError("Frozen MSA intake chains must be a list")
  chains = []
  for chain in raw_chains:
    profile = _chain_profile(chain)
    templates = chain.get("templates")
    if (templates is not None and templates != []) or chain.get("mmcifPath"):
      raise MsaIntakeError(f"Frozen MSA record carries Server templates for chain {profile['id']}")
    assets = {}
    for kind in ("unpaired", "paired"):
      original = chain.get(f"{kind}_msa")
      if not isinstance(original, Mapping):
        raise MsaIntakeError(f"Frozen MSA record lacks {kind} asset for chain {profile['id']}")
      path = Path(str(original.get("path", ""))).resolve()
      if not path.is_file() or path.stat().st_size == 0:
        raise MsaIntakeError(f"Frozen MSA asset is missing: {path}")
      digest = _file_digest(path)
      if digest != _sha256_identity(original.get("sha256"), f"{kind}.sha256"):
        raise MsaIntakeError(f"Frozen MSA asset changed: {path}")
      header, sequence = _first_record(path)
      if _digest_object(sequence) != _digest_object(profile["sequence"]):
        raise MsaIntakeError(f"Frozen MSA query record changed: {path}")
      assets[kind] = {"path": str(path), "sha256": digest, "first_record_header": header,
                      "first_record_sequence_sha256": _digest_object(sequence)}
    chains.append({**profile, "unpaired_msa": assets["unpaired"], "paired_msa": assets["paired"]})
  _validate_chain_profile(base_input, chains, f"{construct}:{construct_id}")
  normalized_provenance = _normalized_provenance(provenance, input_hash)
  if len(normalized_provenance["template_policy"]["chain_use_structure_template"]) != len(chains):
    raise MsaIntakeError("Frozen MSA template policy chain count differs from its ordered protein chains")
  identity = _content_identity(construct, construct_id, input_hash, normalized_provenance, chains)
  if identity != record.get("content_identity"):
    raise MsaIntakeError("Frozen MSA content identity changed")
  return {**copy.deepcopy(dict(record)), "provenance": normalized_provenance,
          "chains": chains, "content_identity": identity}
