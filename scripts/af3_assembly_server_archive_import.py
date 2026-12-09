#!/usr/bin/env python3
"""Materialize frozen AlphaFold Server MSA ZIP archives into an intake manifest."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
from pathlib import PurePosixPath
import re
import shutil
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from af3_assembly_plan_lib import build_plan  # noqa: E402
from af3_assembly_msa_intake import INTAKE_SCHEMA, MsaIntakeError, ServerMsaIntake, _first_record  # noqa: E402


def _digest(path: Path) -> str:
  hasher = hashlib.sha256()
  with path.open("rb") as handle:
    while chunk := handle.read(1024 * 1024):
      hasher.update(chunk)
  return "sha256:" + hasher.hexdigest()


def _canonical_submission_hash(value: dict) -> str:
  material = {key: item for key, item in value.items() if key != "name"}
  encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
  return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _model_seeds(value: object, label: str) -> list[int]:
  if not isinstance(value, list) or len(value) != 1:
    raise MsaIntakeError(f"{label}.modelSeeds must contain exactly one seed")
  seed = value[0]
  if isinstance(seed, bool) or not isinstance(seed, (int, str)):
    raise MsaIntakeError(f"{label}.modelSeeds must contain an integer seed")
  if isinstance(seed, str):
    if re.fullmatch(r"0|[1-9][0-9]*", seed) is None:
      raise MsaIntakeError(f"{label}.modelSeeds must contain a canonical integer seed")
    seed = int(seed)
  if seed != 1:
    raise MsaIntakeError(f"{label} must bind modelSeeds exactly to [1], got {value!r}")
  return [1]


def _server_version(value: object) -> str:
  if isinstance(value, bool) or not isinstance(value, (int, str)):
    raise MsaIntakeError("Server submission version must be an integer")
  if isinstance(value, str):
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
      raise MsaIntakeError("Server submission version must be a canonical positive integer")
  elif value < 1:
    raise MsaIntakeError("Server submission version must be a positive integer")
  return str(value)


def _normalized_job(value: object, label: str) -> dict:
  if not isinstance(value, dict):
    raise MsaIntakeError(f"{label} must be a JSON object")
  normalized = copy.deepcopy(value)
  normalized["modelSeeds"] = _model_seeds(normalized.get("modelSeeds"), label)
  normalized["version"] = _server_version(normalized.get("version"))
  if normalized.get("dialect") != "alphafoldserver":
    raise MsaIntakeError(f"{label}.dialect must be alphafoldserver")
  return normalized


def _expected_constructs(data_root: Path) -> list[dict]:
  environment = {"code": {"scorer": "sha256:" + "0" * 64}, "sealed": False}
  config = {"backend": "archive_import", "buckets": [], "data_pipeline": {}, "scoring": {},
            "msa": {"source": "local", "manifest": None}}
  plan = build_plan(data_root, environment, config)
  targets = {row["target_id"]: row for row in
             [json.loads(line) for line in (data_root / "manifest/targets.jsonl").read_text().splitlines() if line.strip()]}
  expected = []
  for task in [row for row in plan["tasks"] if row["kind"] == "msa"]:
    use = task["uses"][0]
    if use["condition"] == "msa_full":
      construct, construct_id = "full", use["target_id"]
    elif use["condition"] == "msa_a_only":
      construct, construct_id = "a_only", targets[use["target_id"]]["assembly_group_id"]
    else:
      construct = "monomer"
      construct_id = f"{targets[use['target_id']]['assembly_group_id']}:{use['receptor_chain']}"
    chains = [{"id": entry["protein"]["id"], "sequence": entry["protein"]["sequence"],
               "modifications": entry["protein"]["modifications"]}
              for entry in task["core"]["base_input"]["sequences"] if "protein" in entry]
    expected.append({"construct": construct, "construct_id": construct_id,
                     "input_hash": task["input_hash"], "chains": chains})
  return expected


def _server_profiles(submission: dict) -> list[dict]:
  profiles = []
  sequences = submission.get("sequences")
  if not isinstance(sequences, list) or not sequences:
    raise MsaIntakeError("MSA archive submission has no protein chains")
  for entry in sequences:
    if not isinstance(entry, dict):
      raise MsaIntakeError("MSA archive submission contains a non-object chain")
    chain = entry.get("proteinChain")
    if not isinstance(chain, dict):
      raise MsaIntakeError("MSA archive submission contains a non-protein chain")
    if chain.get("count") != 1:
      raise MsaIntakeError("MSA archive submission chain count must be exactly 1")
    template = chain.get("useStructureTemplate")
    if not isinstance(template, bool):
      raise MsaIntakeError("MSA archive submission must explicitly set useStructureTemplate")
    profiles.append({"sequence": chain["sequence"], "modifications": chain.get("modifications", []),
                     "useStructureTemplate": template})
  return profiles


def _template_policy(profiles: list[dict]) -> dict:
  flags = [profile["useStructureTemplate"] for profile in profiles]
  if all(flags):
    mode = "server_default_templates"
  elif not any(flags):
    mode = "no_structure_templates"
  else:
    raise MsaIntakeError("Server structure-template settings must be uniformly enabled or disabled")
  return {"mode": mode, "chain_use_structure_template": flags, "binding_source": "job_request"}


def _match_construct(expected: list[dict], profiles: list[dict]) -> dict:
  sequence_key = [row["sequence"] for row in profiles]
  matches = [row for row in expected if [chain["sequence"] for chain in row["chains"]] == sequence_key]
  if len(matches) != 1:
    raise MsaIntakeError(f"Server MSA submission matches {len(matches)} local constructs; exact ordered matching required")
  result = matches[0]
  if any(chain["modifications"] for chain in result["chains"]) or any(row["modifications"] for row in profiles):
    if [chain["modifications"] for chain in result["chains"]] != [row["modifications"] for row in profiles]:
      raise MsaIntakeError("Server MSA modifications differ from the exact local construct")
  return result


def _member_assets(archive: zipfile.ZipFile, prefix: str, count: int) -> list[dict[str, str]]:
  members = []
  for index in range(count):
    suffix = chr(ord("a") + index)
    row = {"letter": suffix}
    for kind in ("paired", "unpaired"):
      matches = [name for name in archive.namelist()
                 if name.startswith(f"msas/{prefix}_") and name.endswith(f"_{kind}_msa_chains_{suffix}.a3m")]
      if len(matches) != 1:
        raise MsaIntakeError(f"Expected one {kind} MSA member for chain {suffix}")
      member = matches[0]
      path = PurePosixPath(member)
      if path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
        raise MsaIntakeError(f"Unsafe MSA archive member path: {member}")
      row[kind] = member
    members.append(row)
  return members


def _materialize_member(archive: zipfile.ZipFile, member: str, destination: Path | None,
                        unpacked: Path) -> tuple[Path, str]:
  if destination is None:
    if not unpacked.is_file() or _digest(unpacked) != _digest_bytes(archive.read(member)):
      raise MsaIntakeError(f"Unpacked archive member is missing or changed: {unpacked}")
    return unpacked, _digest(unpacked)
  destination.parent.mkdir(parents=True, exist_ok=True)
  with archive.open(member) as source, destination.open("wb") as target:
    shutil.copyfileobj(source, target)
  digest = _digest(destination)
  if digest != _digest_bytes(archive.read(member)):
    raise MsaIntakeError(f"Materialized archive member differs from ZIP: {destination}")
  return destination, digest


def _digest_bytes(content: bytes) -> str:
  return "sha256:" + hashlib.sha256(content).hexdigest()


def import_archives(data_root: Path, server_root: Path, output: Path,
                    materialize_dir: Path | None = None) -> dict:
  expected = _expected_constructs(data_root)
  expected_keys = {(row["construct"], row["construct_id"], row["input_hash"]) for row in expected}
  if len(expected_keys) != len(expected):
    raise MsaIntakeError("Local plan contains duplicate MSA construct identities")
  exports = []
  pending = []
  sources: dict[tuple[str, str, str, str], str] = {}
  for directory in sorted(path for path in server_root.iterdir() if path.is_dir()):
    receipt_path = directory / "job.json"
    archive_path = directory / "result.zip"
    if not receipt_path.is_file() or not archive_path.is_file():
      if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        pending.append({"canonical_submission_sha256": receipt.get("canonical_submission_sha256"),
                        "status": receipt.get("status"), "job_name": receipt.get("job_name")})
      continue
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("status") != "downloaded" or not receipt.get("server_job_id"):
      raise MsaIntakeError(f"Archive receipt is not downloaded with a Server job ID: {receipt_path}")
    archive_hash = _digest(archive_path)
    receipt_archive_hash = str(receipt.get("sha256", "")).removeprefix("sha256:")
    if archive_hash.removeprefix("sha256:") != receipt_archive_hash or archive_path.stat().st_size != receipt.get("archive_bytes"):
      raise MsaIntakeError(f"Archive hash or byte count differs from receipt: {archive_path}")
    submission_raw = json.loads((directory / "submission.json").read_text())
    submission = _normalized_job(submission_raw, f"Server job {receipt['server_job_id']} submission")
    submission_hash = _canonical_submission_hash(submission_raw)
    if submission_hash.removeprefix("sha256:") != directory.name or receipt.get("canonical_submission_sha256") != directory.name:
      raise MsaIntakeError(f"Canonical submission identity differs for {directory}")
    profiles = _server_profiles(submission)
    template_policy = _template_policy(profiles)
    construct = _match_construct(expected, profiles)
    source_key = (construct["construct"], construct["construct_id"], construct["input_hash"], template_policy["mode"])
    if source_key in sources:
      raise MsaIntakeError(
          f"Ambiguous Server MSA source for {source_key[0]}:{source_key[1]} with template policy "
          f"{source_key[3]}; {sources[source_key]} and {directory.name} both qualify")
    with zipfile.ZipFile(archive_path) as archive:
      request_members = [name for name in archive.namelist() if name.endswith("_job_request.json")]
      if len(request_members) != 1:
        raise MsaIntakeError(f"Expected one job_request JSON in {archive_path}")
      request_bytes = archive.read(request_members[0])
      request_raw = json.loads(request_bytes)
      if not isinstance(request_raw, list) or len(request_raw) != 1:
        raise MsaIntakeError(f"job_request JSON must contain exactly one submission for {directory}")
      request = _normalized_job(request_raw[0], f"Server job {receipt['server_job_id']} job_request")
      if request != submission:
        raise MsaIntakeError(f"job_request JSON differs from submission for {directory}")
      if set(receipt.get("json_members", [])) != set(request_members):
        raise MsaIntakeError(f"Receipt JSON members differ from archive for {directory}")
      members = _member_assets(archive, request_members[0].removesuffix("_job_request.json"), len(profiles))
      actual_a3m_members = {member[kind] for member in members for kind in ("unpaired", "paired")}
      if set(receipt.get("a3m_members", [])) != actual_a3m_members:
        raise MsaIntakeError(f"Receipt A3M members differ from archive for {directory}")
      chains = []
      for local, profile, member in zip(construct["chains"], profiles, members):
        if local["sequence"] != profile["sequence"]:
          raise MsaIntakeError("Ordered Server/local chain profile changed during archive import")
        assets = {}
        for kind in ("unpaired", "paired"):
          unpacked = directory / "unpacked" / member[kind]
          destination = None if materialize_dir is None else materialize_dir / directory.name / Path(member[kind]).name
          path, digest = _materialize_member(archive, member[kind], destination, unpacked)
          header, sequence = _first_record(path)
          if header != "query" or sequence != local["sequence"]:
            raise MsaIntakeError(f"Server MSA query record differs for {path}")
          assets[kind] = {"path": str(path.resolve()), "sha256": digest}
        chains.append({**local, **{f"{kind}_msa": assets[kind] for kind in assets}})
    sources[source_key] = directory.name
    retrieved = dt.datetime.fromtimestamp(archive_path.stat().st_mtime, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    exports.append({"construct": construct["construct"], "construct_id": construct["construct_id"],
                    "input_hash": construct["input_hash"], "chains": chains,
                    "provenance": {"source": "alphafold_server", "job_id": receipt["server_job_id"],
                                   "input_sha256": construct["input_hash"], "retrieved_utc": retrieved,
                                   "matching_method": "ordered_protein_profile", "archive_sha256": archive_hash,
                                   "submission_sha256": submission_hash,
                                   "job_request_sha256": _digest_bytes(request_bytes),
                                   "model_seeds": [1], "server_dialect": submission["dialect"],
                                   "server_version": _server_version(submission["version"]),
                                   "template_policy": template_policy}})
  imported_keys = {(row["construct"], row["construct_id"], row["input_hash"]) for row in exports}
  missing = sorted(expected_keys - imported_keys)
  value = {"schema": INTAKE_SCHEMA, "source": "alphafold_server",
           "asset_root": str((materialize_dir or server_root).resolve()), "exports": exports,
           "archive_import": {"expected_constructs": len(expected_keys), "imported_constructs": len(imported_keys),
                              "imported_sources": len(exports),
                              "missing_constructs": [f"{construct}:{construct_id}" for construct, construct_id, _ in missing],
                              "pending_submissions": pending}}
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  validated = ServerMsaIntake(output)
  return {"manifest": str(output.resolve()), "exports": len(validated.records),
          "expected": len(expected_keys), "imported_constructs": len(imported_keys),
          "missing": [f"{construct}:{construct_id}" for construct, construct_id, _ in missing],
          "pending": len(pending),
          "constructs": sorted({f"{construct}:{construct_id}"
                                for construct, construct_id, _, _ in validated.records})}


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data-root", type=Path, required=True)
  parser.add_argument("--server-root", type=Path, required=True)
  parser.add_argument("--output-manifest", type=Path, required=True)
  parser.add_argument("--materialize-dir", type=Path, help="Extract verified A3M members here instead of using unpacked files")
  parser.add_argument("--require-complete", action="store_true")
  args = parser.parse_args(argv)
  try:
    result = import_archives(args.data_root.resolve(), args.server_root.resolve(), args.output_manifest.resolve(),
                             args.materialize_dir.resolve() if args.materialize_dir else None)
    if args.require_complete and result["missing"]:
      raise MsaIntakeError(
          f"Only {result['imported_constructs']} of {result['expected']} MSA constructs are available; "
          f"missing={result['missing']}")
  except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, zipfile.BadZipFile) as error:
    print(json.dumps({"status": "error", "error_type": type(error).__name__, "message": str(error)}), file=sys.stderr)
    return 2
  print(json.dumps({"status": "ok", **result}, sort_keys=True))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
