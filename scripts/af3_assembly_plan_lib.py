#!/usr/bin/env python3
"""Content-addressed planning and transactional bookkeeping for AF3 assembly runs.

Only the Python standard library is used here. AlphaFold, template preparation,
and scoring run as separate command-line processes.
"""
from __future__ import annotations

import bisect
import contextlib
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterable, Mapping

from af3_assembly_msa_intake import MsaIntakeError, ServerMsaIntake

PLAN_SCHEMA = "af3.assembly_run_plan/v1"
POLICY_SCHEMA = "af3.assembly_template_policy/v1"
RECYCLES = (10, 1, 2, 4)
LOW_RECYCLES = (1, 2, 4)
SEED = 1
SAMPLES = 5
NONVIRAL_PDB_IDS = {
    "cdk4_cyclin_d1": ("6P8E", "6P8H"),
    "yeast_tubulin_stu2": ("4FFB", "4U3J"),
    "hsp90_gr_fkbp": ("8FFV", "8FFW"),
    "fc": ("5VU0", "9OUV", "4W4O"),
    "hyhel5": ("1YQV", "2IFF", "1BQL"),
    "cdk2_cyclin_a": ("1JSU", "1FVV", "1H1R", "1H1S", "1VYW", "9ET2"),
    "glun": ("3QEL", "3QEM", "5EWL", "5EWM", "6E7U", "5B3J", "5TPZ"),
    "ttr": ("3TCT", "3D2T", "3KGU", "8PM9", "9WPB"),
    "idh1_bovine_tubulin": ("8T7N", "8T7O", "4O2A", "4O2B"),
    "ecoli_rnapolymerase": ("6C9Y", "8HKC"),
}


def canonical_json(value: Any) -> str:
  return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(content: bytes) -> str:
  return "sha256:" + hashlib.sha256(content).hexdigest()


def digest_object(value: Any) -> str:
  return sha256_bytes(canonical_json(value).encode("utf-8"))


def short_id(value: str) -> str:
  return value.removeprefix("sha256:")[:24]


def utc_now() -> str:
  return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_json(path: Path) -> Any:
  with path.open("r", encoding="utf-8") as handle:
    return json.load(handle)


def write_json(path: Path, value: Any, *, indent: int | None = 2) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.monotonic_ns()}")
  temporary.write_text(json.dumps(value, sort_keys=True, indent=indent, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
  os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
  if not path.exists():
    return []
  rows = []
  for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if line.strip():
      value = json.loads(line)
      if not isinstance(value, dict):
        raise ValueError(f"Non-object JSONL row at {path}:{number}")
      rows.append(value)
  return rows


def file_digest(path: Path) -> str:
  hasher = hashlib.sha256()
  with path.expanduser().resolve().open("rb") as handle:
    while chunk := handle.read(1024 * 1024):
      hasher.update(chunk)
  return "sha256:" + hasher.hexdigest()


def sha256_identity(value: Any) -> str:
  """Normalizes a bare or prefixed lowercase SHA-256 without accepting truncation."""
  if not isinstance(value, str):
    raise ValueError("SHA-256 identity must be a string")
  match = re.fullmatch(r"(?:sha256:)?([0-9a-f]{64})", value)
  if match is None:
    raise ValueError(f"Invalid SHA-256 identity: {value!r}")
  return "sha256:" + match.group(1)


def tree_digest(path: Path) -> dict[str, Any]:
  root = path.expanduser().resolve()
  if not root.exists():
    raise FileNotFoundError(f"Runtime directory does not exist: {root}")
  if root.is_file():
    return {"sha256": file_digest(root), "files": 1}
  files = []
  hasher = hashlib.sha256()
  for item in sorted(root.rglob("*"), key=lambda value: value.relative_to(root).as_posix()):
    if item.is_file():
      relative = item.relative_to(root).as_posix()
      digest = file_digest(item)
      files.append(relative)
      hasher.update(relative.encode("utf-8") + b"\0" + digest.encode("ascii") + b"\0")
  if not files:
    raise ValueError(f"Runtime directory has no files: {root}")
  return {"sha256": "sha256:" + hasher.hexdigest(), "files": len(files)}


def resolved_path(value: str | Path, parent: Path | None = None) -> Path:
  path = Path(value).expanduser()
  return (path if path.is_absolute() or parent is None else parent / path).resolve()


def relative_path(path: Path, parent: Path) -> str:
  return Path(os.path.relpath(path.resolve(), parent.resolve())).as_posix()


def protein_entry(chain: Mapping[str, Any], templates: list[dict[str, Any]] | None = None) -> dict[str, Any]:
  modifications = []
  for modification in chain.get("modifications", []):
    modification_type = str(modification.get("modification_type", modification.get("modificationType", modification.get("comp_id", "")))).removeprefix("CCD_")
    position = int(modification.get("base_position", modification.get("basePosition", modification.get("label_seq_id"))))
    if not modification_type or position < 1 or position > len(chain["sequence"]):
      raise ValueError(f"Invalid modification on chain {chain.get('label_asym_id')}")
    modifications.append({"ptmType": modification_type, "ptmPosition": position})
  value: dict[str, Any] = {"id": str(chain["label_asym_id"]), "sequence": chain["sequence"], "modifications": modifications, "templates": [] if templates is None else templates}
  if chain.get("description"):
    value["description"] = str(chain["description"])
  return {"protein": value}


def ligand_entry(chain_id: str, ccd_codes: Iterable[str], description: str | None = None) -> dict[str, Any]:
  value: dict[str, Any] = {"id": chain_id, "ccdCodes": list(ccd_codes)}
  if description:
    value["description"] = description
  return {"ligand": value}


def base_input(chains: Iterable[Mapping[str, Any]], partner: Mapping[str, Any] | None, partner_type: str | None,
               background: Iterable[Mapping[str, Any]], name: str = "pending") -> dict[str, Any]:
  sequences = [protein_entry(chain) for chain in chains]
  if partner is not None:
    if partner_type == "protein":
      sequences.append(protein_entry(partner))
    elif partner_type == "ligand":
      ccd_id = partner.get("ccd_id")
      if not ccd_id:
        raise ValueError("Ligand target lacks partner ccd_id")
      sequences.append(ligand_entry(str(partner["label_asym_id"]), [str(ccd_id)]))
    else:
      raise ValueError(f"Unsupported partner type: {partner_type}")
  for index, component in enumerate(sorted(background, key=canonical_json)):
    sequences.append(ligand_entry(f"bg_{index}", [str(component["comp_id"])], f"Fixed background {component['label_asym_id']}"))
  return {"name": name, "sequences": sequences, "modelSeeds": [SEED], "dialect": "alphafold3", "version": 4}


def input_identity(value: Mapping[str, Any]) -> dict[str, Any]:
  return {key: item for key, item in value.items() if key != "name"}


def input_hash(value: Mapping[str, Any]) -> str:
  return digest_object(input_identity(value))


def _use(target: Mapping[str, Any], condition: str, *, oracle: bool = False,
         partition: str = "retrospective_main", **extra: Any) -> dict[str, Any]:
  return {"target_id": target["target_id"], "condition": condition, "oracle": oracle,
          "analysis_partition": partition, **extra}


def _safe_target(target: Mapping[str, Any]) -> tuple[bool, str | None]:
  candidate = str(target.get("candidate_id", ""))
  if candidate not in NONVIRAL_PDB_IDS:
    return False, "not_a_known_nonviral_candidate"
  if target.get("source") == "server" or target.get("origin") == "server":
    return False, "server_targets_are_excluded"
  pdb_id = str(target.get("pdb_id", "")).upper()
  retrospective = bool(target.get("retrospective_fixture")) or pdb_id.startswith("FIX")
  if not retrospective and pdb_id not in NONVIRAL_PDB_IDS[candidate]:
    return False, "pdb_id_not_registered_for_nonviral_candidate"
  return True, None


def _ordered_pairs(targets: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
  return [(donor, recipient) for donor in targets for recipient in targets
          if donor["target_id"] != recipient["target_id"] and donor["partner_id"] != recipient["partner_id"]]


class PlanBuilder:
  def __init__(self, data_root: Path, environment: Mapping[str, Any], config: Mapping[str, Any]):
    self.data_root = data_root.resolve()
    self.environment = environment
    self.config = config
    self.tasks: dict[str, dict[str, Any]] = {}
    self.exclusions: list[dict[str, Any]] = []
    self._donor_mono: dict[tuple[str, str], str] = {}
    msa_config = config.get("msa")
    if not isinstance(msa_config, Mapping):
      raise ValueError("Plan config must explicitly select an MSA source")
    self.msa_source = msa_config.get("source")
    if self.msa_source not in {"local", "server_export"}:
      raise ValueError(f"Unsupported MSA source: {self.msa_source!r}")
    self.server_msa_intake: ServerMsaIntake | None = None
    self.server_msa_error: str | None = None
    self.server_template_policy = msa_config.get("template_policy", "no_structure_templates")
    if self.server_template_policy not in {"no_structure_templates", "server_default_templates"}:
      raise ValueError(f"Unsupported Server template policy: {self.server_template_policy!r}")
    if self.msa_source == "server_export":
      manifest = msa_config.get("manifest")
      if not manifest:
        self.server_msa_error = "server_export requires --msa-manifest"
      else:
        try:
          self.server_msa_intake = ServerMsaIntake(Path(manifest))
        except (MsaIntakeError, OSError, TypeError, ValueError) as error:
          self.server_msa_error = f"{type(error).__name__}: {error}"

  def exclude(self, reason: str, **details: Any) -> None:
    row = {"reason": reason, **details}
    if row not in self.exclusions:
      self.exclusions.append(row)

  def add(self, kind: str, core: Mapping[str, Any], label: str, uses: list[dict[str, Any]],
          dependencies: Iterable[str] = (), *, run_key: str | None = None,
          input_hash_value: str | None = None) -> str:
    task_id = short_id(digest_object({"kind": kind, "core": core}))
    dependencies = sorted(set(dependencies))
    uses = sorted({canonical_json(use): use for use in uses}.values(), key=canonical_json)
    row = {"schema": PLAN_SCHEMA, "task_id": task_id, "kind": kind, "label": label, "core": dict(core),
           "uses": uses, "dependencies": dependencies, "run_key": run_key,
           "input_hash": input_hash_value or digest_object({"kind": kind, "core": core})}
    if task_id in self.tasks:
      existing = self.tasks[task_id]
      existing["uses"] = sorted({canonical_json(use): use for use in [*existing["uses"], *uses]}.values(), key=canonical_json)
      existing["dependencies"] = sorted(set(existing["dependencies"] + dependencies))
      if run_key and existing.get("run_key") not in {None, run_key}:
        raise ValueError(f"Conflicting run keys for {task_id}")
      if run_key:
        existing["run_key"] = run_key
      return task_id
    self.tasks[task_id] = row
    return task_id

  def msa(self, value: dict[str, Any], uses: list[dict[str, Any]], *, construct: str, construct_id: str,
          server_intake: Mapping[str, Any] | None = None) -> tuple[str, str]:
    identity_hash = input_hash(value)
    value["name"] = f"af3_input_{short_id(identity_hash)}"
    if self.msa_source == "server_export":
      intake = server_intake
      if intake is None:
        if self.server_msa_intake is None:
          raise MsaIntakeError(self.server_msa_error or "Server MSA intake is unavailable")
        intake = self.server_msa_intake.require(construct, construct_id, value, identity_hash, template_policy=self.server_template_policy)
      if intake.get("input_hash") != identity_hash or intake.get("construct") != construct or intake.get("construct_id") != construct_id:
        raise MsaIntakeError("Server MSA intake does not match the requested exact input")
      core = {"input_hash": identity_hash, "strategy": "server_export",
              "content_identity": intake["content_identity"], "provenance": dict(intake["provenance"]),
              "environment": self.environment}
      label = f"Server MSA {construct}:{construct_id}:{short_id(identity_hash)}"
    else:
      core = {"input_hash": identity_hash, "data_pipeline": self.config["data_pipeline"], "environment": self.environment}
      label = f"MSA {short_id(identity_hash)}"
    run_key = digest_object({"kind": "msa", **core})
    task_id = self.add("msa", core, label, uses, run_key=run_key, input_hash_value=identity_hash)
    self.tasks[task_id]["core"] = {**core, "base_input": value}
    if self.msa_source == "server_export":
      self.tasks[task_id]["server_msa_intake"] = dict(intake)
    return task_id, run_key

  def inference(self, *, label: str, msa_task: str, msa_key: str, input_hash_value: str,
                recycles: int, uses: list[dict[str, Any]], oracle: bool, partition: str,
                template_task: str | None = None, policy_variant: str = "stock",
                donor: Mapping[str, Any] | None = None) -> str:
    core = {"input_hash": input_hash_value, "msa_run_key": msa_key, "template_task": template_task,
            "policy_variant": policy_variant, "seed": SEED, "samples": SAMPLES, "num_recycles": recycles,
            "trunk_forwards": recycles + 1, "backend": self.config["backend"], "oracle": oracle,
            "analysis_partition": partition, "stock_attention_mode": "off"}
    run_key = None
    task_id = self.add("inference", core, label, uses, [msa_task] + ([template_task] if template_task else []),
                       run_key=run_key, input_hash_value=input_hash_value)
    if donor is not None:
      self.tasks[task_id]["donor"] = dict(donor)
    return task_id

  def template(self, *, label: str, operation: str, query: Mapping[str, Any], fixed_chains: list[str],
               chain_map: Mapping[str, str], cross_pairs: list[list[str]], uses: list[dict[str, Any]],
               experimental_source: Path | None = None, source_run_tasks: list[str] | None = None,
               assembly_template_task: str | None = None, mono_template_task: str | None = None) -> str:
    source_hash = file_digest(experimental_source) if experimental_source is not None else None
    source = {"kind": "experimental", "sha256": source_hash} if source_hash else {"kind": "run_top1", "run_tasks": sorted(source_run_tasks or [])}
    core = {"operation": operation, "query_hash": digest_object(_template_query_identity(query, fixed_chains)), "fixed_chains": fixed_chains,
            "chain_map": dict(chain_map), "cross_pairs": cross_pairs, "source": source,
            "assembly_template_task": assembly_template_task, "mono_template_task": mono_template_task,
            "environment": self.environment}
    run_key = digest_object({"kind": "template", **core}) if source_hash is not None else None
    dependencies = sorted(set([*(source_run_tasks or []), *([assembly_template_task] if assembly_template_task else []),
                               *([mono_template_task] if mono_template_task else [])]))
    task_id = self.add("template", core, label, uses, dependencies, run_key=run_key)
    for source_task_id in source_run_tasks or []:
      donor_uses = [{**use, "condition": f"donor_for_{use['condition']}", "role": "shared_source_cost"}
                    for use in uses]
      source = self.tasks[source_task_id]
      source["uses"] = sorted({canonical_json(use): use for use in [*source["uses"], *donor_uses]}.values(), key=canonical_json)
    self.tasks[task_id].update({"query_input": dict(query), "experimental_source": str(experimental_source) if experimental_source else None})
    return task_id

  def score(self, *, label: str, inference_task: str, target: Mapping[str, Any], chain_map_path: Path,
            reference: Path, uses: list[dict[str, Any]], oracle: bool, partition: str) -> str:
    core = {"reference_sha256": file_digest(reference), "chain_map_sha256": digest_object(read_json(chain_map_path)),
            "oracle": oracle, "analysis_partition": partition, "scoring_config": self.config["scoring"],
            "scorer_code": self.environment["code"]["scorer"], "inference_task": inference_task}
    task_id = self.add("score", core, label, uses, [inference_task])
    self.tasks[task_id].update({"reference_path": str(reference), "chain_map_path": str(chain_map_path), "target_id": target["target_id"], "inference_task": inference_task})
    return task_id

  def reference_self_check(self, target: Mapping[str, Any]) -> str:
    reference = Path(target["_reference_path"])
    chain_map_path = Path(target["_chain_map_path"])
    core = {"operation": "native_self_check", "reference_sha256": file_digest(reference),
            "chain_map_sha256": digest_object(read_json(chain_map_path)),
            "scoring_config": self.config["scoring"], "scorer_code": self.environment["code"]["scorer"]}
    task_id = self.add("score_self_check", core, f"{target['target_id']}:reference_self_check",
                       [_use(target, "reference_self_check")], run_key=digest_object({"kind": "score_self_check", **core}))
    self.tasks[task_id].update({"reference_path": str(reference), "chain_map_path": str(chain_map_path), "target_id": target["target_id"]})
    return task_id

  def result(self) -> dict[str, Any]:
    tasks = [self.tasks[key] for key in sorted(self.tasks)]
    known = set(self.tasks)
    for task in tasks:
      missing = set(task["dependencies"]) - known
      if missing:
        raise ValueError(f"Unknown dependencies for {task['task_id']}: {sorted(missing)}")
      if task["kind"] in {"inference", "template"}:
        for dependency in task["dependencies"]:
          source = self.tasks[dependency]
          if source["kind"] == "inference" and any(use.get("oracle") for use in source["uses"]):
            raise ValueError("An oracle inference cannot donate coordinates or templates")
    return {"schema": PLAN_SCHEMA, "data_root": str(self.data_root), "config": self.config,
            "key_environment": self.environment, "tasks": tasks,
            "exclusions": sorted(self.exclusions, key=canonical_json)}


def _template_query_identity(value: Mapping[str, Any], fixed_chains: list[str]) -> dict[str, Any]:
  proteins = {}
  chain_ids = []
  for entry in value["sequences"]:
    if "protein" in entry:
      chain = entry["protein"]
      chain_ids.append(chain["id"])
      if chain["id"] in fixed_chains:
        proteins[chain["id"]] = {"sequence": chain["sequence"], "modifications": chain["modifications"]}
    elif "ligand" in entry:
      chain_ids.append(entry["ligand"]["id"])
  return {"fixed_proteins": proteins, "all_chain_ids": chain_ids}


def _target_parts(target: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
  chain_map = target["_chain_map"]
  receptor = [row for row in target["chains"] if row["label_asym_id"] in chain_map["receptor_chains"]]
  partner = dict(next(row for row in target["chains"] if row["label_asym_id"] == chain_map["partner_chains"][0]))
  if target["partner_type"] == "ligand":
    partner["ccd_id"] = target["partner_identity"]["ccd_graph"]["ccd_id"]
  return receptor, partner, chain_map


def _target_input(target: Mapping[str, Any]) -> dict[str, Any]:
  receptor, partner, _ = _target_parts(target)
  return base_input(receptor, partner, target["partner_type"], target.get("fixed_background_components", []))


def build_plan(data_root: Path, environment: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
  builder = PlanBuilder(data_root, environment, config)
  manifest = data_root / "manifest"
  targets = read_jsonl(manifest / "targets.jsonl")
  assemblies = {row["assembly_group_id"]: row for row in read_jsonl(manifest / "assemblies.jsonl")}
  if not targets:
    builder.exclude("no_admitted_targets", data_root=str(data_root))
    return builder.result()
  groups: dict[str, list[dict[str, Any]]] = {}
  valid_targets = []
  for original in targets:
    safe, reason = _safe_target(original)
    if not safe:
      builder.exclude(reason, target_id=original.get("target_id"), candidate_id=original.get("candidate_id"))
      continue
    target = dict(original)
    target["pdb_id"] = str(target["pdb_id"]).upper()
    chain_map_path = data_root / "reference" / target["target_id"] / "chain_map.json"
    reference_path = data_root / "reference" / target["target_id"] / "experimental.cif"
    if not chain_map_path.is_file() or not reference_path.is_file():
      builder.exclude("missing_reference_or_chain_map", target_id=target["target_id"])
      continue
    chain_map = read_json(chain_map_path)
    try:
      expected_reference_hash = sha256_identity(chain_map.get("reference", {}).get("sha256"))
    except ValueError as error:
      builder.exclude("reference_hash_invalid", target_id=target["target_id"], error=str(error))
      continue
    if expected_reference_hash != sha256_identity(file_digest(reference_path)):
      builder.exclude("reference_hash_mismatch", target_id=target["target_id"])
      continue
    target.update({"_chain_map_path": str(chain_map_path), "_reference_path": str(reference_path), "_chain_map": chain_map})
    valid_targets.append(target)
    groups.setdefault(target["assembly_group_id"], []).append(target)

  group_valid: dict[str, list[dict[str, Any]]] = {}
  for group_id, members in groups.items():
    assembly = assemblies.get(group_id)
    if assembly is None:
      for target in members:
        builder.exclude("missing_frozen_assembly_record", target_id=target["target_id"], assembly_group_id=group_id)
      continue
    consistent = []
    for target in members:
      chain_map = target["_chain_map"]
      actual_receptor = [row["label_asym_id"] for row in chain_map["chains"] if row["label_asym_id"] in chain_map["receptor_chains"]]
      expected_receptor = assembly.get("ordered_receptor_chains", chain_map["receptor_chains"])
      descriptor_map = {row["label_asym_id"]: row for row in assembly.get("receptor", [])}
      native = {row["label_asym_id"]: row for row in chain_map["chains"]}
      if actual_receptor != expected_receptor or set(descriptor_map) != set(expected_receptor) or any(
          descriptor_map[chain]["sequence"] != native[chain]["sequence"] for chain in expected_receptor
      ):
        builder.exclude("receptor_construct_or_mapping_mismatch", target_id=target["target_id"], assembly_group_id=group_id)
        continue
      consistent.append(target)
    group_valid[group_id] = consistent

  full_tasks: dict[str, str] = {}
  full_msa: dict[str, tuple[str, str]] = {}
  full_inputs: dict[str, dict[str, Any]] = {}
  for target in valid_targets:
    full_input = _target_input(target)
    full_inputs[target["target_id"]] = full_input
    server_intake = None
    if builder.msa_source == "server_export":
      try:
        if builder.server_msa_intake is None:
          raise MsaIntakeError(builder.server_msa_error or "Server MSA intake is unavailable")
        server_intake = builder.server_msa_intake.require("full", target["target_id"], full_input, input_hash(full_input), template_policy=builder.server_template_policy)
      except MsaIntakeError as error:
        builder.exclude("server_msa_intake_unavailable", target_id=target["target_id"], construct="full",
                        input_hash=input_hash(full_input), error=str(error))
        continue
    msa_task, msa_key = builder.msa(full_input, [_use(target, "msa_full", role="full_input")],
                                    construct="full", construct_id=target["target_id"], server_intake=server_intake)
    full_msa[target["target_id"]] = (msa_task, msa_key)
    identity_hash = input_hash(full_input)
    full_task = builder.inference(
        label=f"{target['target_id']}:full_no_template", msa_task=msa_task, msa_key=msa_key,
        input_hash_value=identity_hash, recycles=10,
        uses=[_use(target, "full_no_template", role="baseline_and_pred_template_donor")], oracle=False, partition="retrospective_main")
    full_tasks[target["target_id"]] = full_task
    builder.score(label=f"{target['target_id']}:score_full_no_template", inference_task=full_task, target=target,
                  chain_map_path=Path(target["_chain_map_path"]), reference=Path(target["_reference_path"]),
                  uses=[_use(target, "full_no_template")], oracle=False, partition="retrospective_main")
    builder.reference_self_check(target)
    receptor, _, chain_map = _target_parts(target)
    fixed_chains = [row["label_asym_id"] for row in receptor]
    chain_map_values = {chain: chain for chain in fixed_chains}
    cross_pairs = [[left, right] for index, left in enumerate(fixed_chains) for right in fixed_chains[index + 1:]]
    if not cross_pairs:
      self_single = builder.template(
          label=f"{target['target_id']}:self_exp_intra_assets", operation="single", query=full_input,
          fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=[],
          uses=[_use(target, "self_exp_intra", oracle=True, partition="oracle_diagnostic")],
          experimental_source=Path(target["_reference_path"]))
      self_intra = builder.inference(
          label=f"{target['target_id']}:self_exp_intra", msa_task=msa_task, msa_key=msa_key,
          input_hash_value=identity_hash, recycles=10, template_task=self_single, policy_variant="as_prepared",
          oracle=True, partition="oracle_diagnostic", uses=[_use(target, "self_exp_intra", oracle=True, partition="oracle_diagnostic")],
          donor={"kind": "self_experimental", "oracle": True})
      builder.score(label=f"{target['target_id']}:score_self_exp_intra", inference_task=self_intra, target=target,
                    chain_map_path=Path(target["_chain_map_path"]), reference=Path(target["_reference_path"]),
                    uses=[_use(target, "self_exp_intra", oracle=True, partition="oracle_diagnostic")], oracle=True, partition="oracle_diagnostic")
      builder.exclude("cross_geometry_requires_two_receptor_chains", target_id=target["target_id"], condition="self_exp_cross")
      continue
    self_double = builder.template(
        label=f"{target['target_id']}:self_exp_matched_assets", operation="assembly_only", query=full_input,
        fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=cross_pairs,
        uses=[_use(target, "self_exp_intra", oracle=True, partition="oracle_diagnostic"),
              _use(target, "self_exp_cross", oracle=True, partition="oracle_diagnostic")],
        experimental_source=Path(target["_reference_path"]))
    self_intra = builder.inference(
        label=f"{target['target_id']}:self_exp_intra", msa_task=msa_task, msa_key=msa_key,
        input_hash_value=identity_hash, recycles=10, template_task=self_double, policy_variant="slot1_mask_closed",
        oracle=True, partition="oracle_diagnostic", uses=[_use(target, "self_exp_intra", oracle=True, partition="oracle_diagnostic")],
        donor={"kind": "self_experimental", "oracle": True})
    builder.score(label=f"{target['target_id']}:score_self_exp_intra", inference_task=self_intra, target=target,
                  chain_map_path=Path(target["_chain_map_path"]), reference=Path(target["_reference_path"]),
                  uses=[_use(target, "self_exp_intra", oracle=True, partition="oracle_diagnostic")], oracle=True, partition="oracle_diagnostic")
    self_cross = builder.inference(
        label=f"{target['target_id']}:self_exp_cross", msa_task=msa_task, msa_key=msa_key,
        input_hash_value=identity_hash, recycles=10, template_task=self_double, policy_variant="open",
        oracle=True, partition="oracle_diagnostic", uses=[_use(target, "self_exp_cross", oracle=True, partition="oracle_diagnostic")],
        donor={"kind": "self_experimental", "oracle": True})
    builder.score(label=f"{target['target_id']}:score_self_exp_cross", inference_task=self_cross, target=target,
                  chain_map_path=Path(target["_chain_map_path"]), reference=Path(target["_reference_path"]),
                  uses=[_use(target, "self_exp_cross", oracle=True, partition="oracle_diagnostic")], oracle=True, partition="oracle_diagnostic")

  admitted_full_targets = set(full_tasks)
  for group_id in list(group_valid):
    group_valid[group_id] = [target for target in group_valid[group_id] if target["target_id"] in admitted_full_targets]

  for group_id, members in group_valid.items():
    if not members:
      continue
    assembly = assemblies[group_id]
    eligible = bool(assembly.get("steps_3_to_5_eligible")) and len({target["partner_id"] for target in members}) >= 2
    if not eligible:
      for target in members:
        builder.exclude("group_not_eligible_for_steps_3_to_5", target_id=target["target_id"], assembly_group_id=group_id)
      continue
    descriptors = assembly["receptor"]
    background = assembly.get("fixed_background_components", [])
    fixed_chains = [row["label_asym_id"] for row in descriptors]
    chain_map_values = {chain: chain for chain in fixed_chains}
    cross_pairs = [[left, right] for index, left in enumerate(fixed_chains) for right in fixed_chains[index + 1:]]
    a_only_input = base_input(descriptors, None, None, background)
    monomer_inputs = {descriptor["label_asym_id"]: base_input([descriptor], None, None, background)
                      for descriptor in descriptors}
    a_intake = None
    mono_intakes: dict[str, Mapping[str, Any]] = {}
    if builder.msa_source == "server_export":
      try:
        if builder.server_msa_intake is None:
          raise MsaIntakeError(builder.server_msa_error or "Server MSA intake is unavailable")
        if cross_pairs:
          a_intake = builder.server_msa_intake.require("a_only", group_id, a_only_input, input_hash(a_only_input), template_policy=builder.server_template_policy)
        for chain_id, monomer_input in monomer_inputs.items():
          construct_id = f"{group_id}:{chain_id}"
          mono_intakes[chain_id] = builder.server_msa_intake.require(
              "monomer", construct_id, monomer_input, input_hash(monomer_input), template_policy=builder.server_template_policy)
      except MsaIntakeError as error:
        for target in members:
          builder.exclude("server_msa_intake_unavailable", target_id=target["target_id"],
                          assembly_group_id=group_id, error=str(error))
        continue
    if not cross_pairs:
      for target in members:
        builder.exclude("assembly_cross_geometry_unavailable", target_id=target["target_id"], assembly_group_id=group_id)
    else:
      a_msa, a_msa_key = builder.msa(a_only_input, [_use(target, "msa_a_only", role="group_shared_donor") for target in members],
                                     construct="a_only", construct_id=group_id, server_intake=a_intake)
      a_only_task = builder.inference(
          label=f"{group_id}:A_only_no_template", msa_task=a_msa, msa_key=a_msa_key,
          input_hash_value=input_hash(a_only_input), recycles=10,
          uses=[_use(target, "A_only_no_template", role="group_shared_stock_donor") for target in members],
          oracle=False, partition="retrospective_main")
      a_template = builder.template(
          label=f"{group_id}:A_only_assembly_assets", operation="assembly_only", query=a_only_input,
          fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=cross_pairs,
          uses=[_use(target, "A_only_assembly_template", role="group_shared_donor") for target in members],
          source_run_tasks=[a_only_task])

    mono_sources = []
    source_task_ids = []
    for descriptor in descriptors:
      chain_id = descriptor["label_asym_id"]
      monomer_input = monomer_inputs[chain_id]
      uses = [_use(target, "monomer_no_template", role="mono_slot0_donor", receptor_chain=descriptor["label_asym_id"]) for target in members]
      mono_msa, mono_key = builder.msa(
          monomer_input, [_use(target, "msa_monomer", role="A_chain_donor", receptor_chain=chain_id) for target in members],
          construct="monomer", construct_id=f"{group_id}:{chain_id}", server_intake=mono_intakes.get(chain_id))
      mono_task = builder.inference(
          label=f"{group_id}:monomer_{descriptor['label_asym_id']}", msa_task=mono_msa, msa_key=mono_key,
          input_hash_value=input_hash(monomer_input), recycles=10, uses=uses, oracle=False, partition="retrospective_main")
      mono_sources.append((descriptor, mono_task))
      if mono_task not in source_task_ids:
        source_task_ids.append(mono_task)
    mono_template = builder.template(
        label=f"{group_id}:mono_slot0_assets", operation="mono", query=a_only_input,
        fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=[],
        uses=[_use(target, "mono_slot0", role="shared_intra_chain_templates") for target in members],
        source_run_tasks=source_task_ids)

    if cross_pairs:
      mono_plus_a = builder.template(
          label=f"{group_id}:mono_plus_A_assets", operation="mono_plus", query=a_only_input,
          fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=cross_pairs,
          uses=[_use(target, "mono_plus_A_assets", role="double_slot_open_and_mask_matched") for target in members],
          assembly_template_task=a_template, mono_template_task=mono_template)
      for recipient in members:
        recipient_msa, recipient_key = full_msa[recipient["target_id"]]
        identity_hash = input_hash(full_inputs[recipient["target_id"]])
        assembly_task = builder.inference(
            label=f"{recipient['target_id']}:A_assembly_r10", msa_task=recipient_msa, msa_key=recipient_key,
            input_hash_value=identity_hash, recycles=10, template_task=a_template, policy_variant="open",
            oracle=False, partition="retrospective_main", uses=[_use(recipient, "A_assembly", num_recycles=10,
                                                                       trunk_forwards=11, template_batches=["assembly"])])
        builder.score(label=f"{recipient['target_id']}:score_A_assembly_r10", inference_task=assembly_task, target=recipient,
                      chain_map_path=Path(recipient["_chain_map_path"]), reference=Path(recipient["_reference_path"]),
                      uses=[_use(recipient, "A_assembly", num_recycles=10)], oracle=False, partition="retrospective_main")
      donor_pairs = _ordered_pairs(members)
      for donor in members:
        for recipient in members:
          if donor["target_id"] != recipient["target_id"] and donor["partner_id"] == recipient["partner_id"]:
            builder.exclude("ordered_donor_same_partner_entity", donor_target_id=donor["target_id"],
                            target_id=recipient["target_id"], assembly_group_id=group_id)
      for donor, recipient in donor_pairs:
        pair_use = {"ordered_pair": [donor["target_id"], recipient["target_id"]], "donor_target_id": donor["target_id"]}
        recipient_msa, recipient_key = full_msa[recipient["target_id"]]
        identity_hash = input_hash(full_inputs[recipient["target_id"]])
        exp_template = builder.template(
            label=f"{group_id}:other_exp_cross_{donor['target_id']}", operation="assembly_only", query=full_inputs[donor["target_id"]],
            fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=cross_pairs,
            uses=[_use(recipient, "other_exp_cross", partition="retrospective_holo", **pair_use)],
            experimental_source=Path(donor["_reference_path"]))
        exp_task = builder.inference(
            label=f"{recipient['target_id']}:other_exp_cross_from_{donor['target_id']}", msa_task=recipient_msa,
            msa_key=recipient_key, input_hash_value=identity_hash, recycles=10, template_task=exp_template,
            policy_variant="open", oracle=False, partition="retrospective_holo",
            uses=[_use(recipient, "other_exp_cross", partition="retrospective_holo", **pair_use)],
            donor={"kind": "other_experimental", **pair_use})
        builder.score(label=f"{recipient['target_id']}:score_other_exp_cross_from_{donor['target_id']}", inference_task=exp_task,
                      target=recipient, chain_map_path=Path(recipient["_chain_map_path"]), reference=Path(recipient["_reference_path"]),
                      uses=[_use(recipient, "other_exp_cross", partition="retrospective_holo", **pair_use)], oracle=False, partition="retrospective_holo")
        pred_template = builder.template(
            label=f"{group_id}:other_pred_cross_{donor['target_id']}", operation="assembly_only", query=full_inputs[donor["target_id"]],
            fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=cross_pairs,
            uses=[_use(recipient, "other_pred_cross", **pair_use)], source_run_tasks=[full_tasks[donor["target_id"]]])
        pred_task = builder.inference(
            label=f"{recipient['target_id']}:other_pred_cross_from_{donor['target_id']}", msa_task=recipient_msa,
            msa_key=recipient_key, input_hash_value=identity_hash, recycles=10, template_task=pred_template,
            policy_variant="open", oracle=False, partition="retrospective_main",
            uses=[_use(recipient, "other_pred_cross", **pair_use)],
            donor={"kind": "other_local_no_template_top1", "source_run_task": full_tasks[donor["target_id"]], **pair_use})
        builder.score(label=f"{recipient['target_id']}:score_other_pred_cross_from_{donor['target_id']}", inference_task=pred_task,
                      target=recipient, chain_map_path=Path(recipient["_chain_map_path"]), reference=Path(recipient["_reference_path"]),
                      uses=[_use(recipient, "other_pred_cross", **pair_use)], oracle=False, partition="retrospective_main")
        donor_mono = builder.template(
            label=f"{group_id}:mono_plus_other_pred_{donor['target_id']}_assets", operation="mono_plus", query=a_only_input,
            fixed_chains=fixed_chains, chain_map=chain_map_values, cross_pairs=cross_pairs,
            uses=[_use(recipient, "mono_plus_other_pred_assets", **pair_use)],
            assembly_template_task=pred_template, mono_template_task=mono_template)
        builder._donor_mono[(recipient["target_id"], donor["target_id"])] = donor_mono

    for recipient in members:
      recipient_msa, recipient_key = full_msa[recipient["target_id"]]
      identity_hash = input_hash(full_inputs[recipient["target_id"]])
      for recycles in LOW_RECYCLES:
        mono_task = builder.inference(
            label=f"{recipient['target_id']}:mono_r{recycles}", msa_task=recipient_msa, msa_key=recipient_key,
            input_hash_value=identity_hash, recycles=recycles, template_task=mono_template, policy_variant="as_prepared",
            oracle=False, partition="retrospective_main", uses=[_use(recipient, "mono", num_recycles=recycles,
                                                                       trunk_forwards=recycles + 1,
                                                                       template_slots=list(range(len(fixed_chains))),
                                                                       template_batches=["mono"], mask="intra")])
        builder.score(label=f"{recipient['target_id']}:score_mono_r{recycles}", inference_task=mono_task, target=recipient,
                      chain_map_path=Path(recipient["_chain_map_path"]), reference=Path(recipient["_reference_path"]),
                      uses=[_use(recipient, "mono", num_recycles=recycles)], oracle=False, partition="retrospective_main")
        if not cross_pairs:
          continue
        for condition, variant, mask in (("mono_plus_A", "open", "slot1_cross_open"),
                                         ("mono_plus_A_mask_matched", "slot1_mask_closed", "slot1_cross_closed")):
          task = builder.inference(
              label=f"{recipient['target_id']}:{condition}_r{recycles}", msa_task=recipient_msa, msa_key=recipient_key,
              input_hash_value=identity_hash, recycles=recycles, template_task=mono_plus_a, policy_variant=variant,
              oracle=False, partition="retrospective_main", uses=[_use(recipient, condition, num_recycles=recycles,
                                                                         trunk_forwards=recycles + 1,
                                                                         template_slots=list(range(len(fixed_chains) + 1)),
                                                                         template_batches=["mono", "assembly"], mask=mask,
                                                                         matched_condition="mono_plus_A" if "mask_matched" in condition else "mono_plus_A_mask_matched")])
          builder.score(label=f"{recipient['target_id']}:score_{condition}_r{recycles}", inference_task=task, target=recipient,
                        chain_map_path=Path(recipient["_chain_map_path"]), reference=Path(recipient["_reference_path"]),
                        uses=[_use(recipient, condition, num_recycles=recycles)], oracle=False, partition="retrospective_main")
        for donor in members:
          if donor["target_id"] == recipient["target_id"] or donor["partner_id"] == recipient["partner_id"]:
            continue
          donor_template = builder._donor_mono[(recipient["target_id"], donor["target_id"])]
          for condition, variant, mask in (("mono_plus_other_pred", "open", "slot1_cross_open"),
                                             ("mono_plus_other_pred_mask_matched", "slot1_mask_closed", "slot1_cross_closed")):
            task = builder.inference(
                label=f"{recipient['target_id']}:{condition}_from_{donor['target_id']}_r{recycles}", msa_task=recipient_msa,
                msa_key=recipient_key, input_hash_value=identity_hash, recycles=recycles, template_task=donor_template,
                policy_variant=variant, oracle=False, partition="retrospective_main",
                uses=[_use(recipient, condition, num_recycles=recycles, trunk_forwards=recycles + 1,
                           template_slots=list(range(len(fixed_chains) + 1)),
                           template_batches=["mono", "assembly"], mask=mask, donor_target_id=donor["target_id"],
                           matched_condition="mono_plus_other_pred" if "mask_matched" in condition else "mono_plus_other_pred_mask_matched")])
            builder.score(label=f"{recipient['target_id']}:score_{condition}_from_{donor['target_id']}_r{recycles}", inference_task=task,
                          target=recipient, chain_map_path=Path(recipient["_chain_map_path"]), reference=Path(recipient["_reference_path"]),
                          uses=[_use(recipient, condition, num_recycles=recycles, donor_target_id=donor["target_id"])], oracle=False, partition="retrospective_main")
  return builder.result()


class Ledger:
  def __init__(self, path: Path):
    self.path = path
    self.connection = sqlite3.connect(path, timeout=30, isolation_level=None)
    self.connection.row_factory = sqlite3.Row
    self.connection.execute("PRAGMA journal_mode=WAL")
    self.connection.execute("PRAGMA synchronous=FULL")
    self.connection.execute("PRAGMA foreign_keys=ON")
    self.connection.executescript("""
      CREATE TABLE IF NOT EXISTS runs (
        run_key TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
        input_hash TEXT NOT NULL, output_hash TEXT, output_dir TEXT, pid INTEGER,
        job_id TEXT, attempt_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, metadata_json TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS attempts (
        run_key TEXT NOT NULL REFERENCES runs(run_key), attempt_no INTEGER NOT NULL,
        status TEXT NOT NULL, input_hash TEXT NOT NULL, output_hash TEXT,
        output_dir TEXT NOT NULL, log_path TEXT NOT NULL, command_json TEXT,
        exit_code INTEGER, pid INTEGER, started_at TEXT NOT NULL, finished_at TEXT,
        wall_seconds REAL, error TEXT, PRIMARY KEY(run_key, attempt_no));
      CREATE TABLE IF NOT EXISTS tasks (
        task_id TEXT PRIMARY KEY, run_key TEXT REFERENCES runs(run_key), payload_json TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS tasks_run_key ON tasks(run_key);
      CREATE INDEX IF NOT EXISTS attempts_run_key ON attempts(run_key);
    """)

  def close(self) -> None:
    self.connection.close()

  @contextlib.contextmanager
  def transaction(self):
    self.connection.execute("BEGIN IMMEDIATE")
    try:
      yield
    except BaseException:
      self.connection.execute("ROLLBACK")
      raise
    else:
      self.connection.execute("COMMIT")

  def _ensure_run_locked(self, run_key: str, kind: str, input_hash_value: str) -> None:
    row = self.connection.execute("SELECT * FROM runs WHERE run_key=?", (run_key,)).fetchone()
    if row is None:
      now = utc_now()
      self.connection.execute(
          "INSERT INTO runs(run_key,kind,status,input_hash,created_at,updated_at,metadata_json) VALUES(?,?,'pending',?,?,?,?)",
          (run_key, kind, input_hash_value, now, now, "{}"))
    elif row["kind"] != kind or row["input_hash"] != input_hash_value:
      raise ValueError(f"Run key collision with different kind/input: {run_key}")

  def sync_plan(self, plan: Mapping[str, Any]) -> None:
    with self.transaction():
      effective = []
      for original in plan["tasks"]:
        task = dict(original)
        existing = self.connection.execute("SELECT run_key,payload_json FROM tasks WHERE task_id=?", (task["task_id"],)).fetchone()
        if existing is not None and existing["run_key"] and not task.get("run_key"):
          task = json.loads(existing["payload_json"])
        effective.append(task)
        if task.get("run_key"):
          self._ensure_run_locked(task["run_key"], task["kind"], task["input_hash"])
      for task in effective:
        self.connection.execute(
            "INSERT INTO tasks(task_id,run_key,payload_json) VALUES(?,?,?) ON CONFLICT(task_id) DO UPDATE SET run_key=excluded.run_key,payload_json=excluded.payload_json",
            (task["task_id"], task.get("run_key"), canonical_json(task)))

  def assign(self, task_id: str, run_key: str, kind: str, input_hash_value: str, payload: Mapping[str, Any]) -> None:
    with self.transaction():
      self._ensure_run_locked(run_key, kind, input_hash_value)
      self.connection.execute("UPDATE tasks SET run_key=?,payload_json=? WHERE task_id=?", (run_key, canonical_json(payload), task_id))

  def update_task(self, task_id: str, payload: Mapping[str, Any]) -> None:
    with self.transaction():
      self.connection.execute("UPDATE tasks SET payload_json=? WHERE task_id=?", (canonical_json(payload), task_id))

  def task(self, task_id: str) -> dict[str, Any] | None:
    row = self.connection.execute("SELECT payload_json FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    return json.loads(row["payload_json"]) if row else None

  def tasks(self) -> list[dict[str, Any]]:
    return [json.loads(row["payload_json"]) for row in self.connection.execute("SELECT payload_json FROM tasks ORDER BY task_id")]

  def run(self, run_key: str) -> sqlite3.Row | None:
    return self.connection.execute("SELECT * FROM runs WHERE run_key=?", (run_key,)).fetchone()

  def runs(self) -> list[sqlite3.Row]:
    return list(self.connection.execute("SELECT * FROM runs ORDER BY run_key"))

  def attempts(self, run_key: str) -> list[sqlite3.Row]:
    return list(self.connection.execute("SELECT * FROM attempts WHERE run_key=? ORDER BY attempt_no", (run_key,)))

  @staticmethod
  def process_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
      return False
    try:
      os.kill(pid, 0)
    except ProcessLookupError:
      return False
    except PermissionError:
      return True
    return True

  def claim(self, run_key: str) -> dict[str, Any] | None:
    with self.transaction():
      row = self.connection.execute("SELECT * FROM runs WHERE run_key=?", (run_key,)).fetchone()
      if row is None:
        raise KeyError(run_key)
      if row["status"] in {"succeeded", "blocked"}:
        return None
      if row["status"] == "running":
        latest = self.connection.execute("SELECT * FROM attempts WHERE run_key=? ORDER BY attempt_no DESC LIMIT 1", (run_key,)).fetchone()
        if latest is not None and self.process_alive(latest["pid"]):
          return None
        if latest is not None:
          self.connection.execute(
              "UPDATE attempts SET status='interrupted',finished_at=?,error='process_no_longer_active' WHERE run_key=? AND attempt_no=? AND status='running'",
              (utc_now(), run_key, latest["attempt_no"]))
      attempt_no = int(row["attempt_count"]) + 1
      now = utc_now()
      output_dir = self.path.parent / "runs" / short_id(run_key) / f"attempt-{attempt_no:04d}"
      output_dir.mkdir(parents=True, exist_ok=False)
      log_path = output_dir / "process.log"
      self.connection.execute(
          "INSERT INTO attempts(run_key,attempt_no,status,input_hash,output_dir,log_path,pid,started_at) VALUES(?,?,'running',?,?,?,?,?)",
          (run_key, attempt_no, row["input_hash"], str(output_dir), str(log_path), os.getpid(), now))
      self.connection.execute(
          "UPDATE runs SET status='running',attempt_count=?,pid=?,output_dir=?,updated_at=? WHERE run_key=?",
          (attempt_no, os.getpid(), str(output_dir), now, run_key))
      return {"attempt_no": attempt_no, "output_dir": output_dir, "log_path": log_path}

  def set_attempt_pid(self, run_key: str, attempt_no: int, pid: int) -> None:
    with self.transaction():
      self.connection.execute("UPDATE attempts SET pid=? WHERE run_key=? AND attempt_no=?", (pid, run_key, attempt_no))
      self.connection.execute("UPDATE runs SET pid=?,updated_at=? WHERE run_key=?", (pid, utc_now(), run_key))

  def finish(self, run_key: str, attempt_no: int, *, exit_code: int, output_hash: str | None,
             error: str | None = None, wall_seconds: float | None = None, command: list[str] | None = None) -> None:
    status = "succeeded" if exit_code == 0 and output_hash else "failed"
    with self.transaction():
      now = utc_now()
      self.connection.execute(
          "UPDATE attempts SET status=?,exit_code=?,output_hash=?,finished_at=?,wall_seconds=?,error=?,command_json=? WHERE run_key=? AND attempt_no=?",
          (status, exit_code, output_hash, now, wall_seconds, error, canonical_json(command or []), run_key, attempt_no))
      self.connection.execute("UPDATE runs SET status=?,output_hash=?,pid=NULL,job_id=NULL,updated_at=? WHERE run_key=?",
                              (status, output_hash, now, run_key))

  def set_status(self, run_key: str, status: str, error: str | None = None) -> None:
    if status not in {"pending", "failed", "blocked"}:
      raise ValueError(f"Unsupported explicit status: {status}")
    with self.transaction():
      self.connection.execute("UPDATE runs SET status=?,pid=NULL,job_id=NULL,updated_at=? WHERE run_key=?", (status, utc_now(), run_key))
      if error:
        self.connection.execute(
            "UPDATE attempts SET error=?,finished_at=COALESCE(finished_at,?) WHERE run_key=? AND attempt_no=(SELECT MAX(attempt_no) FROM attempts WHERE run_key=?)",
            (error, utc_now(), run_key, run_key))


def ranking_samples(output_dir: Path, expected_samples: int = SAMPLES) -> list[dict[str, Any]]:
  ranking_files = list(output_dir.glob("*_ranking_scores.csv"))
  if len(ranking_files) != 1:
    raise ValueError(f"Expected one ranking CSV under {output_dir}, found {len(ranking_files)}")
  with ranking_files[0].open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
  if len(rows) != expected_samples:
    raise ValueError(f"Expected {expected_samples} ranked samples, found {len(rows)} in {ranking_files[0]}")
  samples = []
  for row in rows:
    sample, seed = int(row["sample"]), int(row["seed"])
    score = float(row["ranking_score"])
    if seed != SEED or not math.isfinite(score):
      raise ValueError(f"Invalid seed or non-finite ranking score in {ranking_files[0]}")
    samples.append({"sample_id": sample, "ranking_score": score})
  if {row["sample_id"] for row in samples} != set(range(expected_samples)):
    raise ValueError(f"Sample IDs are not exactly 0..{expected_samples - 1} in {ranking_files[0]}")
  return sorted(samples, key=lambda row: (-row["ranking_score"], row["sample_id"]))


def selected_model(output_dir: Path) -> tuple[dict[str, Any], Path, Path, Path]:
  selected = ranking_samples(output_dir)[0]
  sample = selected["sample_id"]
  sample_dirs = list(output_dir.glob(f"seed-{SEED}_sample-{sample}"))
  if len(sample_dirs) != 1 or not sample_dirs[0].is_dir():
    raise ValueError(f"Missing sample directory for seed {SEED}, sample {sample}")
  sample_dir = sample_dirs[0]
  models = list(sample_dir.glob("*_model.cif"))
  summaries = list(sample_dir.glob("*_summary_confidences.json"))
  confidences = [path for path in sample_dir.glob("*_confidences.json") if not path.name.endswith("_summary_confidences.json")]
  if not (len(models) == len(summaries) == len(confidences) == 1):
    raise ValueError(f"Expected one model, summary, and full-confidence file in {sample_dir}")
  for ranked in ranking_samples(output_dir):
    directory = output_dir / f"seed-{SEED}_sample-{ranked['sample_id']}"
    paths = list(directory.glob("*_summary_confidences.json"))
    if len(paths) != 1:
      raise ValueError(f"Expected one summary for sample {ranked['sample_id']}")
    score = read_json(paths[0]).get("ranking_score")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or float(score) != ranked["ranking_score"]:
      raise ValueError(f"Ranking CSV and summary disagree for sample {ranked['sample_id']}")
  return selected, models[0], summaries[0], confidences[0]


def _required_inference_files(output_dir: Path, name: str) -> list[Path]:
  data = list(output_dir.glob("*_data.json"))
  if len(data) != 1:
    raise ValueError(f"Expected one resolved data JSON under {output_dir}")
  files = [data[0], *output_dir.glob("*_ranking_scores.csv")]
  for sample in range(SAMPLES):
    sample_dir = output_dir / f"seed-{SEED}_sample-{sample}"
    for suffix in ("model.cif", "confidences.json", "summary_confidences.json"):
      path = sample_dir / f"{name}_seed-{SEED}_sample-{sample}_{suffix}"
      if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty inference artifact: {path}")
      files.append(path)
  return files


def msa_files(data_path: Path, *, require_paired: bool = False) -> list[Path]:
  value = read_json(data_path)
  files = []
  protein_count = 0
  for entry in value.get("sequences", []):
    protein = entry.get("protein")
    if protein is None:
      continue
    protein_count += 1
    if protein.get("templates") != []:
      raise ValueError(f"MSA input acquired automatic templates: {data_path}")
    found = False
    for key in ("unpairedMsaPath", "pairedMsaPath"):
      if protein.get(key):
        path = resolved_path(protein[key], data_path.parent)
        if not path.is_file() or path.stat().st_size == 0:
          raise ValueError(f"Missing MSA artifact {path} referenced by {data_path}")
        files.append(path)
        found = True
      elif require_paired:
        raise ValueError(f"Protein chain {protein.get('id')} lacks {key} in {data_path}")
    if not found:
      raise ValueError(f"Protein chain {protein.get('id')} has no generated A3M paths in {data_path}")
  if not protein_count:
    raise ValueError(f"No protein chains in {data_path}")
  return sorted(set(files))


def msa_content_hash(attempt_dir: Path) -> str:
  data = list((attempt_dir / "af3").glob("*_data.json"))
  if len(data) != 1:
    raise ValueError(f"Expected one produced MSA data JSON in {attempt_dir}")
  value = read_json(data[0])
  value.pop("name", None)
  for entry in value.get("sequences", []):
    protein = entry.get("protein")
    if protein is None:
      continue
    for key in ("unpairedMsaPath", "pairedMsaPath"):
      if protein.get(key):
        protein[key] = file_digest(resolved_path(protein[key], data[0].parent))
  return digest_object(value)


def template_files(policy_path: Path) -> list[Path]:
  policy = read_json(policy_path)
  if policy.get("schema") != POLICY_SCHEMA:
    raise ValueError(f"Unexpected template policy schema: {policy_path}")
  files = []
  for slot in policy.get("slots", []):
    if not slot.get("geometry_valid"):
      raise ValueError(f"Geometry-invalid template slot in {policy_path}")
    for value in slot.get("templates_by_chain", {}).values():
      path = resolved_path(value, policy_path.parent)
      if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing template asset {path} referenced by {policy_path}")
      if slot.get("source") == "assembly":
        from af3_assembly_dataset_lib import read_atoms
        atoms = read_atoms(path)
        donor_chains = set(slot.get("chain_map", {}).values())
        extra_chains = {atom.label_asym_id for atom in atoms} - donor_chains
        if extra_chains:
          raise ValueError(f"Assembly donor contains non-receptor coordinates for chains {sorted(extra_chains)}: {path}")
      files.append(path)
  if not files:
    raise ValueError(f"Template policy has no physical assets: {policy_path}")
  return sorted(set(files))


def artifact_paths(task: Mapping[str, Any], attempt_dir: Path) -> list[Path]:
  kind = task["kind"]
  if kind == "msa":
    data = list((attempt_dir / "af3").glob("*_data.json"))
    if len(data) != 1:
      raise ValueError("Expected one MSA data JSON")
    if task["core"].get("strategy") == "server_export":
      return [attempt_dir / "run_config.json", attempt_dir / "input.json",
              attempt_dir / "msa_provenance.json", data[0], *msa_files(data[0], require_paired=True)]
    return [attempt_dir / "run_config.json", attempt_dir / "dispatch.json", data[0], *msa_files(data[0])]
  if kind == "inference":
    name = read_json(attempt_dir / "input.json")["name"]
    return [attempt_dir / "run_config.json", attempt_dir / "input.json", attempt_dir / "dispatch.json",
            attempt_dir / "runtime_evidence.json",
            *_required_inference_files(attempt_dir / "af3", name)]
  if kind == "template":
    policy_path = attempt_dir / "template" / "policy.json"
    return [attempt_dir / "run_config.json", policy_path, *template_files(policy_path)]
  if kind in {"score", "score_self_check"}:
    output = attempt_dir / "score" / "output.json"
    if not output.is_file():
      raise ValueError(f"Missing scoring output {output}")
    value = read_json(output)
    if value.get("status") != "ok":
      raise ValueError(f"Scoring did not complete successfully: {value.get('status')}")
    if kind == "score" and len(value.get("all_samples", [])) != SAMPLES:
      raise ValueError("Scoring output does not contain exactly five samples")
    if kind == "score_self_check" and not value.get("self_check", {}).get("passed"):
      raise ValueError("Reference self-check did not pass")
    return [attempt_dir / "run_config.json", output]
  raise ValueError(f"Unsupported task kind: {kind}")


def artifact_manifest(task: Mapping[str, Any], attempt_dir: Path) -> dict[str, Any]:
  entries = [{"path": str(path.resolve()), "sha256": file_digest(path), "bytes": path.stat().st_size}
             for path in artifact_paths(task, attempt_dir)]
  inference = None
  if task["kind"] == "inference":
    selected, model, summary, confidence = selected_model(attempt_dir / "af3")
    token_count = len(read_json(confidence).get("token_chain_ids", []))
    if token_count <= 0:
      raise ValueError("Full-confidence artifact has no token_chain_ids")
    buckets = task.get("buckets") or []
    index = bisect.bisect_left(buckets, token_count)
    bucket = buckets[index] if index < len(buckets) else token_count
    log_path = attempt_dir / "process.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    observed = re.search(r"Got bucket size (\d+) for input with (\d+) tokens", log_text)
    if observed and (int(observed.group(1)), int(observed.group(2))) != (bucket, token_count):
      raise ValueError("Runtime bucket log disagrees with artifact-derived token count/bucket")
    inference = {"actual_tokens": token_count, "actual_padding_bucket": bucket,
                 "bucket_source": "runtime_log" if observed else "derived_from_artifact_tokens_and_af3_bucket_rule",
                 "selected_sample_id": selected["sample_id"], "selected_model_path": str(model.resolve()),
                 "selected_summary_path": str(summary.resolve())}
  return {"schema": "af3.assembly_artifacts/v1", "kind": task["kind"], "files": entries,
          "output_hash": digest_object({"kind": task["kind"], "artifacts": entries}), "inference": inference}


def verify_artifacts(task: Mapping[str, Any], run: Mapping[str, Any]) -> tuple[bool, str | None, dict[str, Any] | None]:
  if not run["output_dir"]:
    return False, "run_has_no_output_dir", None
  attempt_dir = Path(run["output_dir"])
  manifest_path = attempt_dir / "artifacts.json"
  if not manifest_path.is_file():
    return False, "missing_artifact_manifest", None
  try:
    manifest = read_json(manifest_path)
    if manifest.get("output_hash") != run["output_hash"]:
      return False, "artifact_manifest_hash_mismatch", None
    for entry in manifest.get("files", []):
      path = Path(entry["path"])
      if not path.is_file() or file_digest(path) != entry["sha256"]:
        return False, f"artifact_missing_or_changed:{path}", None
    current = artifact_manifest(task, attempt_dir)
    if current["output_hash"] != run["output_hash"]:
      return False, "artifact_set_or_content_changed", None
    return True, None, current
  except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
    return False, f"artifact_validation_failed:{error}", None


def reconcile(ledger: Ledger) -> dict[str, Any]:
  changes = []
  tasks_by_key: dict[str, list[dict[str, Any]]] = {}
  for task in ledger.tasks():
    if task.get("run_key"):
      tasks_by_key.setdefault(task["run_key"], []).append(task)
  for run in ledger.runs():
    task = tasks_by_key.get(run["run_key"], [None])[0]
    if task is None:
      continue
    valid, reason, _ = verify_artifacts(task, run) if run["output_hash"] else (False, "no_output_hash", None)
    attempts = ledger.attempts(run["run_key"])
    latest = attempts[-1] if attempts else None
    if run["status"] == "succeeded":
      if not valid:
        ledger.set_status(run["run_key"], "failed", f"artifact_recheck_failed:{reason}")
        changes.append({"run_key": run["run_key"], "action": "succeeded_to_failed", "reason": reason})
      continue
    if run["status"] == "running" and latest is not None and ledger.process_alive(latest["pid"]):
      continue
    if run["status"] == "running" and latest is not None:
      ledger.connection.execute(
          "UPDATE attempts SET status='interrupted',finished_at=COALESCE(finished_at,?),error='process_no_longer_active' WHERE run_key=? AND attempt_no=?",
          (utc_now(), run["run_key"], latest["attempt_no"]))
    if latest is not None and latest["exit_code"] == 0 and valid:
      ledger.connection.execute("UPDATE runs SET status='succeeded',pid=NULL,updated_at=? WHERE run_key=?", (utc_now(), run["run_key"]))
      changes.append({"run_key": run["run_key"], "action": "artifact_reconciled_succeeded"})
    elif valid:
      ledger.set_status(run["run_key"], "blocked", "complete_artifacts_but_exit_status_not_recorded")
      changes.append({"run_key": run["run_key"], "action": "blocked_exit_status_unknown"})
    elif run["status"] == "running":
      ledger.set_status(run["run_key"], "pending", "interrupted_run_may_retry_same_key")
      changes.append({"run_key": run["run_key"], "action": "running_to_pending"})
  return {"schema": "af3.assembly_reconcile/v1", "changes": changes}


def policy_fingerprint(policy_path: Path) -> dict[str, Any]:
  policy = read_json(policy_path)
  slots = []
  for slot in sorted(policy.get("slots", []), key=lambda row: row["slot"]):
    assets = {chain: file_digest(resolved_path(value, policy_path.parent))
              for chain, value in sorted(slot.get("templates_by_chain", {}).items())}
    slots.append({"slot": slot["slot"], "source": slot["source"], "chains": slot["chains"],
                  "chain_map": slot.get("chain_map", {}), "query_to_template": slot.get("query_to_template", {}),
                  "allowed_cross_chain_groups": slot.get("allowed_cross_chain_groups", []),
                  "geometry_valid": slot.get("geometry_valid"), "assets_sha256": assets})
  return {"mode": policy["mode"], "independent_template_copies": policy["independent_template_copies"],
          "fixed_chains": policy["fixed_chains"], "slots": slots,
          "allowed_cross_chain_groups": policy.get("allowed_cross_chain_groups", [])}
