#!/usr/bin/env python3
"""Command-line wrapper for the frozen AF3 assembly-template experiment DAG."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from af3_assembly_plan_lib import (  # noqa: E402
    PLAN_SCHEMA, SAMPLES, SEED, Ledger, artifact_manifest, build_plan,
    canonical_json, digest_object, file_digest, policy_fingerprint,
    read_json, msa_content_hash, msa_files, reconcile, relative_path, resolved_path, selected_model, short_id, tree_digest,
    utc_now, verify_artifacts, write_json,
)
from af3_assembly_msa_intake import revalidate_intake_record  # noqa: E402

DEFAULT_LAUNCHER = WORKTREE / "scripts" / "run_af3_grid_triattn_a100.py"
DEFAULT_ADAPTER = WORKTREE / "scripts" / "run_af3_assembly_adapter.py"
DEFAULT_BASELINE = WORKTREE / "run_alphafold.py"
DEFAULT_TEMPLATE_PREP = WORKTREE / "scripts" / "prepare_af3_assembly_templates.py"
DEFAULT_SCORER = WORKTREE / "scripts" / "score_af3_assembly.py"
DEFAULT_BUCKETS = [128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120]


def parser() -> argparse.ArgumentParser:
  result = argparse.ArgumentParser(description=__doc__)
  subparsers = result.add_subparsers(dest="command", required=True)
  plan = subparsers.add_parser("plan", help="Build the complete DAG and frozen manifest references")
  execute = subparsers.add_parser("execute", help="Materialize and run ready tasks locally through the launcher")
  execute.add_argument("--retry-failed", action="store_true", help="Explicitly retry failed keys in this invocation")
  reconcile_parser = subparsers.add_parser("reconcile", help="Verify artifacts and recover interrupted bookkeeping")
  status = subparsers.add_parser("status", help="Write ledger, artifact, and cost-association reports")
  for subparser in (plan, execute, reconcile_parser, status):
    subparser.add_argument("--data-root", type=Path, default=None)
    subparser.add_argument("--run-root", type=Path, required=True)
    subparser.add_argument("--max-tasks", type=int, default=0, help="Maximum new submissions; zero means unlimited")
    subparser.add_argument("--dry-run", action="store_true", help="Resolve/materialize only; do not launch processes")
  plan.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
  plan.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
  plan.add_argument("--template-prep", type=Path, default=DEFAULT_TEMPLATE_PREP)
  plan.add_argument("--scorer", type=Path, default=DEFAULT_SCORER)
  plan.add_argument("--af3-python", default=sys.executable)
  plan.add_argument("--model-dir", type=Path)
  plan.add_argument("--db-dir", type=Path)
  plan.add_argument("--weights-manifest", type=Path)
  plan.add_argument("--database-manifest", type=Path)
  plan.add_argument("--gpu", help="Execution GPU identity included in content keys")
  plan.add_argument("--jax-version", help="JAX version included in content keys")
  plan.add_argument("--dockq-executable", type=Path)
  plan.add_argument("--expected-dockq-version", default=None,
                    help="Exact full DockQ version required before scoring; never inferred during planning")
  plan.add_argument("--msa-source", choices=("server_export", "local"), default="server_export",
                    help="Frozen AlphaFold Server exports (required default) or the explicit legacy local pipeline")
  plan.add_argument("--msa-manifest", type=Path,
                    help="Frozen af3.assembly_server_msa_intake/v1 JSON; required for server_export")
  plan.add_argument("--buckets", default=",".join(map(str, DEFAULT_BUCKETS)))
  return result


def _key_environment(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
  if args.msa_source == "server_export" and args.msa_manifest is None:
    raise ValueError("--msa-source server_export requires --msa-manifest")
  if args.msa_source == "local" and args.msa_manifest is not None:
    raise ValueError("--msa-manifest is only valid with --msa-source server_export")
  code = {}
  for label, path in (("launcher", args.launcher), ("adapter", args.adapter), ("template_prep", args.template_prep),
                      ("scorer", args.scorer), ("baseline", DEFAULT_BASELINE), ("orchestrator", Path(__file__)),
                      ("plan_library", Path(__file__).with_name("af3_assembly_plan_lib.py")),
                      ("scoring_library", Path(__file__).with_name("af3_assembly_dataset_lib.py")),
                      ("msa_intake", Path(__file__).with_name("af3_assembly_msa_intake.py")),
                      ("adapter_runtime", WORKTREE / "src" / "alphafold3" / "model" / "assembly_templates.py"),
                      ("adapter_masks", WORKTREE / "src" / "alphafold3" / "model" / "assembly_template_masks.py")):
    code[label] = file_digest(path)
  weights = file_digest(args.weights_manifest) if args.weights_manifest else None
  database = file_digest(args.database_manifest) if args.database_manifest else None
  if args.model_dir and weights is None:
    weights = tree_digest(args.model_dir)["sha256"]
  if args.db_dir and database is None:
    versions = args.db_dir / "versions.json"
    database = file_digest(versions) if versions.is_file() else None
  database_required = args.msa_source == "local"
  sealed = bool(weights and args.gpu and args.jax_version and args.model_dir
                and ((database and args.db_dir) if database_required else True))
  environment = {"code": code, "weights_manifest_sha256": weights, "database_manifest_sha256": database,
                 "gpu": args.gpu or "unsealed", "jax_version": args.jax_version or "unsealed", "sealed": sealed}
  if args.msa_source == "server_export":
    environment["server_msa_manifest_sha256"] = file_digest(args.msa_manifest)
  config = {
      "launcher": str(args.launcher.resolve()), "adapter": str(args.adapter.resolve()),
      "template_prep": str(args.template_prep.resolve()), "scorer": str(args.scorer.resolve()),
      "af3_python": str(Path(args.af3_python).resolve()), "baseline": str(DEFAULT_BASELINE),
      "model_dir": str(args.model_dir.resolve()) if args.model_dir else None,
      "db_dir": str(args.db_dir.resolve()) if args.db_dir else None,
      "database_identity_required": database_required,
      "gpu": args.gpu, "jax_version": args.jax_version, "buckets": [int(value) for value in args.buckets.split(",") if value],
      "flash_attention_implementation": "triton",
      "backend": "stock_attention_launcher_mode_off", "seed": SEED, "samples": SAMPLES,
      "data_pipeline": {"run_data_pipeline": True, "run_inference": False, "automatic_templates": False},
      "msa": {"source": args.msa_source,
              "manifest": str(args.msa_manifest.resolve()) if args.msa_manifest is not None else None},
      "scoring": {"dockq_executable": str(args.dockq_executable.resolve()) if args.dockq_executable else None,
                  "expected_dockq_version": (args.expected_dockq_version or "").strip() or None,
                  "selection": "ranking_score_desc_sample_id_asc"},
  }
  scoring_blockers = []
  if not config["scoring"]["dockq_executable"]:
    scoring_blockers.append("dockq_executable_required")
  if not config["scoring"]["expected_dockq_version"]:
    scoring_blockers.append("exact_full_dockq_version_required")
  elif not re.fullmatch(r"\d+\.\d+\.\d+(?:[0-9A-Za-z.]+)?", config["scoring"]["expected_dockq_version"]):
    scoring_blockers.append("exact_full_dockq_version_required")
  if scoring_blockers:
    config["scoring_execution_blocker"] = "+".join(scoring_blockers)
  if not sealed:
    config["execution_blocker"] = "sealed_weights_database_gpu_and_jax_identity_required_for_model_execution"
  return environment, config


def _write_input(path: Path, value: Mapping[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def _task_by_label(tasks: list[dict[str, Any]], label: str) -> dict[str, Any]:
  return next(task for task in tasks if task.get("label") == label)


def _successful_run(ledger: Ledger, task: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
  if not task.get("run_key"):
    raise ValueError(f"Task has no resolved key: {task['label']}")
  run = ledger.run(task["run_key"])
  if run is None or run["status"] != "succeeded":
    raise ValueError(f"Dependency is not succeeded: {task['label']}")
  valid, reason, _ = verify_artifacts(task, run)
  if not valid:
    raise ValueError(f"Dependency artifacts invalid for {task['label']}: {reason}")
  return dict(run), Path(run["output_dir"])


def _data_json(attempt_dir: Path) -> Path:
  paths = list((attempt_dir / "af3").glob("*_data.json"))
  if len(paths) != 1:
    raise ValueError(f"Expected one data JSON in {attempt_dir}")
  return paths[0]


def _apply_policy_variant(policy: dict[str, Any], variant: str) -> dict[str, Any]:
  value = json.loads(json.dumps(policy))
  if variant == "slot1_mask_closed":
    value["mode"] = "cross"
    value["allowed_cross_chain_groups"] = []
    for slot in value.get("slots", []):
      if slot.get("source") == "assembly":
        slot["allowed_cross_chain_groups"] = []
  elif variant not in {"open", "as_prepared"}:
    raise ValueError(f"Unsupported policy variant: {variant}")
  return value


def _resolved_policy(task: Mapping[str, Any], ledger: Ledger) -> tuple[Path, dict[str, Any]]:
  template_task_id = task["core"].get("template_task")
  if not template_task_id:
    raise ValueError("Inference has no template task")
  template_task = ledger.task(template_task_id)
  _, attempt_dir = _successful_run(ledger, template_task)
  path = attempt_dir / "template" / "policy.json"
  policy = _apply_policy_variant(read_json(path), task["core"]["policy_variant"])
  return path, policy


def _resolve_task(task: dict[str, Any], ledger: Ledger, plan: Mapping[str, Any]) -> bool:
  if task.get("run_key"):
    return False
  dependencies = [ledger.task(value) for value in task["dependencies"]]
  if any(dependency is None or not dependency.get("run_key") or (ledger.run(dependency["run_key"]) or {"status": None})["status"] != "succeeded" for dependency in dependencies):
    return False
  kind = task["kind"]
  if kind == "template":
    source = task["core"]["source"]
    source_digests = []
    if source["kind"] == "experimental":
      path = Path(task["experimental_source"])
      source_digests.append(file_digest(path))
    else:
      for source_task_id in source["run_tasks"]:
        source_task = ledger.task(source_task_id)
        _, attempt_dir = _successful_run(ledger, source_task)
        _, model, _, _ = selected_model(attempt_dir / "af3")
        source_digests.append(file_digest(model))
    upstream = {}
    for field in ("assembly_template_task", "mono_template_task"):
      if task["core"].get(field):
        upstream_task = ledger.task(task["core"][field])
        _, attempt_dir = _successful_run(ledger, upstream_task)
        upstream[field] = policy_fingerprint(attempt_dir / "template" / "policy.json")
    core = {key: value for key, value in task["core"].items() if key not in {"source", "assembly_template_task", "mono_template_task"}}
    material = {"kind": "template", "core": core, "source_sha256": source_digests, "upstream": upstream}
    run_key = digest_object(material)
    task["run_key"] = run_key
    task["input_hash"] = digest_object({"source": source_digests, "query_hash": task["core"]["query_hash"], "operation": task["core"]["operation"]})
    ledger.assign(task["task_id"], run_key, "template", task["input_hash"], task)
    return True
  if kind == "inference":
    msa_task = next(ledger.task(task_id) for task_id in task["dependencies"] if ledger.task(task_id)["kind"] == "msa")
    _, msa_attempt = _successful_run(ledger, msa_task)
    produced_msa_hash = msa_content_hash(msa_attempt)
    if not task["core"].get("template_task"):
      material = {"kind": "inference", "input_hash": task["core"]["input_hash"], "msa_content_sha256": produced_msa_hash,
                  "templates": None, "seed": SEED, "samples": SAMPLES, "num_recycles": task["core"]["num_recycles"],
                  "trunk_forwards": task["core"]["trunk_forwards"], "backend": task["core"]["backend"], "environment": plan["key_environment"]}
      task["run_key"] = digest_object(material)
      task["input_hash"] = digest_object({"input_hash": task["core"]["input_hash"], "msa_content_sha256": produced_msa_hash})
      task["content_resolved"] = True
      ledger.assign(task["task_id"], task["run_key"], "inference", task["input_hash"], task)
      return True
    _, policy = _resolved_policy(task, ledger)
    # Fingerprint the variant directly, without path names or donor PDB IDs.
    fingerprint = {"mode": policy["mode"], "independent_template_copies": policy["independent_template_copies"],
                   "fixed_chains": policy["fixed_chains"], "allowed_cross_chain_groups": policy.get("allowed_cross_chain_groups", [])}
    slots = []
    for slot in sorted(policy.get("slots", []), key=lambda row: row["slot"]):
      base_slot = next(row for row in read_json(_resolved_policy(task, ledger)[0]).get("slots", []) if row["slot"] == slot["slot"])
      assets = {chain: file_digest(resolved_path(value, _resolved_policy(task, ledger)[0].parent))
                for chain, value in base_slot["templates_by_chain"].items()}
      slots.append({"slot": slot["slot"], "source": slot["source"], "chains": slot["chains"],
                    "chain_map": slot.get("chain_map", {}), "query_to_template": slot.get("query_to_template", {}),
                    "allowed_cross_chain_groups": slot.get("allowed_cross_chain_groups", []), "assets_sha256": assets})
    fingerprint["slots"] = slots
    material = {"kind": "inference", "input_hash": task["core"]["input_hash"], "msa_content_sha256": produced_msa_hash,
                "templates": fingerprint, "seed": SEED, "samples": SAMPLES, "num_recycles": task["core"]["num_recycles"],
                "trunk_forwards": task["core"]["trunk_forwards"], "backend": task["core"]["backend"],
                "environment": plan["key_environment"]}
    task["run_key"] = digest_object(material)
    task["input_hash"] = digest_object({"templates": fingerprint, "input_hash": task["core"]["input_hash"], "msa_content_sha256": produced_msa_hash})
    task["content_resolved"] = True
    ledger.assign(task["task_id"], task["run_key"], "inference", task["input_hash"], task)
    return True
  if kind == "score":
    inference_task = ledger.task(task["inference_task"])
    _, attempt_dir = _successful_run(ledger, inference_task)
    _, model, _, _ = selected_model(attempt_dir / "af3")
    core = {key: value for key, value in task["core"].items() if key not in {"inference_task", "target_id"}}
    model_hashes = {}
    for sample in range(SAMPLES):
      paths = list((attempt_dir / "af3" / f"seed-{SEED}_sample-{sample}").glob("*_model.cif"))
      if len(paths) != 1:
        raise ValueError(f"Cannot fingerprint scoring model for sample {sample}")
      model_hashes[str(sample)] = file_digest(paths[0])
    ranking = list((attempt_dir / "af3").glob("*_ranking_scores.csv"))
    if len(ranking) != 1:
      raise ValueError("Cannot fingerprint scoring ranking CSV")
    scoring_artifacts = {"models_sha256": model_hashes, "ranking_sha256": file_digest(ranking[0]), "selected_model_sha256": file_digest(model)}
    material = {"kind": "score", "core": core, "scoring_artifacts": scoring_artifacts, "environment": plan["key_environment"]}
    task["run_key"] = digest_object(material)
    task["input_hash"] = digest_object({"core": core, "scoring_artifacts": scoring_artifacts})
    ledger.assign(task["task_id"], task["run_key"], "score", task["input_hash"], task)
    return True
  return False


def _resolve_all(ledger: Ledger, plan: Mapping[str, Any]) -> int:
  changes = 0
  while True:
    round_changes = 0
    for task in ledger.tasks():
      try:
        round_changes += int(_resolve_task(task, ledger, plan))
      except (OSError, ValueError, KeyError, TypeError) as error:
        task["resolution_error"] = str(error)
        ledger.update_task(task["task_id"], task)
      else:
        if "resolution_error" in task:
          task.pop("resolution_error", None)
          ledger.update_task(task["task_id"], task)
    changes += round_changes
    if not round_changes:
      return changes


def _run_config(task: Mapping[str, Any], plan: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
  config = plan["config"]
  value = {"schema": "af3.assembly_run_config/v1", "task_id": task["task_id"], "run_key": task["run_key"],
           "kind": task["kind"], "uses": task["uses"], "seed": SEED, "samples": SAMPLES,
           "backend": config["backend"], "gpu_requested": config["gpu"], "jax_version": config["jax_version"],
           "flash_attention_implementation": config["flash_attention_implementation"], "buckets": config["buckets"],
           "model_dir": config["model_dir"], "db_dir": config["db_dir"],
           "ccd_source": "AF3_CCD_from_database_and_input" if config.get("db_dir") else "external_msa_database_identity_not_required",
           "cache_state": "unknown", "weights_and_database_sealed": plan["key_environment"]["sealed"], **extra}
  return value


def _rewrite_msa_paths(value: dict[str, Any], source: Path, destination: Path) -> None:
  for entry in value.get("sequences", []):
    protein = entry.get("protein")
    if protein is None:
      continue
    for key in ("unpairedMsaPath", "pairedMsaPath"):
      if protein.get(key):
        original = resolved_path(protein[key], source.parent)
        if not original.is_file():
          raise ValueError(f"MSA path cannot be resolved after materialization: {original}")
        protein[key] = relative_path(original, destination.parent)
    protein["templates"] = []


def _template_asset_identity(policy_path: Path, policy: Mapping[str, Any]) -> dict[str, Any]:
  slots = []
  for slot in sorted(policy.get("slots", []), key=lambda value: value["slot"]):
    slots.append({"source": slot["source"], "chains": slot["chains"], "chain_map": slot.get("chain_map", {}),
                  "query_to_template": slot.get("query_to_template", {}),
                  "assets_sha256": {chain: file_digest(resolved_path(value, policy_path.parent))
                                    for chain, value in sorted(slot["templates_by_chain"].items())}})
  return {"fixed_chains": policy["fixed_chains"], "independent_template_copies": policy["independent_template_copies"],
          "slots": slots, "sha256": digest_object(slots)}


def _materialize_inference(task: Mapping[str, Any], ledger: Ledger, plan: Mapping[str, Any], attempt_dir: Path) -> list[str]:
  msa_task = next(ledger.task(task_id) for task_id in task["dependencies"] if ledger.task(task_id)["kind"] == "msa")
  _, msa_attempt = _successful_run(ledger, msa_task)
  source_data = _data_json(msa_attempt)
  value = read_json(source_data)
  _rewrite_msa_paths(value, source_data, attempt_dir / "input.json")
  value["modelSeeds"] = [SEED]
  policy_path = None
  all_chain_ids = [entry.get("protein", entry.get("ligand"))["id"] for entry in value["sequences"]]
  proteins = {entry["protein"]["id"]: entry["protein"] for entry in value["sequences"] if "protein" in entry}
  if task["core"].get("template_task"):
    base_policy_path, policy = _resolved_policy(task, ledger)
    policy["variable_chains"] = sorted(set(all_chain_ids) - set(policy["fixed_chains"]))
    policy_path = attempt_dir / "policy.json"
    for slot in policy["slots"]:
      for chain_id, template_value in list(slot["templates_by_chain"].items()):
        slot["templates_by_chain"][chain_id] = relative_path(
            resolved_path(template_value, base_policy_path.parent), policy_path.parent)
    write_json(policy_path, policy)
    for chain_id in policy["fixed_chains"]:
      proteins[chain_id]["templates"] = []
    for slot in sorted(policy["slots"], key=lambda row: row["slot"]):
      for chain_id in slot["chains"]:
        mapping = slot["query_to_template"][chain_id]
        query_indices = sorted(map(int, mapping))
        template_path = resolved_path(slot["templates_by_chain"][chain_id], policy_path.parent)
        proteins[chain_id]["templates"].append({
            "mmcifPath": relative_path(template_path, attempt_dir),
            "queryIndices": query_indices, "templateIndices": [mapping[str(index)] for index in query_indices]})
    if any(protein["id"] in policy["fixed_chains"] and not protein["templates"] for protein in proteins.values()):
      raise ValueError("A fixed chain received no template")
  _write_input(attempt_dir / "input.json", value)
  af3_dir = attempt_dir / "af3"
  rows_per_chain = {chain_id: 0 for chain_id in all_chain_ids if chain_id in proteins}
  for protein in proteins.values():
    if protein["id"] in rows_per_chain:
      rows_per_chain[protein["id"]] = len(protein.get("templates", []))
  asset_identity = _template_asset_identity(policy_path, policy) if policy_path else None
  launcher_args = ["--mode", "off", "--run-alphafold", str(DEFAULT_BASELINE), "--dispatch-report", str(attempt_dir / "dispatch.json")]
  baseline_args = ["--json_path", str(attempt_dir / "input.json"), "--output_dir", str(af3_dir),
                   "--model_dir", plan["config"]["model_dir"],
                   "--run_data_pipeline=false", "--run_inference=true", "--flash_attention_implementation=triton",
                   "--num_diffusion_samples=5",
                   f"--num_recycles={task['core']['num_recycles']}", "--buckets=" + ",".join(map(str, plan["config"]["buckets"]))]
  if plan["config"].get("db_dir"):
    baseline_args.extend(["--db_dir", plan["config"]["db_dir"]])
  if policy_path is not None:
    launcher_args[launcher_args.index(str(DEFAULT_BASELINE))] = plan["config"]["adapter"]
    baseline_args.insert(0, f"--af_unmask_spec={policy_path}")
  command = [plan["config"]["af3_python"], plan["config"]["launcher"], *launcher_args, "--", *baseline_args]
  write_json(attempt_dir / "run_config.json", _run_config(task, plan, flags=baseline_args, launcher_argv=launcher_args,
               num_recycles=task["core"]["num_recycles"], trunk_forwards=task["core"]["trunk_forwards"],
               policy_variant=task["core"]["policy_variant"], template_policy=str(policy_path) if policy_path else None,
               template_asset_identity=asset_identity, template_rows_per_chain=rows_per_chain,
               adapter_mixed_row_support_required=any(count > 1 for count in rows_per_chain.values()),
               msa_strategy=msa_task["core"].get("strategy", "local"),
               msa_content_identity=msa_task["core"].get("content_identity"),
               server_msa_provenance=msa_task["core"].get("provenance")))
  return [command]


def _materialize_msa(task: Mapping[str, Any], plan: Mapping[str, Any], attempt_dir: Path) -> list[str]:
  if task["core"].get("strategy") == "server_export":
    return _materialize_server_msa(task, plan, attempt_dir)
  if task["core"].get("strategy", "local") != "local":
    raise ValueError(f"Unsupported MSA strategy: {task['core'].get('strategy')!r}")
  _write_input(attempt_dir / "input.json", task["core"]["base_input"])
  af3_dir = attempt_dir / "af3"
  baseline_args = ["--json_path", str(attempt_dir / "input.json"), "--output_dir", str(af3_dir),
                   "--model_dir", plan["config"]["model_dir"], "--db_dir", plan["config"]["db_dir"],
                   "--run_data_pipeline=true", "--run_inference=false"]
  command = [plan["config"]["af3_python"], plan["config"]["launcher"], "--mode", "off", "--run-alphafold",
             str(DEFAULT_BASELINE), "--dispatch-report", str(attempt_dir / "dispatch.json"), "--", *baseline_args]
  write_json(attempt_dir / "run_config.json", _run_config(task, plan, flags=baseline_args, launcher_argv=command[2:-len(baseline_args)]))
  return [command]


def _materialize_server_msa(task: Mapping[str, Any], plan: Mapping[str, Any], attempt_dir: Path) -> list[str]:
  base_input = task["core"]["base_input"]
  record = revalidate_intake_record(task["server_msa_intake"], base_input)
  af3_dir = attempt_dir / "af3"
  af3_dir.mkdir(parents=True, exist_ok=True)
  data_value = json.loads(json.dumps(base_input))
  input_value = json.loads(json.dumps(base_input))
  data_proteins = [entry["protein"] for entry in data_value["sequences"] if "protein" in entry]
  input_proteins = [entry["protein"] for entry in input_value["sequences"] if "protein" in entry]
  staged_chains = []
  for index, (data_protein, input_protein, chain) in enumerate(zip(data_proteins, input_proteins, record["chains"])):
    staged_assets = {}
    for kind, path_key in (("unpaired", "unpairedMsaPath"), ("paired", "pairedMsaPath")):
      source = Path(chain[f"{kind}_msa"]["path"])
      staged = af3_dir / f"{index:02d}-{kind}.a3m"
      shutil.copyfile(source, staged)
      staged_hash = file_digest(staged)
      if staged_hash != chain[f"{kind}_msa"]["sha256"]:
        raise ValueError(f"Staged Server MSA bytes changed for {chain['id']} {kind}: {staged}")
      data_protein[path_key] = staged.name
      input_protein[path_key] = relative_path(staged, attempt_dir)
      staged_assets[kind] = {"path": str(staged.resolve()), "sha256": staged_hash}
    for protein in (data_protein, input_protein):
      protein["templates"] = []
      protein.pop("unpairedMsa", None)
      protein.pop("pairedMsa", None)
    staged_chains.append({"id": chain["id"], "sequence": chain["sequence"], "modifications": chain["modifications"],
                          **staged_assets})
  if any(entry.get("protein", {}).get("templates") for entry in [*data_value["sequences"], *input_value["sequences"]]):
    raise ValueError("Server MSA staging allowed template assets into a local input")
  name = data_value["name"]
  data_path = af3_dir / f"{name}_data.json"
  write_json(data_path, data_value)
  write_json(attempt_dir / "input.json", input_value)
  provenance = {"schema": "af3.assembly_server_msa_stage/v1", "status": "verified",
                "source": "alphafold_server", "construct": record["construct"], "construct_id": record["construct_id"],
                "input_hash": record["input_hash"], "content_identity": record["content_identity"],
                "server_provenance": record["provenance"], "chains": staged_chains,
                "server_template_assets_transferred": False,
                "local_no_template_control_templates_empty": True,
                "manifest_sha256": plan["key_environment"].get("server_msa_manifest_sha256")}
  write_json(attempt_dir / "msa_provenance.json", provenance)
  write_json(attempt_dir / "run_config.json", _run_config(
      task, plan, flags=[], launcher_argv=[], msa_strategy="server_export", msa_source="alphafold_server",
      msa_content_identity=record["content_identity"], server_msa_provenance=record["provenance"]))
  return []


def _validate_server_msa_stage(task: Mapping[str, Any], attempt_dir: Path) -> None:
  config = read_json(attempt_dir / "run_config.json")
  if config.get("msa_strategy") != "server_export" or config.get("flags") != []:
    raise ValueError("Server MSA stage unexpectedly requires a local launcher")
  if (attempt_dir / "dispatch.json").exists():
    raise ValueError("Server MSA stage must not fabricate a local dispatch report")
  provenance = read_json(attempt_dir / "msa_provenance.json")
  if (provenance.get("status") != "verified" or provenance.get("server_template_assets_transferred") is not False
      or provenance.get("local_no_template_control_templates_empty") is not True
      or provenance.get("content_identity") != task["server_msa_intake"]["content_identity"]):
    raise ValueError("Server MSA provenance validation failed")
  data = list((attempt_dir / "af3").glob("*_data.json"))
  if len(data) != 1:
    raise ValueError("Server MSA stage does not contain exactly one data JSON")
  value = read_json(data[0])
  if any(entry.get("protein", {}).get("templates") != [] for entry in value["sequences"] if "protein" in entry):
    raise ValueError("Server MSA stage contains template rows")
  files = msa_files(data[0], require_paired=True)
  if len(files) != 2 * sum("protein" in entry for entry in value["sequences"]):
    raise ValueError("Server MSA stage does not contain paired and unpaired bytes for every protein")
  for chain in provenance.get("chains", []):
    for kind in ("unpaired", "paired"):
      path = Path(chain[kind]["path"])
      if not path.is_file() or file_digest(path) != chain[kind]["sha256"]:
        raise ValueError(f"Staged Server MSA changed: {path}")


def _template_sources(task: Mapping[str, Any], ledger: Ledger) -> list[Path]:
  source = task["core"]["source"]
  if source["kind"] == "experimental":
    return [Path(task["experimental_source"])]
  result = []
  for task_id in source["run_tasks"]:
    source_task = ledger.task(task_id)
    _, attempt_dir = _successful_run(ledger, source_task)
    _, model, _, _ = selected_model(attempt_dir / "af3")
    result.append(model)
  return result


def _prep_commands(task: Mapping[str, Any], ledger: Ledger, plan: Mapping[str, Any], attempt_dir: Path) -> tuple[list[list[str]], list[Path]]:
  sources = _template_sources(task, ledger)
  query_path = attempt_dir / "template_query.json"
  _write_input(query_path, task["query_input"])
  operations = []
  output_paths = []
  fixed_chains = task["core"]["fixed_chains"]
  chain_map = task["core"]["chain_map"]
  cross_pairs = task["core"]["cross_pairs"]
  if task["core"]["operation"] == "mono":
    source_fixed = list(fixed_chains)
    if len(source_fixed) != len(sources):
      raise ValueError("Mono template requires exactly one source per receptor chain")
  else:
    source_fixed = [fixed_chains]
  for index, source in enumerate(sources):
    chains = [source_fixed[index]] if task["core"]["operation"] == "mono" else fixed_chains
    output_dir = attempt_dir / "work" / f"prep-{index:02d}"
    policy_path = output_dir / "policy.json"
    output_paths.append(policy_path)
    mode = "intra" if task["core"]["operation"] in {"single", "mono"} else "cross"
    command = [plan["config"]["af3_python"], plan["config"]["template_prep"], "--assembly-cif", str(source),
               "--input-json", str(query_path), "--parent-assembly-id", "content-" + short_id(task["run_key"]),
               "--output-dir", str(output_dir), "--policy-out", str(policy_path), "--mode", mode]
    for chain in chains:
      command.extend(["--fixed-chain", chain, "--chain-map", f"{chain}={chain_map[chain]}"])
    if mode == "cross":
      if not cross_pairs:
        raise ValueError("Cross template requested without two fixed receptor chains")
      for pair in cross_pairs:
        command.extend(["--allowed-cross", ",".join(pair)])
    operations.append(command)
  return operations, output_paths


def _template_digest(policy_path: Path, policy: Mapping[str, Any]) -> str:
  hasher = hashlib.sha256()
  for slot in sorted(policy["slots"], key=lambda row: row["slot"]):
    paths = [resolved_path(value, policy_path.parent) for value in slot["templates_by_chain"].values()]
    for path in paths:
      hasher.update(path.name.encode() + b"\0")
      hasher.update(path.read_bytes())
  return "sha256:" + hasher.hexdigest()


def _single_chain_slots(policy_path: Path) -> list[dict[str, Any]]:
  result = []
  for slot in sorted(read_json(policy_path).get("slots", []), key=lambda value: value["slot"]):
    if slot.get("source") != "single_chain":
      continue
    for chain_id in slot["chains"]:
      asset = resolved_path(slot["templates_by_chain"][chain_id], policy_path.parent)
      result.append({"source": "single_chain", "chains": [chain_id],
                     "templates_by_chain": {chain_id: str(asset)},
                     "chain_map": {chain_id: slot["chain_map"][chain_id]},
                     "query_to_template": {chain_id: slot["query_to_template"][chain_id]},
                     "allowed_cross_chain_groups": [], "geometry_valid": True,
                     "source_digest": file_digest(asset)})
  return result


def _assembly_slot(policy_path: Path, fixed_chains: list[str], cross_pairs: list[list[str]]) -> dict[str, Any]:
  prepared = read_json(policy_path)
  candidates = [slot for slot in prepared.get("slots", []) if slot.get("source") == "assembly"]
  if len(candidates) != 1:
    raise ValueError("Expected exactly one assembly slot from template preparation")
  slot = json.loads(json.dumps(candidates[0]))
  extracted = {row["chains"][0]: row for row in _single_chain_slots(policy_path)}
  if extracted and set(extracted) != set(fixed_chains):
    raise ValueError("Assembly preparation did not preserve every fixed receptor copy")
  if not extracted and (set(slot.get("templates_by_chain", {})) != set(fixed_chains)
                        or set(slot.get("chain_map", {})) != set(fixed_chains)
                        or set(slot.get("query_to_template", {})) != set(fixed_chains)):
    raise ValueError("Composed assembly slot does not cover every fixed receptor chain")
  if not extracted and len(fixed_chains) > 1 and len(set(slot["templates_by_chain"].values())) == 1:
    raise ValueError("A shared multi-chain assembly mmCIF cannot preserve receptor copies")
  if not extracted:
    for chain_id in fixed_chains:
      slot["templates_by_chain"][chain_id] = str(resolved_path(slot["templates_by_chain"][chain_id], policy_path.parent))
  # Stock AF3 reads the first polymer in each template mmCIF.  A shared
  # multi-chain assembly file would therefore assign the same copy to every
  # chain.  The extracted physical copies preserve the registered assembly
  # frame while giving each chain its own featurisation input.
  for chain_id in fixed_chains if extracted else []:
    slot["templates_by_chain"][chain_id] = extracted[chain_id]["templates_by_chain"][chain_id]
    if slot["chain_map"].get(chain_id) != extracted[chain_id]["chain_map"][chain_id]:
      raise ValueError(f"Assembly/single-chain donor mapping differs for {chain_id}")
    if slot["query_to_template"].get(chain_id) != extracted[chain_id]["query_to_template"][chain_id]:
      raise ValueError(f"Assembly/single-chain residue mapping differs for {chain_id}")
  slot.update({"chains": list(fixed_chains), "allowed_cross_chain_groups": [list(pair) for pair in cross_pairs],
               "geometry_valid": True,
               "source_digest": digest_object([file_digest(Path(slot["templates_by_chain"][chain]))
                                               for chain in fixed_chains])})
  return slot


def _compose_policy(task: Mapping[str, Any], ledger: Ledger, plan: Mapping[str, Any], attempt_dir: Path,
                    prep_outputs: list[Path]) -> None:
  operation = task["core"]["operation"]
  fixed_chains = task["core"]["fixed_chains"]
  cross_pairs = task["core"]["cross_pairs"]
  if operation in {"double", "assembly_only"}:
    slots = [_assembly_slot(prep_outputs[0], fixed_chains, cross_pairs)]
  elif operation == "single":
    slots = _single_chain_slots(prep_outputs[0])
  elif operation == "mono":
    slots = [slot for path in prep_outputs for slot in _single_chain_slots(path)]
  elif operation == "mono_plus":
    assembly_task = ledger.task(task["core"]["assembly_template_task"])
    mono_task = ledger.task(task["core"]["mono_template_task"])
    _, assembly_attempt = _successful_run(ledger, assembly_task)
    _, mono_attempt = _successful_run(ledger, mono_task)
    slots = _single_chain_slots(mono_attempt / "template" / "policy.json")
    slots.append(_assembly_slot(assembly_attempt / "template" / "policy.json", fixed_chains, cross_pairs))
  else:
    raise ValueError(f"Unsupported template operation: {operation}")
  actual_chains = [chain_id for slot in slots if slot["source"] == "single_chain" for chain_id in slot["chains"]]
  if operation in {"single", "mono"} and sorted(actual_chains) != sorted(fixed_chains):
    raise ValueError(f"Template slots do not cover fixed chains exactly: {actual_chains} versus {fixed_chains}")
  if operation in {"double", "assembly_only"} and (sorted(slots[0]["chains"]) != sorted(fixed_chains)
                                                    or set(slots[0]["templates_by_chain"]) != set(fixed_chains)):
    raise ValueError("Assembly slot does not cover every fixed receptor chain")
  if operation == "mono_plus" and sorted(actual_chains) != sorted(fixed_chains):
    raise ValueError("Mixed template dropped one or more independent monomer copies")
  for index, slot in enumerate(slots):
    slot["slot"] = index
  query_ids = [entry.get("protein", entry.get("ligand"))["id"] for entry in task["query_input"]["sequences"]]
  cross = operation not in {"single", "mono"}
  policy = {"schema": "af3.assembly_template_policy/v1", "mode": "cross" if cross else "intra",
            "independent_template_copies": True, "parent_assembly_id": "content-" + short_id(task["run_key"]),
            "fixed_chains": fixed_chains, "variable_chains": sorted(set(query_ids) - set(fixed_chains)),
            "allowed_cross_chain_groups": [list(pair) for pair in cross_pairs] if cross else [], "slots": slots}
  output_path = attempt_dir / "template" / "policy.json"
  output_path.parent.mkdir(parents=True, exist_ok=True)
  for slot in policy["slots"]:
    for chain, value in list(slot["templates_by_chain"].items()):
      slot["templates_by_chain"][chain] = relative_path(resolved_path(value, output_path.parent), output_path.parent)
  policy["template_digest"] = _template_digest(output_path, policy)
  write_json(output_path, policy)


def _materialize_template(task: Mapping[str, Any], ledger: Ledger, plan: Mapping[str, Any], attempt_dir: Path) -> tuple[list[list[str]], dict[str, Any]]:
  if task["core"]["operation"] == "mono_plus":
    commands, prep_outputs = [], []
    _compose_policy(task, ledger, plan, attempt_dir, prep_outputs)
  else:
    commands, prep_outputs = _prep_commands(task, ledger, plan, attempt_dir)
  return commands, _run_config(task, plan, operations=task["core"]["operation"], source=task["core"]["source"]), prep_outputs


def _target_for_score(task: Mapping[str, Any], data_root: Path) -> dict[str, Any]:
  targets = []
  manifest = data_root / "manifest" / "targets.jsonl"
  if manifest.is_file():
    targets = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
  return next(target for target in targets if target["target_id"] == task["target_id"])


def _materialize_score(task: Mapping[str, Any], ledger: Ledger, plan: Mapping[str, Any], attempt_dir: Path) -> list[str]:
  target = _target_for_score(task, Path(plan["data_root"]))
  reference = Path(task["reference_path"])
  chain_map = Path(task["chain_map_path"])
  output_dir = attempt_dir / "score"
  output_dir.mkdir(parents=True, exist_ok=True)
  command = [plan["config"]["af3_python"], plan["config"]["scorer"], "--reference", str(reference),
             "--chain-map", str(chain_map), "--partner-type", target["partner_type"],
             "--output", str(output_dir / "output.json"), "--expected-dockq-version", plan["config"]["scoring"]["expected_dockq_version"]]
  if task["kind"] == "score_self_check":
    command.extend(["--model", str(reference), "--self-check"])
  else:
    inference_task = ledger.task(task["inference_task"])
    _, inference_attempt = _successful_run(ledger, inference_task)
    command.extend(["--run-dir", str(inference_attempt / "af3")])
  dockq = plan["config"]["scoring"]["dockq_executable"]
  if not dockq:
    raise ValueError("DockQ executable is not configured; scoring remains blocked, not zero")
  command.extend(["--dockq-executable", dockq])
  if target["partner_type"] == "ligand":
    ccd_id = target["partner_identity"]["ccd_graph"]["ccd_id"]
    ccd = Path(plan["data_root"]) / "raw" / "ccd" / f"{ccd_id}.cif"
    if not ccd.is_file():
      raise ValueError(f"Missing ligand CCD {ccd}")
    command.extend(["--ccd", str(ccd), "--model-ccd", str(ccd)])
  write_json(attempt_dir / "run_config.json", _run_config(task, plan, flags=command[2:], scoring_status_not_zero_filled=True))
  return [command]


def _child_environment() -> dict[str, str]:
  environment = os.environ.copy()
  paths = [WORKTREE / "scripts" / "af3_assembly_cpu_harness", WORKTREE / "src", WORKTREE / "mod", WORKTREE]
  if environment.get("PYTHONPATH"):
    paths.extend(Path(value) for value in environment["PYTHONPATH"].split(os.pathsep) if value)
  environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in paths)
  return environment


def _run_commands(commands: list[list[str]], log_path: Path, on_pid=None) -> tuple[int, str | None]:
  with log_path.open("a", encoding="utf-8") as log:
    for command in commands:
      log.write(canonical_json({"started_at": utc_now(), "argv": command}) + "\n")
      log.flush()
      process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True, env=_child_environment())
      if on_pid is not None:
        on_pid(process.pid)
      status = process.wait()
      log.write(canonical_json({"finished_at": utc_now(), "returncode": status}) + "\n")
      if status != 0:
        return status, f"process_exit_{status}"
  return 0, None


def _validate_dispatch(task: Mapping[str, Any], attempt_dir: Path) -> dict[str, Any]:
  path = attempt_dir / "dispatch.json"
  if not path.is_file():
    raise ValueError(f"Missing launcher dispatch report: {path}")
  dispatch = read_json(path)
  config = read_json(attempt_dir / "run_config.json")
  if dispatch.get("schema") != "grid_triattn_a100.cli/v1" or dispatch.get("mode") != "off":
    raise ValueError(f"Unexpected launcher dispatch report: {path}")
  if dispatch.get("argv_after_dashdash") != config.get("flags"):
    raise ValueError("Launcher dispatch arguments differ from the materialized AF3 command")
  expected_entry = plan_adapter_path(config) if config.get("template_policy") else DEFAULT_BASELINE
  if Path(dispatch.get("run_alphafold", "")).resolve() != Path(expected_entry).resolve():
    raise ValueError("Launcher dispatch entry point differs from the required stock/adapter entry point")
  return dispatch


def plan_adapter_path(config: Mapping[str, Any]) -> Path:
  return Path(config["launcher_argv"][config["launcher_argv"].index("--run-alphafold") + 1])


def _record_inference_evidence(task: Mapping[str, Any], attempt_dir: Path, log_path: Path) -> None:
  config = read_json(attempt_dir / "run_config.json")
  log_text = log_path.read_text(encoding="utf-8", errors="replace")
  adapter_active = "AF3 assembly adapter active:" in log_text
  if bool(config.get("template_policy")) != adapter_active:
    raise ValueError("Adapter activation evidence does not match the template condition")
  digests = sorted(set(re.findall(r"AF3 assembly template tensor digest before embedding: (sha256:[0-9a-f]{64})", log_text)))
  policy_path = config.get("template_policy")
  input_value = read_json(attempt_dir / "input.json")
  if not policy_path and any(entry.get("protein", {}).get("templates") for entry in input_value["sequences"]):
    raise ValueError("No-template inference received template rows")
  slot_masks = []
  if policy_path:
    policy = read_json(Path(policy_path))
    slot_masks = [{"slot": slot["slot"], "source": slot["source"],
                   "allowed_cross_chain_groups": slot.get("allowed_cross_chain_groups", [])}
                  for slot in sorted(policy["slots"], key=lambda value: value["slot"])]
  status = "stock_no_template" if not policy_path else "verified" if len(digests) == 1 else "tensor_digest_not_emitted"
  write_json(attempt_dir / "runtime_evidence.json", {
      "schema": "af3.assembly_runtime_evidence/v1", "status": status,
      "adapter_active": adapter_active, "template_tensor_digests": digests,
      "template_asset_identity": config.get("template_asset_identity"),
      "template_rows_per_chain": config.get("template_rows_per_chain", {}),
      "slot_masks": slot_masks, "policy_variant": config.get("policy_variant"),
      "adapter_mixed_row_support_required": config.get("adapter_mixed_row_support_required", False),
      "msa_strategy": config.get("msa_strategy"), "msa_content_identity": config.get("msa_content_identity"),
      "server_msa_provenance": config.get("server_msa_provenance"),
      "server_template_assets_transferred": False,
      "dispatch_sha256": file_digest(attempt_dir / "dispatch.json"),
      "process_log_path": str(log_path.resolve())})


def _is_server_msa(task: Mapping[str, Any]) -> bool:
  return task["kind"] == "msa" and task["core"].get("strategy") == "server_export"


def _execute_one(task: dict[str, Any], ledger: Ledger, plan: Mapping[str, Any], dry_run: bool) -> dict[str, Any]:
  run = ledger.run(task["run_key"])
  if run is None or run["status"] in {"succeeded", "running", "blocked"}:
    return {"task_id": task["task_id"], "action": "skipped", "status": run["status"] if run else None}
  server_msa = _is_server_msa(task)
  if dry_run:
    attempt_dir = ledger.path.parent / "dry-run" / task["task_id"]
    attempt_dir.mkdir(parents=True, exist_ok=True)
    missing = [key for key in ("model_dir", "db_dir") if not plan["config"].get(key)
               and (key == "model_dir" or plan["config"].get("database_identity_required", True))]
    if task["kind"] in {"msa", "inference"} and not server_msa and not plan["key_environment"]["sealed"] and missing:
      return {"task_id": task["task_id"], "action": "dry_run_blocked",
              "blocker": plan["config"].get("execution_blocker", "environment_unsealed"),
              "missing": missing}
    if task["kind"] == "msa":
      commands = _materialize_msa(task, plan, attempt_dir)
    elif task["kind"] == "inference":
      commands = _materialize_inference(task, ledger, plan, attempt_dir)
    elif task["kind"] == "template":
      commands, config, prep_outputs = _materialize_template(task, ledger, plan, attempt_dir)
      write_json(attempt_dir / "run_config.json", config)
    elif task["kind"] in {"score", "score_self_check"} and plan["config"].get("scoring_execution_blocker"):
      return {"task_id": task["task_id"], "action": "dry_run_blocked", "blocker": plan["config"]["scoring_execution_blocker"]}
    else:
      commands = _materialize_score(task, ledger, plan, attempt_dir)
    if server_msa:
      _validate_server_msa_stage(task, attempt_dir)
    return {"task_id": task["task_id"], "action": "dry_run_materialized", "attempt_dir": str(attempt_dir), "commands": commands,
            "environment_sealed": plan["key_environment"]["sealed"],
            "execution_blocker": None if server_msa or plan["key_environment"]["sealed"] else plan["config"].get("execution_blocker")}
  if task["kind"] in {"msa", "inference"} and not server_msa and not plan["key_environment"]["sealed"]:
    ledger.set_status(task["run_key"], "blocked", plan["config"].get("execution_blocker", "environment_unsealed"))
    return {"task_id": task["task_id"], "action": "blocked_environment_unsealed"}
  if task["kind"] in {"score", "score_self_check"} and plan["config"].get("scoring_execution_blocker"):
    blocker = plan["config"]["scoring_execution_blocker"]
    ledger.set_status(task["run_key"], "blocked", blocker)
    return {"task_id": task["task_id"], "action": "blocked_scoring_contract", "blocker": blocker}
  claim = ledger.claim(task["run_key"])
  if claim is None:
    return {"task_id": task["task_id"], "action": "skipped_claim"}
  attempt_dir = claim["output_dir"]
  started = time.monotonic()
  commands: list[list[str]] = []
  prep_outputs: list[Path] = []
  try:
    if task["kind"] == "msa":
      commands = _materialize_msa(task, plan, attempt_dir)
    elif task["kind"] == "inference":
      commands = _materialize_inference(task, ledger, plan, attempt_dir)
    elif task["kind"] == "template":
      commands, template_config, prep_outputs = _materialize_template(task, ledger, plan, attempt_dir)
      write_json(attempt_dir / "run_config.json", template_config)
    else:
      commands = _materialize_score(task, ledger, plan, attempt_dir)
    if server_msa:
      exit_code, error = 0, None
    else:
      exit_code, error = _run_commands(commands, claim["log_path"],
                                        on_pid=lambda pid: ledger.set_attempt_pid(task["run_key"], claim["attempt_no"], pid))
    if exit_code == 0 and server_msa:
      _validate_server_msa_stage(task, attempt_dir)
    elif exit_code == 0 and task["kind"] in {"msa", "inference"}:
      _validate_dispatch(task, attempt_dir)
    if exit_code == 0 and task["kind"] == "inference":
      _record_inference_evidence(task, attempt_dir, claim["log_path"])
    if exit_code == 0 and prep_outputs:
      _compose_policy(task, ledger, plan, attempt_dir, prep_outputs)
    if exit_code == 0:
      manifest = artifact_manifest(task, attempt_dir)
      write_json(attempt_dir / "artifacts.json", manifest)
      output_hash = manifest["output_hash"]
    else:
      output_hash = None
  except Exception as failure:  # noqa: BLE001 - preserve the failure in the ledger
    exit_code, output_hash, error = 74, None, f"{type(failure).__name__}: {failure}"
    (attempt_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
  wall = time.monotonic() - started
  ledger.finish(task["run_key"], claim["attempt_no"], exit_code=exit_code, output_hash=output_hash,
                error=error, wall_seconds=wall, command=[value for command in commands for value in command])
  return {"task_id": task["task_id"], "action": "finished", "exit_code": exit_code,
          "output_hash": output_hash, "error": error, "wall_seconds": wall}


def _dependencies_succeeded(task: Mapping[str, Any], ledger: Ledger) -> bool:
  for task_id in task["dependencies"]:
    dependency = ledger.task(task_id)
    if not dependency or not dependency.get("run_key"):
      return False
    run = ledger.run(dependency["run_key"])
    if run is None or run["status"] != "succeeded":
      return False
  return True


def _cost_association(ledger: Ledger) -> dict[str, Any]:
  runs = {row["run_key"]: dict(row) for row in ledger.runs()}
  rows = []
  for task in ledger.tasks():
    if not task.get("run_key"):
      continue
    run = runs[task["run_key"]]
    attempts = ledger.attempts(task["run_key"])
    wall = sum(float(attempt["wall_seconds"] or 0) for attempt in attempts)
    targets = sorted({use["target_id"] for use in task["uses"] if use.get("target_id")})
    server_msa = _is_server_msa(task)
    for use in task["uses"]:
      rows.append({"task_id": task["task_id"], "run_key": task["run_key"], "kind": task["kind"],
                   "use": use, "count_run_cost_once": True, "associated_target_ids": targets,
                   "amortization_denominator": max(1, len(targets)), "measured_attempt_wall_seconds_total": wall,
                   "gpu_seconds": None, "gpu_time_note": "not_inferred_from_wall_time",
                   "cache_state": "unknown", "run_status": run["status"],
                   "evidence": {"artifact_manifest": str(Path(run["output_dir"]) / "artifacts.json") if run["output_dir"] else None,
                                "dispatch_report": str(Path(run["output_dir"]) / "dispatch.json") if run["output_dir"] and task["kind"] in {"msa", "inference"} and not server_msa else None,
                                "msa_provenance": str(Path(run["output_dir"]) / "msa_provenance.json") if run["output_dir"] and server_msa else None,
                                "runtime_evidence": str(Path(run["output_dir"]) / "runtime_evidence.json") if run["output_dir"] and task["kind"] == "inference" else None,
                                "score_output": str(Path(run["output_dir"]) / "score" / "output.json") if run["output_dir"] and task["kind"] in {"score", "score_self_check"} else None},
                   "external_server_msa_compute_cost": "not_measured_locally" if server_msa else None,
                   "cost_component": {"msa": "frozen_server_msa_staging_wall" if server_msa else "data_preparation_wall",
                                      "inference": "inference_and_compile_wall_unsplit",
                                      "template": "template_preparation_wall", "score": "scoring_wall",
                                      "score_self_check": "reference_self_check_wall"}.get(task["kind"], "unclassified_wall"),
                   "compile_seconds": None})
  return {"schema": "af3.assembly_cost_association/v1",
          "warning": "Association rows share run costs; never sum rows without distinct run_key deduplication.",
          "rows": rows}


def _matched_control_evidence(ledger: Ledger) -> list[dict[str, Any]]:
  groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
  for task in ledger.tasks():
    if task["kind"] != "inference" or not task.get("run_key") or task["core"].get("policy_variant") not in {"open", "slot1_mask_closed"}:
      continue
    key = (task["core"].get("template_task"), task["core"]["input_hash"], task["core"]["num_recycles"])
    groups.setdefault(key, []).append(task)
  records = []
  for (template_task, input_hash_value, recycles), tasks in sorted(groups.items(), key=lambda item: canonical_json(item[0])):
    opened = [task for task in tasks if task["core"]["policy_variant"] == "open"]
    closed = [task for task in tasks if task["core"]["policy_variant"] == "slot1_mask_closed"]
    if len(opened) != 1 or len(closed) != 1:
      continue
    pair = opened + closed
    runs = [ledger.run(task["run_key"]) for task in pair]
    msa_keys = [task["core"]["msa_run_key"] for task in pair]
    msa_tasks = [ledger.task(next(task_id for task_id in task["dependencies"] if ledger.task(task_id)["kind"] == "msa"))
                 for task in pair]
    record = {"template_task": template_task, "input_hash": input_hash_value, "num_recycles": recycles,
              "open_task_id": opened[0]["task_id"], "closed_task_id": closed[0]["task_id"],
              "open_run_key": opened[0]["run_key"], "closed_run_key": closed[0]["run_key"],
              "msa_run_keys": msa_keys, "msa_run_key_equal": len(set(msa_keys)) == 1,
              "consumed_msa_content_sha256": None, "consumed_msa_content_equal": None,
              "msa_strategy": msa_tasks[0]["core"].get("strategy", "local"),
              "status": "incomplete", "asset_identity_equal": None, "tensor_digest_equal": None}
    if all(run is not None and run["status"] == "succeeded" for run in runs):
      evidence = [read_json(Path(run["output_dir"]) / "runtime_evidence.json") for run in runs]
      msa_hashes = []
      for msa_task in msa_tasks:
        _, msa_attempt = _successful_run(ledger, msa_task)
        msa_hashes.append(msa_content_hash(msa_attempt))
      identities = [value.get("template_asset_identity", {}).get("sha256") for value in evidence]
      digests = [value.get("template_tensor_digests") for value in evidence]
      closed_slots = evidence[1].get("slot_masks", [])
      masks_cleared = bool(closed_slots) and all(not slot.get("allowed_cross_chain_groups")
                                                for slot in closed_slots if slot.get("source") == "assembly")
      record.update({"asset_identity_equal": identities[0] == identities[1],
                     "consumed_msa_content_sha256": msa_hashes,
                     "consumed_msa_content_equal": len(set(msa_hashes)) == 1,
                     "tensor_digest_equal": digests[0] == digests[1] if all(digests) else None,
                     "open_asset_identity": identities[0], "closed_asset_identity": identities[1],
                     "open_tensor_digests": digests[0], "closed_tensor_digests": digests[1],
                     "closed_slot_masks": closed_slots, "declared_assembly_masks_cleared": masks_cleared})
      if not record["msa_run_key_equal"] or not record["consumed_msa_content_equal"]:
        record["status"] = "consumed_msa_mismatch"
      elif not record["asset_identity_equal"] or not masks_cleared:
        record["status"] = "asset_or_mask_mismatch"
      elif all(digests) and not record["tensor_digest_equal"]:
        record["status"] = "tensor_digest_mismatch"
      elif all(digests):
        record["status"] = "verified"
      else:
        record["status"] = "pending_tensor_digest"
    records.append(record)
  return records


def _write_status(ledger: Ledger, run_root: Path) -> dict[str, Any]:
  tasks = ledger.tasks()
  runs = [dict(row) for row in ledger.runs()]
  unresolved = [task["task_id"] for task in tasks if not task.get("run_key")]
  plan_path = run_root / "plan.json"
  exclusions = read_json(plan_path).get("exclusions", []) if plan_path.is_file() else []
  empty = any(row.get("reason") == "no_admitted_targets" for row in exclusions)
  complete = bool(tasks) and not unresolved and bool(runs) and all(run["status"] == "succeeded" for run in runs)
  plan_state = ("empty_no_admitted_targets" if empty else "blocked_no_runnable_targets" if not tasks
                else "completed_with_exclusions" if complete and exclusions
                else "completed" if complete else "incomplete")
  controls = _matched_control_evidence(ledger)
  status = {"schema": "af3.assembly_run_status/v1", "generated_at": utc_now(),
            "tasks": len(tasks), "plan_state": plan_state, "all_planned_tasks_completed": complete,
            "exclusions": exclusions, "unresolved_task_ids": unresolved,
            "matched_controls": controls,
            "runs": [{**run, "attempts": [dict(row) for row in ledger.attempts(run["run_key"])]} for run in runs]}
  write_json(run_root / "status.json", status)
  write_json(run_root / "control_evidence.json", {"schema": "af3.assembly_control_evidence/v1", "controls": controls})
  write_json(run_root / "cost_association.json", _cost_association(ledger))
  return status


def main(argv: list[str] | None = None) -> int:
  args = parser().parse_args(argv)
  if args.command == "plan":
    args.launcher, args.adapter = args.launcher.resolve(), args.adapter.resolve()
    args.template_prep, args.scorer = args.template_prep.resolve(), args.scorer.resolve()
  args.run_root = args.run_root.resolve()
  args.run_root.mkdir(parents=True, exist_ok=True)
  if args.command == "plan":
    if args.data_root is None:
      raise ValueError("plan requires --data-root")
    environment, config = _key_environment(args)
    plan = build_plan(args.data_root.resolve(), environment, config)
    write_json(args.run_root / "plan.json", plan)
    ledger = Ledger(args.run_root / "ledger.sqlite3")
    try:
      ledger.sync_plan(plan)
      _resolve_all(ledger, plan)
      reconcile(ledger)
      _write_status(ledger, args.run_root)
    finally:
      ledger.close()
    if not plan["tasks"]:
      plan_state = ("empty_no_admitted_targets" if any(row.get("reason") == "no_admitted_targets" for row in plan["exclusions"])
                    else "blocked_no_runnable_targets")
    elif plan["exclusions"]:
      plan_state = "tasks_planned_with_exclusions"
    else:
      plan_state = "tasks_planned"
    exclusion_reasons = {reason: sum(row.get("reason") == reason for row in plan["exclusions"])
                         for reason in sorted({row.get("reason") for row in plan["exclusions"]})}
    print(canonical_json({"plan": str(args.run_root / "plan.json"), "tasks": len(plan["tasks"]),
                          "exclusions": len(plan["exclusions"]), "exclusion_reasons": exclusion_reasons,
                          "excluded_targets": plan["exclusions"], "sealed": environment["sealed"],
                          "plan_state": plan_state}))
    return 0
  plan_path = args.run_root / "plan.json"
  if not plan_path.is_file():
    raise ValueError(f"Missing plan; run the plan command first: {plan_path}")
  plan = read_json(plan_path)
  if plan["schema"] != PLAN_SCHEMA:
    raise ValueError("Unsupported plan schema")
  ledger = Ledger(args.run_root / "ledger.sqlite3")
  try:
    ledger.sync_plan(plan)
    _resolve_all(ledger, plan)
    reconciliation = reconcile(ledger)
    if args.command == "reconcile":
      _write_status(ledger, args.run_root)
      print(canonical_json(reconciliation))
      return 0
    if args.command == "status":
      status = _write_status(ledger, args.run_root)
      print(canonical_json({"status": str(args.run_root / "status.json"), "tasks": status["tasks"],
                            "unresolved": len(status["unresolved_task_ids"]),
                            "runs": {state: sum(run["status"] == state for run in status["runs"]) for state in ("pending", "running", "succeeded", "failed", "blocked")}}))
      return 0
    submissions = 0
    attempted_keys = set()
    while True:
      _resolve_all(ledger, plan)
      ready = [task for task in ledger.tasks() if task.get("run_key") and task["run_key"] not in attempted_keys and _dependencies_succeeded(task, ledger)
               and ((ledger.run(task["run_key"]) or {"status": "pending"})["status"] == "pending"
                    or (args.retry_failed and (ledger.run(task["run_key"]) or {"status": "pending"})["status"] == "failed"))]
      ready.sort(key=lambda task: ({"msa": 0, "inference": 1, "template": 2, "score_self_check": 3, "score": 4}[task["kind"]], task["task_id"]))
      if not ready:
        break
      progress = False
      for task in ready:
        if args.max_tasks and submissions >= args.max_tasks:
          progress = True
          break
        attempted_keys.add(task["run_key"])
        result = _execute_one(task, ledger, plan, args.dry_run)
        if result.get("action") == "finished":
          submissions += 1
          progress = True
        print(canonical_json(result), flush=True)
        if args.max_tasks and submissions >= args.max_tasks:
          break
      if not progress or (args.max_tasks and submissions >= args.max_tasks):
        break
      reconcile(ledger)
    _resolve_all(ledger, plan)
    reconciliation = reconcile(ledger)
    _write_status(ledger, args.run_root)
    print(canonical_json({"command": "execute", "submissions": submissions, "dry_run": args.dry_run,
                          "reconcile": reconciliation}))
    return 0
  finally:
    ledger.close()


if __name__ == "__main__":
  try:
    raise SystemExit(main())
  except (OSError, ValueError, KeyError, TypeError) as error:
    print(json.dumps({"status": "error", "error_type": type(error).__name__, "message": str(error)}, sort_keys=True), file=sys.stderr)
    raise SystemExit(2)
