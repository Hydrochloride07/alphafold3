#!/usr/bin/env python3
"""Persistent offline tests for frozen AlphaFold Server MSA intake."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from af3_assembly_plan_lib import Ledger, build_plan, file_digest, read_json, write_json  # noqa: E402
from af3_assembly_plan_test import CONFIG, ENVIRONMENT, make_fixture  # noqa: E402
from af3_assembly_msa_intake import INTAKE_SCHEMA, MsaIntakeError, ServerMsaIntake  # noqa: E402
import run_af3_assembly_plan as runtime  # noqa: E402


def _server_config(manifest: Path) -> dict:
  value = copy.deepcopy(CONFIG)
  value["msa"] = {"source": "server_export", "manifest": str(manifest)}
  return value


def _write_a3m(path: Path, sequence: str, label: str) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(f">query\n{sequence}\n>{label}\n{sequence}\n", encoding="utf-8")


def make_server_intake(data_root: Path, destination: Path) -> Path:
  local = build_plan(data_root, ENVIRONMENT, CONFIG)
  targets = {row["target_id"]: row for row in
             [json.loads(line) for line in (data_root / "manifest/targets.jsonl").read_text().splitlines() if line.strip()]}
  assets = destination / "assets"
  exports = []
  for task in [row for row in local["tasks"] if row["kind"] == "msa"]:
    use = task["uses"][0]
    condition = use["condition"]
    if condition == "msa_full":
      construct = "full"
      construct_id = use["target_id"]
    elif condition == "msa_a_only":
      construct = "a_only"
      construct_id = targets[use["target_id"]]["assembly_group_id"]
    elif condition == "msa_monomer":
      construct = "monomer"
      construct_id = f"{targets[use['target_id']]['assembly_group_id']}:{use['receptor_chain']}"
    else:
      raise AssertionError(condition)
    chains = []
    for entry in task["core"]["base_input"]["sequences"]:
      protein = entry.get("protein")
      if protein is None:
        continue
      chain = {"id": protein["id"], "sequence": protein["sequence"],
               "modifications": copy.deepcopy(protein["modifications"])}
      for kind in ("unpaired", "paired"):
        path = assets / construct / construct_id / f"{protein['id']}-{kind}.a3m"
        _write_a3m(path, protein["sequence"], f"{kind}_{construct}_{construct_id}")
        chain[f"{kind}_msa"] = {"path": path.relative_to(destination).as_posix(), "sha256": file_digest(path)}
      chains.append(chain)
    exports.append({"construct": construct, "construct_id": construct_id, "input_hash": task["input_hash"],
                    "provenance": {"source": "alphafold_server", "job_id": f"job-{construct}-{construct_id}",
                                   "input_sha256": task["input_hash"], "retrieved_utc": "2026-12-07T13:00:00Z",
                                   "model_seeds": [1], "server_dialect": "alphafoldserver", "server_version": "3",
                                   "template_policy": {"mode": "no_structure_templates",
                                                       "chain_use_structure_template": [False] * len(chains),
                                                       "binding_source": "job_request"}},
                    "chains": chains})
  manifest = destination / "intake.json"
  write_json(manifest, {"schema": INTAKE_SCHEMA, "source": "alphafold_server",
                        "asset_root": "assets", "exports": exports})
  return manifest


class ServerMsaIntakeTests(unittest.TestCase):
  def setUp(self):
    self.root = Path(tempfile.mkdtemp(prefix="af3-server-msa-test.", dir="/tmp")).resolve()
    self.data = self.root / "data"
    make_fixture(self.data)
    self.manifest = make_server_intake(self.data, self.root / "intake")
    self.plan = build_plan(self.data, ENVIRONMENT, _server_config(self.manifest))

  def test_exact_construct_intake_and_shared_control_msa(self):
    self.assertEqual(self.plan["exclusions"], [])
    self.assertEqual(len(self.plan["tasks"]), 103)
    msa_tasks = [task for task in self.plan["tasks"] if task["kind"] == "msa"]
    self.assertEqual(len(msa_tasks), 5)
    self.assertTrue(all(task["core"]["strategy"] == "server_export" for task in msa_tasks))
    self.assertTrue(all("data_pipeline" not in task["core"] for task in msa_tasks))
    self.assertEqual(len({task["run_key"] for task in msa_tasks}), 5)
    constructs = {(task["server_msa_intake"]["construct"], task["server_msa_intake"]["construct_id"]) for task in msa_tasks}
    self.assertEqual({construct for construct, _ in constructs}, {"full", "a_only", "monomer"})
    self.assertEqual(sum(construct == "full" for construct, _ in constructs), 2)
    self.assertEqual(sum(construct == "monomer" for construct, _ in constructs), 2)
    by_label = {task["label"]: task for task in self.plan["tasks"]}
    for target in ("cdk4_fixture_1", "cdk4_fixture_2"):
      baseline = by_label[f"{target}:full_no_template"]
      oracle = by_label[f"{target}:self_exp_intra"]
      self.assertEqual(baseline["core"]["msa_run_key"], oracle["core"]["msa_run_key"])
      for recycles in (1, 2, 4):
        opened = by_label[f"{target}:mono_plus_A_r{recycles}"]
        closed = by_label[f"{target}:mono_plus_A_mask_matched_r{recycles}"]
        self.assertEqual(opened["core"]["msa_run_key"], closed["core"]["msa_run_key"])
    intake = ServerMsaIntake(self.manifest)
    self.assertEqual(len(intake.records), 5)

  def test_missing_or_changed_export_never_uses_local_msa(self):
    value = read_json(self.manifest)
    value["exports"] = [row for row in value["exports"]
                        if not (row["construct"] == "monomer" and row["construct_id"].endswith(":A2"))]
    incomplete = self.manifest.parent / "incomplete.json"
    write_json(incomplete, value)
    plan = build_plan(self.data, ENVIRONMENT, _server_config(incomplete))
    self.assertIn("server_msa_intake_unavailable", {row["reason"] for row in plan["exclusions"]})
    self.assertFalse(any("mono_plus_" in task.get("label", "") or "A_assembly" in task.get("label", "")
                         for task in plan["tasks"]))
    self.assertFalse(any(task["kind"] == "msa" and task["core"].get("strategy", "local") == "local"
                         for task in plan["tasks"]))
    asset = next(self.manifest.parent.glob("assets/full/*/*-unpaired.a3m"))
    asset.write_text(">query\nWRONG\n>hit\nWRONG\n", encoding="utf-8")
    with self.assertRaises(MsaIntakeError):
      ServerMsaIntake(self.manifest)
    blocked = build_plan(self.data, ENVIRONMENT, _server_config(self.manifest))
    self.assertFalse(any(task["kind"] == "msa" for task in blocked["tasks"]))
    self.assertIn("server_msa_intake_unavailable", {row["reason"] for row in blocked["exclusions"]})

  def test_second_template_policy_source_is_distinct_and_explicit(self):
    value = read_json(self.manifest)
    original = next(entry for entry in value["exports"] if entry["construct"] == "full")
    alternate = copy.deepcopy(original)
    alternate["provenance"].update({
        "job_id": "job-server-default-6p8e", "archive_sha256": "sha256:" + "a" * 64,
        "submission_sha256": "sha256:" + "b" * 64,
        "template_policy": {"mode": "server_default_templates",
                            "chain_use_structure_template": [True] * len(alternate["chains"]),
                            "binding_source": "job_request"}})
    value["exports"].append(alternate)
    two_sources = self.manifest.parent / "two-sources.json"
    write_json(two_sources, value)
    intake = ServerMsaIntake(two_sources)
    self.assertEqual(len(intake.records), 6)
    msa_task = next(task for task in self.plan["tasks"] if task["kind"] == "msa"
                    and task["server_msa_intake"]["construct"] == "full")
    construct_id = msa_task["server_msa_intake"]["construct_id"]
    identity_hash = msa_task["input_hash"]
    selected = intake.require("full", construct_id, msa_task["core"]["base_input"], identity_hash,
                              template_policy="no_structure_templates")
    default_templates = intake.require("full", construct_id, msa_task["core"]["base_input"], identity_hash,
                                       template_policy="server_default_templates")
    self.assertEqual(selected["provenance"]["template_policy"]["mode"], "no_structure_templates")
    self.assertEqual(default_templates["provenance"]["template_policy"]["mode"], "server_default_templates")
    self.assertNotEqual(selected["content_identity"], default_templates["content_identity"])
    with self.assertRaisesRegex(MsaIntakeError, "exactly one"):
      intake.require("full", construct_id, msa_task["core"]["base_input"], identity_hash)
    default_plan = build_plan(self.data, ENVIRONMENT, _server_config(two_sources))
    default_task = next(task for task in default_plan["tasks"] if task["kind"] == "msa"
                        and task["server_msa_intake"]["construct"] == "full"
                        and task["server_msa_intake"]["construct_id"] == construct_id)
    self.assertEqual(default_task["server_msa_intake"]["content_identity"], selected["content_identity"])

  def test_first_record_chain_order_and_provenance_are_enforced(self):
    value = read_json(self.manifest)
    first_record = copy.deepcopy(value)
    entry = first_record["exports"][0]
    chain = entry["chains"][0]
    bad = self.root / "intake/assets/bad-first-record.a3m"
    _write_a3m(bad, "WRONG", "bad-hit")
    chain["unpaired_msa"] = {"path": bad.relative_to(self.root / "intake").as_posix(), "sha256": file_digest(bad)}
    first_record_path = self.manifest.parent / "first-record.json"
    write_json(first_record_path, first_record)
    with self.assertRaisesRegex(MsaIntakeError, "first record"):
      ServerMsaIntake(first_record_path)

    reordered = copy.deepcopy(value)
    full_entry = next(entry for entry in reordered["exports"] if entry["construct"] == "full")
    self.assertGreater(len(full_entry["chains"]), 1)
    full_entry["chains"] = list(reversed(full_entry["chains"]))
    reordered_path = self.manifest.parent / "reordered.json"
    write_json(reordered_path, reordered)
    plan = build_plan(self.data, ENVIRONMENT, _server_config(reordered_path))
    self.assertIn("server_msa_intake_unavailable", {row["reason"] for row in plan["exclusions"]})

    no_provenance = copy.deepcopy(value)
    no_provenance["exports"][0]["provenance"]["job_id"] = ""
    no_provenance_path = self.manifest.parent / "no-provenance.json"
    write_json(no_provenance_path, no_provenance)
    with self.assertRaisesRegex(MsaIntakeError, "job_id"):
      ServerMsaIntake(no_provenance_path)

  def test_full_construct_cannot_borrow_a_only_or_monomer_msa(self):
    value = read_json(self.manifest)
    value["exports"] = [row for row in value["exports"] if row["construct"] != "full"]
    no_full = self.manifest.parent / "no-full.json"
    write_json(no_full, value)
    plan = build_plan(self.data, ENVIRONMENT, _server_config(no_full))
    self.assertFalse(any(task.get("label", "").startswith("cdk4_fixture_1:") for task in plan["tasks"]))
    self.assertFalse(any(task.get("label", "").startswith("cdk4_fixture_2:") for task in plan["tasks"]))
    self.assertFalse(any(task["kind"] == "msa" and task["core"].get("strategy", "local") == "local"
                         for task in plan["tasks"]))
    self.assertEqual(sum(row["reason"] == "server_msa_intake_unavailable" for row in plan["exclusions"]), 2)

  def test_unsealed_stage_is_offline_idempotent_and_template_free(self):
    runs = self.root / "runs"
    script = Path(runtime.__file__)
    planned = subprocess.run([sys.executable, str(script), "plan", "--data-root", str(self.data),
                              "--run-root", str(runs), "--msa-source", "server_export",
                              "--msa-manifest", str(self.manifest), "--af3-python", sys.executable],
                             text=True, capture_output=True)
    self.assertEqual(planned.returncode, 0, planned.stdout + planned.stderr)
    executed = subprocess.run([sys.executable, str(script), "execute", "--run-root", str(runs), "--max-tasks", "5"],
                              text=True, capture_output=True)
    self.assertEqual(executed.returncode, 0, executed.stdout + executed.stderr)
    status = read_json(runs / "status.json")
    msa_runs = [row for row in status["runs"] if row["kind"] == "msa"]
    self.assertEqual(len(msa_runs), 5)
    self.assertTrue(all(row["status"] == "succeeded" for row in msa_runs))
    self.assertFalse(any(row["kind"] == "inference" and row["status"] == "succeeded" for row in status["runs"]))
    content_hashes = set()
    for run in msa_runs:
      attempt = Path(run["output_dir"])
      self.assertFalse((attempt / "dispatch.json").exists())
      provenance = read_json(attempt / "msa_provenance.json")
      self.assertEqual(provenance["status"], "verified")
      self.assertFalse(provenance["server_template_assets_transferred"])
      self.assertTrue(provenance["local_no_template_control_templates_empty"])
      for name in ("input.json", "af3"):
        path = attempt / name
        value = read_json(path if name.endswith(".json") else next(path.glob("*_data.json")))
        for entry in value["sequences"]:
          protein = entry.get("protein")
          if protein is not None:
            self.assertEqual(protein["templates"], [])
            self.assertNotIn("mmcifPath", protein)
            self.assertIn("unpairedMsaPath", protein)
            self.assertIn("pairedMsaPath", protein)
      content_hashes.add(provenance["content_identity"])
    self.assertEqual(len(content_hashes), 5)
    ledger = Ledger(runs / "ledger.sqlite3")
    task = next(row for row in ledger.tasks() if row["kind"] == "msa")
    result = runtime._execute_one(task, ledger, read_json(runs / "plan.json"), False)
    self.assertEqual(result["action"], "skipped")
    ledger.close()
    costs = read_json(runs / "cost_association.json")["rows"]
    msa_costs = [row for row in costs if row["kind"] == "msa"]
    self.assertTrue(all(row["cost_component"] == "frozen_server_msa_staging_wall" for row in msa_costs))
    self.assertTrue(all(row["external_server_msa_compute_cost"] == "not_measured_locally" for row in msa_costs))

  def test_cli_default_requires_export_and_help_needs_no_dockq(self):
    args = runtime.parser().parse_args(["plan", "--run-root", str(self.root / "default-runs")])
    self.assertEqual(args.msa_source, "server_export")
    self.assertIsNone(args.msa_manifest)
    with self.assertRaises(ValueError):
      runtime._key_environment(args)
    help_result = subprocess.run([sys.executable, str(Path(runtime.__file__)), "plan", "--help"],
                                 text=True, capture_output=True)
    self.assertEqual(help_result.returncode, 0, help_result.stderr)
    self.assertIn("--msa-manifest", help_result.stdout)

  def test_server_msa_seals_without_database_but_local_msa_requires_it(self):
    weights = self.root / "weights-manifest.json"
    write_json(weights, {"fixture": "weights"})
    base = ["plan", "--run-root", str(self.root / "seal-runs"), "--weights-manifest", str(weights),
            "--model-dir", str(self.root / "model"), "--gpu", "fixture-gpu", "--jax-version", "0.0.0"]
    server_args = runtime.parser().parse_args([*base, "--msa-source", "server_export",
                                                "--msa-manifest", str(self.manifest)])
    server_environment, server_config = runtime._key_environment(server_args)
    self.assertTrue(server_environment["sealed"])
    self.assertIsNone(server_environment["database_manifest_sha256"])
    self.assertFalse(server_config["database_identity_required"])
    self.assertIsNone(server_config["db_dir"])
    self.assertEqual(server_environment["server_msa_manifest_sha256"], file_digest(self.manifest))
    self.assertEqual(server_environment["weights_manifest_sha256"], file_digest(weights))
    self.assertEqual(server_environment["gpu"], "fixture-gpu")
    self.assertEqual(server_environment["jax_version"], "0.0.0")
    self.assertIn("adapter", server_environment["code"])
    self.assertIn("adapter_runtime", server_environment["code"])

    local_args = runtime.parser().parse_args([*base, "--msa-source", "local"])
    local_environment, local_config = runtime._key_environment(local_args)
    self.assertFalse(local_environment["sealed"])
    self.assertTrue(local_config["database_identity_required"])


if __name__ == "__main__":
  unittest.main()
