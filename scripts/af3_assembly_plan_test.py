#!/usr/bin/env python3
"""Deterministic, local-only tests for assembly plan orchestration."""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from af3_assembly_plan_lib import (  # noqa: E402
    Ledger, artifact_manifest, build_plan, canonical_json, digest_object, file_digest,
    input_hash, read_json, reconcile, write_json,
)

ENVIRONMENT = {"code": {name: "sha256:" + "1" * 64 for name in ("fixture", "scorer", "launcher", "adapter", "template_prep", "baseline", "orchestrator")}, "weights_manifest_sha256": "sha256:" + "2" * 64,
               "database_manifest_sha256": "sha256:" + "3" * 64, "gpu": "deterministic-fixture", "sealed": True}
CONFIG = {"backend": "stock_attention_launcher_mode_off", "buckets": [128, 256],
          "data_pipeline": {"run_data_pipeline": True, "run_inference": False},
          "msa": {"source": "local", "manifest": None},
          "scoring": {"dockq_executable": "fixture-dockq", "expected_dockq_version": "2.1.3"}}


def _chain(chain_id: str, sequence: str) -> dict:
  return {"label_asym_id": chain_id, "auth_asym_id_values": [chain_id], "entity_id": "1",
          "sequence": sequence, "observed_residues": [], "modifications": [],
          "coverage": {"entity_residues": len(sequence), "observed_residues": len(sequence),
                       "label_seq_range": [1, len(sequence)], "auth_seq_range": [1, len(sequence)],
                       "missing_internal_label_seq_ids": []}}


def make_fixture(root: Path, *, duplicate: bool = False) -> None:
  manifest = root / "manifest"
  manifest.mkdir(parents=True)
  background = [{"label_asym_id": "Z", "comp_id": "ZN", "instance_key": [["Z", "1"]], "atom_count": 1}]
  descriptors = []
  for chain_id, sequence in (("A1", "MKTAYIAKQRQISFVKSHFSRQ"), ("A2", "MKTPEEVLEKRQISFVKSHFSRQ")):
    descriptors.append({"role": "A" + chain_id[-1], "label_asym_id": chain_id, "sequence": sequence,
                        "modifications": [], "cropping": [1, len(sequence)], "copy_count": 1})
  targets = []
  for index, partner in enumerate(("MVEYVKRQISFVKSHFSRQD", "MVEYAAAARQISFVKSHFSRQD"), 1):
    target_id = f"cdk4_fixture_{index}"
    chains = [_chain("A1", descriptors[0]["sequence"]), _chain("A2", descriptors[1]["sequence"]), _chain("B", partner)]
    reference_dir = root / "reference" / target_id
    reference_dir.mkdir(parents=True)
    reference = reference_dir / "experimental.cif"
    reference.write_text(f"data_FIX{index}\n_receptor_only_or_full_assembly\n" if False else f"data_FIX{index}\n_full_retrospective_fixture_{index}\n")
    chain_map = {"schema_version": 1, "target_id": target_id, "candidate_id": "cdk4_cyclin_d1",
                 "pdb_id": f"FIX{index}", "assembly_id": 1, "assembly_group_id": "af3a_cdk4_fixture",
                 "partner_id": f"protein_partner_{index}", "partner_type": "protein",
                 "receptor_chains": ["A1", "A2"], "partner_chains": ["B"], "roles": {}, "chains": chains,
                 "native_interfaces": [], "interface_status": "present", "cross_chain_pocket": True,
                 "reference": {"path": "experimental.cif", "sha256": file_digest(reference)}}
    write_json(reference_dir / "chain_map.json", chain_map)
    targets.append({"schema_version": 1, "target_id": target_id, "candidate_id": "cdk4_cyclin_d1",
                    "pdb_id": f"FIX{index}", "retrospective_fixture": True, "initial_release_date": "fixture",
                    "assembly_id": 1, "assembly_group_id": "af3a_cdk4_fixture", "partner_id": f"protein_partner_{index}",
                    "partner_type": "protein", "partner_identity": {"sequence": partner, "modifications": []},
                    "chains": chains, "fixed_background_components": background,
                    "native_interface_count": 1, "interface_status": "present", "cross_chain_pocket": True,
                    "eligibility_reasons": ["retrospective_fixture"]})
  if duplicate:
    original = targets[0]
    duplicate_target = json.loads(json.dumps(original))
    duplicate_target["target_id"] = "cdk4_fixture_duplicate"
    duplicate_target["pdb_id"] = "FIXD"
    reference_dir = root / "reference" / duplicate_target["target_id"]
    reference_dir.mkdir(parents=True)
    (reference_dir / "experimental.cif").write_bytes((root / "reference" / original["target_id"] / "experimental.cif").read_bytes())
    chain_map = read_json(root / "reference" / original["target_id"] / "chain_map.json")
    chain_map["target_id"] = duplicate_target["target_id"]
    chain_map["reference"]["sha256"] = file_digest(reference_dir / "experimental.cif")
    write_json(reference_dir / "chain_map.json", chain_map)
    targets.append(duplicate_target)
  (manifest / "targets.jsonl").write_text("".join(canonical_json(target) + "\n" for target in targets))
  assembly = {"schema_version": 1, "assembly_group_id": "af3a_cdk4_fixture", "candidate_id": "cdk4_cyclin_d1",
              "status": "eligible", "reference_target_ids": [target["target_id"] for target in targets],
              "distinct_partner_ids": sorted({target["partner_id"] for target in targets}),
              "receptor": descriptors, "ordered_receptor_chains": ["A1", "A2"],
              "fixed_background_components": background, "steps_3_to_5_eligible": True}
  (manifest / "assemblies.jsonl").write_text(canonical_json(assembly) + "\n")


def _labels(plan: dict) -> set[str]:
  return {task["label"] for task in plan["tasks"]}


class PlanTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.root = Path(self.temp.name)
    make_fixture(self.root)
    self.plan = build_plan(self.root, ENVIRONMENT, CONFIG)

  def tearDown(self):
    self.temp.cleanup()

  def test_representative_two_target_matrix(self):
    labels = _labels(self.plan)
    for target in ("cdk4_fixture_1", "cdk4_fixture_2"):
      for condition in ("full_no_template", "self_exp_intra", "self_exp_cross", "A_assembly_r10"):
        self.assertIn(f"{target}:{condition}", labels)
      for recycles in (1, 2, 4):
        for condition in ("mono", "mono_plus_A", "mono_plus_A_mask_matched"):
          self.assertIn(f"{target}:{condition}_r{recycles}", labels)
      other = "cdk4_fixture_2" if target.endswith("1") else "cdk4_fixture_1"
      self.assertIn(f"{target}:other_exp_cross_from_{other}", labels)
      self.assertIn(f"{target}:other_pred_cross_from_{other}", labels)
      for recycles in (1, 2, 4):
        for condition in ("mono_plus_other_pred", "mono_plus_other_pred_mask_matched"):
          self.assertIn(f"{target}:{condition}_from_{other}_r{recycles}", labels)
    self.assertEqual(sum(task["kind"] == "msa" for task in self.plan["tasks"]), 5)
    score_tasks = [task for task in self.plan["tasks"] if task["kind"] == "score"]
    self.assertEqual(len(score_tasks), 42)
    scored_inference = [task["core"]["inference_task"] for task in score_tasks]
    self.assertEqual(len(set(scored_inference)), 42)
    self.assertTrue(all(task["dependencies"] == [task["core"]["inference_task"]] for task in score_tasks))
    oracle = [task for task in self.plan["tasks"] if task["kind"] == "inference" and any(use["condition"] == "self_exp_cross" for use in task["uses"])]
    self.assertEqual(len(oracle), 2)
    self.assertTrue(all(use["oracle"] and use["analysis_partition"] == "oracle_diagnostic" for task in oracle for use in task["uses"]))
    for task in self.plan["tasks"]:
      if task["kind"] == "inference":
        self.assertEqual(task["core"]["seed"], 1)
        self.assertEqual(task["core"]["samples"], 5)
        self.assertEqual(task["core"]["trunk_forwards"], task["core"]["num_recycles"] + 1)
    again = build_plan(self.root, ENVIRONMENT, CONFIG)
    self.assertEqual({task["label"]: task.get("run_key") for task in self.plan["tasks"]},
                     {task["label"]: task.get("run_key") for task in again["tasks"]})

  def test_double_slot_mask_match_reuses_assets(self):
    for target in ("cdk4_fixture_1", "cdk4_fixture_2"):
      for recycles in (1, 2, 4):
        opened = next(task for task in self.plan["tasks"] if task.get("label") == f"{target}:mono_plus_A_r{recycles}")
        closed = next(task for task in self.plan["tasks"] if task.get("label") == f"{target}:mono_plus_A_mask_matched_r{recycles}")
        self.assertEqual(opened["core"]["template_task"], closed["core"]["template_task"])
        self.assertEqual(opened["core"]["policy_variant"], "open")
        self.assertEqual(closed["core"]["policy_variant"], "slot1_mask_closed")
    import run_af3_assembly_plan as runtime
    base = {"mode": "cross", "allowed_cross_chain_groups": [["A1", "A2"]], "slots": [
        {"slot": 0, "allowed_cross_chain_groups": []},
      {"slot": 1, "source": "assembly", "allowed_cross_chain_groups": [["A1", "A2"]]}]}
    matched = runtime._apply_policy_variant(base, "slot1_mask_closed")
    self.assertEqual(matched["mode"], "cross")
    self.assertEqual(matched["allowed_cross_chain_groups"], [])
    self.assertEqual(matched["slots"][0]["allowed_cross_chain_groups"], [])
    self.assertEqual(matched["slots"][1]["allowed_cross_chain_groups"], [])

  def test_input_and_source_file_dedupe(self):
    # Rebuild in a fresh fixture to exercise identical bytes at different paths.
    self.temp.cleanup()
    self.temp = tempfile.TemporaryDirectory()
    self.root = Path(self.temp.name)
    make_fixture(self.root, duplicate=True)
    plan = build_plan(self.root, ENVIRONMENT, CONFIG)
    full_msa = [task for task in plan["tasks"] if task["kind"] == "msa" and any(use["condition"] == "msa_full" for use in task["uses"])]
    merged = [task for task in full_msa if {"cdk4_fixture_1", "cdk4_fixture_duplicate"} <= {use["target_id"] for use in task["uses"]}]
    self.assertEqual(len(merged), 1)
    baseline = [task for task in plan["tasks"] if task["kind"] == "inference" and any(use["condition"] == "full_no_template" for use in task["uses"])]
    self.assertTrue(any({"cdk4_fixture_1", "cdk4_fixture_duplicate"} <= {use["target_id"] for use in task["uses"]} for task in baseline))
    self_assets = [task for task in plan["tasks"] if task["kind"] == "template" and task["core"]["operation"] == "assembly_only"
                   and any(use["condition"] == "self_exp_intra" for use in task["uses"])]
    self.assertTrue(any({"cdk4_fixture_1", "cdk4_fixture_duplicate"} <= {use["target_id"] for use in task["uses"]} for task in self_assets))

  def test_rejects_server_and_unknown_targets(self):
    targets = [json.loads(line) for line in (self.root / "manifest" / "targets.jsonl").read_text().splitlines()]
    targets[0]["origin"] = "server"
    targets[1]["candidate_id"] = "viral_server_target"
    (self.root / "manifest" / "targets.jsonl").write_text("".join(canonical_json(target) + "\n" for target in targets))
    plan = build_plan(self.root, ENVIRONMENT, CONFIG)
    self.assertIn("server_targets_are_excluded", {row["reason"] for row in plan["exclusions"]})
    self.assertIn("not_a_known_nonviral_candidate", {row["reason"] for row in plan["exclusions"]})
    self.assertFalse(any(task["kind"] == "inference" for task in plan["tasks"]))

  def test_empty_manifest_is_an_explicit_no_op(self):
    root = self.root / "empty"
    plan = build_plan(root, ENVIRONMENT, CONFIG)
    self.assertEqual(plan["tasks"], [])
    self.assertEqual(plan["exclusions"], [{"reason": "no_admitted_targets", "data_root": str(root.resolve())}])

  def test_blocked_group_keeps_only_step_2_tasks(self):
    path = self.root / "manifest" / "assemblies.jsonl"
    assembly = read_json(path)
    assembly["steps_3_to_5_eligible"] = False
    path.write_text(canonical_json(assembly) + "\n")
    plan = build_plan(self.root, ENVIRONMENT, CONFIG)
    labels = _labels(plan)
    self.assertIn("cdk4_fixture_1:full_no_template", labels)
    self.assertIn("cdk4_fixture_1:self_exp_cross", labels)
    self.assertFalse(any("A_assembly" in label or "mono_plus_" in label or "other_" in label for label in labels))
    self.assertIn("group_not_eligible_for_steps_3_to_5", {row["reason"] for row in plan["exclusions"]})

  def test_reference_hash_forms_preserve_full_equality(self):
    first = self.root / "reference" / "cdk4_fixture_1" / "chain_map.json"
    value = read_json(first)
    value["reference"]["sha256"] = value["reference"]["sha256"].removeprefix("sha256:")
    write_json(first, value)
    plan = build_plan(self.root, ENVIRONMENT, CONFIG)
    self.assertFalse(any(row["reason"].startswith("reference_hash") for row in plan["exclusions"]))
    value["reference"]["sha256"] = "0" * 64
    write_json(first, value)
    plan = build_plan(self.root, ENVIRONMENT, CONFIG)
    self.assertIn({"reason": "reference_hash_mismatch", "target_id": "cdk4_fixture_1"}, plan["exclusions"])
    value["reference"]["sha256"] = "sha256:truncated"
    write_json(first, value)
    plan = build_plan(self.root, ENVIRONMENT, CONFIG)
    self.assertIn("reference_hash_invalid", {row["reason"] for row in plan["exclusions"]})


class LedgerTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.root = Path(self.temp.name)

  def tearDown(self):
    self.temp.cleanup()

  def _task(self, key: str | None = None) -> dict:
    value = key or digest_object("one-key")
    return {"task_id": "task-1", "kind": "msa", "run_key": value, "input_hash": digest_object("input"),
            "dependencies": [], "uses": [], "core": {}}

  def test_dockq_version_is_explicit_and_unpinned_scoring_is_blocked(self):
    import run_af3_assembly_plan as runtime
    args = runtime.parser().parse_args(["plan", "--run-root", str(self.root / "runs")])
    self.assertIsNone(args.expected_dockq_version)
    task = self._task()
    task["kind"] = "score"
    ledger = Ledger(self.root / "ledger.sqlite3")
    self.addCleanup(ledger.close)
    ledger.sync_plan({"tasks": [task]})
    plan = {"key_environment": {"sealed": True}, "config": {"scoring_execution_blocker": "exact_full_dockq_version_required"}}
    result = runtime._execute_one(task, ledger, plan, False)
    self.assertEqual(result["action"], "blocked_scoring_contract")
    self.assertEqual(ledger.run(task["run_key"])["status"], "blocked")
    self.assertEqual(ledger.attempts(task["run_key"]), [])

  def test_transaction_prevents_duplicate_claims_and_preserves_retry_logs(self):
    task = self._task()
    initial = Ledger(self.root / "ledger.sqlite3")
    initial.sync_plan({"tasks": [task]})
    initial.close()
    def claim(_):
      ledger = Ledger(self.root / "ledger.sqlite3")
      try:
        return ledger.claim(task["run_key"])
      finally:
        ledger.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
      results = list(pool.map(claim, range(8)))
    self.assertEqual(sum(result is not None for result in results), 1)
    ledger = Ledger(self.root / "ledger.sqlite3")
    first = ledger.attempts(task["run_key"])[0]
    ledger.finish(task["run_key"], 1, exit_code=1, output_hash=None, error="fixture-failure", wall_seconds=1.0)
    second = ledger.claim(task["run_key"])
    self.assertIsNotNone(second)
    self.assertEqual(second["attempt_no"], 2)
    self.assertNotEqual(first["log_path"], second["log_path"])
    ledger.close()

  def test_artifact_reconciliation_and_tamper_detection(self):
    task = self._task()
    ledger = Ledger(self.root / "ledger.sqlite3")
    ledger.sync_plan({"tasks": [task]})
    claim = ledger.claim(task["run_key"])
    attempt = claim["output_dir"]
    (attempt / "af3").mkdir(parents=True)
    (attempt / "run_config.json").write_text("{}\n")
    write_json(attempt / "dispatch.json", {})
    (attempt / "af3" / "input.a3m").write_text(">query\nMKT\n")
    write_json(attempt / "af3" / "fixture_data.json", {"sequences": [{"protein": {"id": "A", "templates": [], "unpairedMsaPath": "input.a3m"}}]})
    manifest = artifact_manifest(task, attempt)
    write_json(attempt / "artifacts.json", manifest)
    output_hash = manifest["output_hash"]
    ledger.connection.execute("UPDATE attempts SET exit_code=0,output_hash=? WHERE run_key=?", (output_hash, task["run_key"]))
    ledger.connection.execute("UPDATE runs SET output_hash=?,pid=99999999 WHERE run_key=?", (output_hash, task["run_key"]))
    ledger.connection.execute("UPDATE attempts SET pid=99999999 WHERE run_key=?", (task["run_key"],))
    changes = reconcile(ledger)["changes"]
    self.assertIn({"run_key": task["run_key"], "action": "artifact_reconciled_succeeded"}, changes)
    self.assertEqual(ledger.run(task["run_key"])["status"], "succeeded")
    self.assertIsNone(ledger.claim(task["run_key"]))
    (attempt / "af3" / "input.a3m").write_text(">query\nCHANGED\n")
    reconcile(ledger)
    self.assertEqual(ledger.run(task["run_key"])["status"], "failed")
    self.assertIn("artifact_recheck_failed", ledger.attempts(task["run_key"])[-1]["error"])
    ledger.close()

  def _finish_msa(self, ledger, task, name):
    claim = ledger.claim(task["run_key"])
    attempt = claim["output_dir"]
    (attempt / "af3").mkdir(parents=True)
    (attempt / "run_config.json").write_text("{}\n")
    write_json(attempt / "dispatch.json", {})
    (attempt / "af3" / f"{name}.a3m").write_text(">query\nMKTAYIAKQRQ\n")
    write_json(attempt / "af3" / f"{name}_data.json", {"name": name, "sequences": [{"protein": {
        "id": "A1", "sequence": "MKTAYIAKQRQ", "modifications": [], "templates": [], "unpairedMsaPath": f"{name}.a3m"}}]})
    manifest = artifact_manifest(task, attempt)
    write_json(attempt / "artifacts.json", manifest)
    ledger.finish(task["run_key"], claim["attempt_no"], exit_code=0, output_hash=manifest["output_hash"])

  def test_resolved_msa_content_deduplicates_inference_keys(self):
    import run_af3_assembly_plan as runtime
    ledger = Ledger(self.root / "ledger.sqlite3")
    msa_tasks = []
    for index in range(2):
      key = digest_object(f"distinct-msa-{index}")
      task = {"task_id": f"msa-{index}", "kind": "msa", "run_key": key, "input_hash": digest_object(f"msa-input-{index}"),
              "dependencies": [], "uses": [], "core": {}}
      ledger.sync_plan({"tasks": [task]})
      self._finish_msa(ledger, task, f"name-{index}")
      msa_tasks.append(task)
    inference_tasks = []
    for index, msa_task in enumerate(msa_tasks):
      inference_tasks.append({"task_id": f"inference-{index}", "kind": "inference", "run_key": None,
          "input_hash": digest_object("same-logical-input"), "dependencies": [msa_task["task_id"]], "uses": [],
          "core": {"input_hash": digest_object("same-logical-input"), "msa_run_key": msa_task["run_key"],
                   "template_task": None, "num_recycles": 10, "trunk_forwards": 11, "backend": "stock"}})
    ledger.sync_plan({"tasks": inference_tasks})
    for task in inference_tasks:
      runtime._resolve_task(task, ledger, {"key_environment": ENVIRONMENT})
    self.assertIsNotNone(inference_tasks[0]["run_key"])
    self.assertEqual(inference_tasks[0]["run_key"], inference_tasks[1]["run_key"])
    ledger.close()

  def _finish_inference(self, ledger, task):
    claim = ledger.claim(task["run_key"])
    attempt = claim["output_dir"]
    (attempt / "af3").mkdir(parents=True)
    (attempt / "run_config.json").write_text("{}\n")
    write_json(attempt / "dispatch.json", {})
    write_json(attempt / "runtime_evidence.json", {})
    write_json(attempt / "input.json", {"name": "fixture"})
    (attempt / "af3" / "fixture_data.json").write_text("{}\n")
    with (attempt / "af3" / "fixture_ranking_scores.csv").open("w", newline="") as handle:
      writer = csv.writer(handle);writer.writerow(["seed", "sample", "ranking_score"]);writer.writerows([[1, sample, sample / 10] for sample in range(5)])
    for sample in range(5):
      directory = attempt / "af3" / f"seed-1_sample-{sample}";directory.mkdir()
      prefix = f"fixture_seed-1_sample-{sample}"
      (directory / f"{prefix}_model.cif").write_text("data_identical_model\n")
      (directory / f"{prefix}_confidences.json").write_text(json.dumps({"token_chain_ids": ["A1"] * 10}))
      (directory / f"{prefix}_summary_confidences.json").write_text(json.dumps({"ranking_score": sample / 10}))
    manifest = artifact_manifest(task, attempt)
    write_json(attempt / "artifacts.json", manifest)
    ledger.finish(task["run_key"], claim["attempt_no"], exit_code=0, output_hash=manifest["output_hash"])

  def test_reference_and_model_artifact_dedupe_in_scoring(self):
    import run_af3_assembly_plan as runtime
    reference = self.root / "reference.cif";reference.write_text("data_reference\n")
    chain_map = self.root / "chain_map.json";write_json(chain_map, {"reference": "same"})
    ledger = Ledger(self.root / "ledger.sqlite3")
    inference_tasks = []
    for index in range(2):
      task = {"task_id": f"inference-{index}", "kind": "inference", "run_key": digest_object(f"inference-{index}"),
              "input_hash": digest_object(f"inference-input-{index}"), "dependencies": [], "uses": [], "core": {}}
      ledger.sync_plan({"tasks": [task]});self._finish_inference(ledger, task);inference_tasks.append(task)
    score_tasks = []
    for index, inference_task in enumerate(inference_tasks):
      score_tasks.append({"task_id": f"score-{index}", "kind": "score", "run_key": None,
          "input_hash": digest_object(f"score-input-{index}"), "dependencies": [inference_task["task_id"]], "uses": [],
          "inference_task": inference_task["task_id"], "reference_path": str(reference), "chain_map_path": str(chain_map),
          "target_id": f"different-target-{index}", "core": {"reference_sha256": file_digest(reference),
              "chain_map_sha256": digest_object(read_json(chain_map)), "oracle": False, "analysis_partition": "retrospective_main",
              "scoring_config": CONFIG["scoring"], "scorer_code": ENVIRONMENT["code"]["scorer"]}})
    ledger.sync_plan({"tasks": score_tasks})
    for task in score_tasks:
      runtime._resolve_task(task, ledger, {"key_environment": ENVIRONMENT})
    self.assertIsNotNone(score_tasks[0]["run_key"])
    self.assertEqual(score_tasks[0]["run_key"], score_tasks[1]["run_key"])
    ledger.close()



FAKE_COMMAND = r'''#!/usr/bin/env python3
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--json_path');p.add_argument('--output_dir');p.add_argument('--run_data_pipeline');p.add_argument('--run_inference')
p.add_argument('--assembly-cif');p.add_argument('--input-json');p.add_argument('--output-dir');p.add_argument('--policy-out')
p.add_argument('--fixed-chain',action='append',default=[]);p.add_argument('--chain-map',action='append',default=[]);p.add_argument('--mode')
p.add_argument('--allowed-cross',action='append',default=[]);p.add_argument('--parent-assembly-id')
p.add_argument('--reference');p.add_argument('--run-dir');p.add_argument('--model');p.add_argument('--self-check',action='store_true')
p.add_argument('--output');p.add_argument('--expected-dockq-version');p.add_argument('--partner-type');p.add_argument('--dockq-executable')
p.add_argument('--run-alphafold');p.add_argument('--dispatch-report');p.add_argument('--af_unmask_spec')
full_argv=sys.argv[1:]
argv=full_argv[full_argv.index('--')+1:] if '--' in full_argv else []
a,_=p.parse_known_args([value for value in full_argv if value!='--'])
def sha(path):return 'sha256:'+hashlib.sha256(Path(path).read_bytes()).hexdigest()
if a.json_path:
 raw=Path(a.json_path).read_text();value=json.loads(raw)
 if not isinstance(value,dict):raise ValueError('fixture input is not an object: '+raw[:1000])
 name=value['name'];out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 if a.run_data_pipeline=='true':
  failure_marker=os.environ.get('FIXTURE_FAIL_MSA_ONCE')
  if failure_marker and not Path(failure_marker).exists():
   Path(failure_marker).write_text('intentional fixture failure\n');sys.exit(1)
  for entry in value['sequences']:
   protein=entry.get('protein')
   if protein:
    msa=out/(protein['id']+'.a3m');msa.write_text('>query\n'+protein['sequence']+'\n');protein['unpairedMsaPath']=msa.name;protein['templates']=[]
  (out/(name+'_data.json')).write_text(json.dumps(value))
 Path(a.dispatch_report).write_text(json.dumps({'schema':'grid_triattn_a100.cli/v1','mode':'off','run_alphafold':a.run_alphafold,'argv_after_dashdash':argv}))
 if a.run_inference=='true' and a.af_unmask_spec:
  print('AF3 assembly adapter active: mode=fixture')
  hasher=hashlib.sha256()
  for entry in value['sequences']:
   protein=entry.get('protein')
   if protein:
    for template in protein.get('templates',[]):hasher.update((Path(a.json_path).parent/template['mmcifPath']).read_bytes())
  print('AF3 assembly template tensor digest before embedding: sha256:'+hasher.hexdigest())
 if a.run_inference=='true':
  (out/(name+'_data.json')).write_text(json.dumps(value))
  for sample in range(5):
   directory=out/f'seed-1_sample-{sample}';directory.mkdir()
   prefix=f'{name}_seed-1_sample-{sample}'
   (directory/(prefix+'_model.cif')).write_text('data_fixture\n'+json.dumps(value,sort_keys=True)+'\n')
   (directory/(prefix+'_confidences.json')).write_text(json.dumps({'token_chain_ids':['A1']*10+['A2']*10+['B']*10}))
   (directory/(prefix+'_summary_confidences.json')).write_text(json.dumps({'ranking_score':sample/10}))
  with (out/(name+'_ranking_scores.csv')).open('w',newline='') as handle:
   writer=csv.writer(handle);writer.writerow(['seed','sample','ranking_score']);writer.writerows([[1,sample,sample/10] for sample in range(5)])
elif a.assembly_cif:
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);chains=out/'chains';chains.mkdir(exist_ok=True)
 value=json.loads(Path(a.input_json).read_text());sequences={entry['protein']['id']:entry['protein']['sequence'] for entry in value['sequences'] if 'protein' in entry}
 source=Path(a.assembly_cif)
 single={'slot':0,'source':'single_chain','chains':a.fixed_chain,'templates_by_chain':{},'chain_map':{},'query_to_template':{},'allowed_cross_chain_groups':[],'geometry_valid':True,'source_digest':sha(source)}
 for chain in a.fixed_chain:
  path=chains/(chain+'.mmcif');path.write_text('data_receptor_copy\n'+chain+'\n');single['templates_by_chain'][chain]=Path(os.path.relpath(path,Path(a.policy_out).parent)).as_posix();single['chain_map'][chain]=chain;single['query_to_template'][chain]={str(index):index for index in range(len(sequences[chain]))}
 slots=[single]
 if a.mode=='cross':
  receptor=out/'receptor-only.mmcif';rows=['data_receptor_only\nloop_\n_atom_site.group_PDB\n_atom_site.label_asym_id\n_atom_site.auth_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_pdb_ins_code\n_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.type_symbol\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n']
  for index,chain in enumerate(a.fixed_chain):rows.append(f'ATOM {chain} {chain} 1 1 1 ? ALA CA C 0 0 {index}\n')
  receptor.write_text(''.join(rows));source_rel=Path(__import__('os').path.relpath(receptor,Path(a.policy_out).parent)).as_posix()
  assembly={**single,'slot':1,'source':'assembly','templates_by_chain':{chain:source_rel for chain in a.fixed_chain},'allowed_cross_chain_groups':[item.split(',') for item in a.allowed_cross],'source_digest':sha(receptor)};slots.append(assembly)
 all_ids=[entry.get('protein',entry.get('ligand'))['id'] for entry in value['sequences']]
 policy={'schema':'af3.assembly_template_policy/v1','mode':a.mode,'independent_template_copies':True,'parent_assembly_id':a.parent_assembly_id,'fixed_chains':a.fixed_chain,'variable_chains':sorted(set(all_ids)-set(a.fixed_chain)),'allowed_cross_chain_groups':[item.split(',') for item in a.allowed_cross] if a.mode=='cross' else [],'slots':slots,'template_digest':sha(source)}
 Path(a.policy_out).write_text(json.dumps(policy))
elif a.output:
 passed=bool(a.self_check);Path(a.output).write_text(json.dumps({'schema_version':1,'status':'ok','top1':{'status':'ok'},'all_samples':[{'status':'ok'} for _ in range(5)],'self_check':{'passed':passed} if a.self_check else None}))
'''


class EndToEndTests(unittest.TestCase):
  def test_fake_execution_reconciles_without_resubmission(self):
    self.temp = tempfile.TemporaryDirectory()
    try:
      root = Path(self.temp.name)
      data = root / "data";make_fixture(data)
      runs = root / "runs"
      fake = root / "fake.py";fake.write_text(FAKE_COMMAND);fake.chmod(0o755)
      model = root / "model";model.mkdir();(model / "params").write_text("fixture-weights")
      db = root / "db";db.mkdir();(db / "fixture.fasta").write_text(">fixture\nMKT\n")
      weights = root / "weights.json";weights.write_text('{"fixture":"weights-v1"}')
      database = root / "database.json";database.write_text('{"fixture":"database-v1"}')
      script = Path(__file__).with_name("run_af3_assembly_plan.py")
      common = ["--data-root", str(data), "--run-root", str(runs), "--launcher", str(fake), "--adapter", str(fake),
                "--template-prep", str(fake), "--scorer", str(fake), "--af3-python", sys.executable,
                "--msa-source", "local",
                "--model-dir", str(model), "--db-dir", str(db), "--weights-manifest", str(weights),
                "--database-manifest", str(database), "--gpu", "fixture-gpu", "--jax-version", "fixture-jax", "--dockq-executable", str(fake),
                "--expected-dockq-version", "2.1.3",
                "--buckets", "128,256"]
      import subprocess
      os.environ["FIXTURE_FAIL_MSA_ONCE"] = str(root / "fail-msa-once")
      planned = subprocess.run([sys.executable, str(script), "plan", *common], text=True, capture_output=True)
      self.assertEqual(planned.returncode, 0, planned.stdout + planned.stderr)
      self.assertIn('"tasks":', planned.stdout)
      executed = subprocess.run([sys.executable, str(script), "execute", "--data-root", str(data), "--run-root", str(runs)], text=True, capture_output=True)
      self.assertEqual(executed.returncode, 0, executed.stdout + executed.stderr)
      status = read_json(runs / "status.json")
      self.assertEqual(sum(run["kind"] == "msa" and run["status"] == "failed" for run in status["runs"]), 1)
      self.assertTrue(status["unresolved_task_ids"])
      self.assertFalse(any(run["kind"] == "inference" and run["status"] == "failed" for run in status["runs"]))
      os.environ.pop("FIXTURE_FAIL_MSA_ONCE")
      recovered = subprocess.run([sys.executable, str(script), "execute", "--retry-failed", "--data-root", str(data), "--run-root", str(runs)], text=True, capture_output=True)
      self.assertEqual(recovered.returncode, 0, recovered.stdout + recovered.stderr)
      status = read_json(runs / "status.json")
      failed = [run for run in status["runs"] if run["status"] != "succeeded"]
      failure_logs = []
      for run in failed:
        for attempt in run["attempts"]:
          log_path = Path(attempt["log_path"])
          if log_path.is_file():
            failure_logs.append(log_path.read_text()[-4000:])
      self.assertEqual(failed, [], executed.stdout + executed.stderr + recovered.stdout + recovered.stderr + canonical_json(failed) + "\n".join(failure_logs))
      self.assertEqual(status["unresolved_task_ids"], [])
      submissions_before = sum(len(run["attempts"]) for run in status["runs"])
      again = subprocess.run([sys.executable, str(script), "execute", "--data-root", str(data), "--run-root", str(runs)], text=True, capture_output=True, check=True)
      self.assertIn('"submissions":0', again.stdout)
      status_after = read_json(runs / "status.json")
      submissions_after = sum(len(run["attempts"]) for run in status_after["runs"])
      self.assertEqual(submissions_after, submissions_before)
      costs = read_json(runs / "cost_association.json")
      self.assertTrue(any(row["kind"] == "inference" and row["associated_target_ids"] for row in costs["rows"]))
      controls = read_json(runs / "control_evidence.json")["controls"]
      self.assertEqual(len(controls), 14)
      self.assertTrue(all(row["status"] == "verified" and row["asset_identity_equal"] and row["tensor_digest_equal"]
                          and row["declared_assembly_masks_cleared"] for row in controls), canonical_json(controls))
      mixed = [row for row in controls if len(row["closed_slot_masks"]) == 3]
      self.assertEqual(len(mixed), 12)
      self.assertTrue(all(row["closed_slot_masks"][-1]["source"] == "assembly"
                          and not row["closed_slot_masks"][-1]["allowed_cross_chain_groups"] for row in mixed))
    finally:
      os.environ.pop("FIXTURE_FAIL_MSA_ONCE", None)
      self.temp.cleanup()


if __name__ == "__main__":
  unittest.main()
