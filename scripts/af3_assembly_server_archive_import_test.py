#!/usr/bin/env python3
"""Offline regression tests for frozen AlphaFold Server archive import."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from af3_assembly_msa_intake import MsaIntakeError, ServerMsaIntake  # noqa: E402
from af3_assembly_plan_lib import build_plan  # noqa: E402
from af3_assembly_plan_test import CONFIG, ENVIRONMENT, make_fixture  # noqa: E402
from af3_assembly_server_archive_import import (  # noqa: E402
    _canonical_submission_hash,
    _expected_constructs,
    import_archives,
    main as importer_main,
)


def _file_digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_archive(server_root: Path, construct: dict, *, suffix: str = "", template: bool = False,
                   template_values: list[bool] | None = None, extra: dict | None = None,
                   submission_seed: list | None = None, request_seed: list | None = None) -> Path:
  name = f"msa-{construct['construct']}-{construct['construct_id'].replace(':', '-')}{suffix}"
  name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
  flags = template_values if template_values is not None else [template] * len(construct["chains"])
  submission = {
      "dialect": "alphafoldserver",
      "modelSeeds": submission_seed if submission_seed is not None else ["1"],
      "name": name,
      "sequences": [{"proteinChain": {"count": 1, "sequence": chain["sequence"],
                                      "useStructureTemplate": flag}}
                    for chain, flag in zip(construct["chains"], flags)],
      "version": 3,
  }
  submission.update(extra or {})
  identity = _canonical_submission_hash(submission).removeprefix("sha256:")
  directory = server_root / identity
  directory.mkdir(parents=True)
  (directory / "submission.json").write_text(json.dumps(submission, indent=2) + "\n", encoding="utf-8")

  archive_path = directory / "result.zip"
  request = copy.deepcopy(submission)
  if request_seed is not None:
    request["modelSeeds"] = request_seed
  request_member = f"{name}_job_request.json"
  a3m_members = []
  with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("terms_of_use.md", "fixture terms\n")
    archive.writestr(request_member, json.dumps([request], indent=1) + "\n")
    for index, chain in enumerate(construct["chains"]):
      letter = chr(ord("a") + index)
      for kind in ("paired", "unpaired"):
        member = f"msas/{name}_{kind}_msa_chains_{letter}.a3m"
        archive.writestr(member, f">query\n{chain['sequence']}\n>hit_{kind}_{letter}\n{chain['sequence']}\n")
        a3m_members.append(member)
  receipt = {
      "a3m_members": a3m_members,
      "archive_bytes": archive_path.stat().st_size,
      "canonical_submission_sha256": identity,
      "download_name": f"{name}.zip",
      "job_name": name,
      "json_members": [request_member],
      "model_count": 5,
      "result_url": f"https://alphafoldserver.example/fold/{identity[:16]}",
      "server_job_id": f"job-{identity[:16]}",
      "sha256": _file_digest(archive_path),
      "status": "downloaded",
      "summary_confidence_count": 5,
  }
  (directory / "job.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  return directory


class ServerArchiveImportTests(unittest.TestCase):
  def setUp(self):
    self.root = Path(tempfile.mkdtemp(prefix="af3-server-archive-test.", dir="/tmp"))
    self.data = self.root / "data"
    make_fixture(self.data)
    self.expected = _expected_constructs(self.data)
    self.server = self.root / "server"
    self.server.mkdir()

  def _import(self, *, materialize: bool = True, require_complete: bool = False) -> dict:
    output = self.root / "intake" / "server.json"
    materialize_dir = self.root / "intake" / "assets" if materialize else None
    result = import_archives(self.data, self.server, output, materialize_dir)
    if require_complete and result["missing"]:
      raise MsaIntakeError(f"Missing MSA constructs: {result['missing']}")
    return result

  def _server_plan(self, manifest: Path) -> dict:
    config = copy.deepcopy(CONFIG)
    config["msa"] = {"source": "server_export", "manifest": str(manifest)}
    return build_plan(self.data, ENVIRONMENT, config)

  def test_real_archive_contract_imports_all_constructs_and_stages_in_plan(self):
    for construct in self.expected:
      _write_archive(self.server, construct)
    result = self._import(require_complete=True)
    self.assertEqual(result["expected"], 5)
    self.assertEqual(result["exports"], 5)
    self.assertEqual(result["imported_constructs"], 5)
    self.assertEqual(result["missing"], [])
    manifest = Path(result["manifest"])
    value = json.loads(manifest.read_text(encoding="utf-8"))
    self.assertEqual(len(value["exports"]), 5)
    self.assertEqual(value["archive_import"]["missing_constructs"], [])
    for export in value["exports"]:
      provenance = export["provenance"]
      self.assertEqual(provenance["model_seeds"], [1])
      self.assertEqual(provenance["server_dialect"], "alphafoldserver")
      self.assertEqual(provenance["server_version"], "3")
      self.assertEqual(provenance["template_policy"]["mode"], "no_structure_templates")
      self.assertFalse(any(provenance["template_policy"]["chain_use_structure_template"]))
      self.assertEqual(provenance["template_policy"]["binding_source"], "job_request")
      self.assertTrue(provenance["archive_sha256"].startswith("sha256:"))
      self.assertTrue(provenance["submission_sha256"].startswith("sha256:"))
      self.assertTrue(provenance["job_request_sha256"].startswith("sha256:"))
    self.assertEqual(len(ServerMsaIntake(manifest).records), 5)
    plan = self._server_plan(manifest)
    self.assertEqual(plan["exclusions"], [])
    self.assertEqual(len([task for task in plan["tasks"] if task["kind"] == "msa"]), 5)

    cli_output = self.root / "intake" / "cli.json"
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = importer_main(["--data-root", str(self.data), "--server-root", str(self.server),
                              "--output-manifest", str(cli_output), "--materialize-dir",
                              str(self.root / "intake" / "cli-assets"), "--require-complete"])
    self.assertEqual(status, 0, stdout.getvalue() + stderr.getvalue())
    self.assertEqual(json.loads(stdout.getvalue())["exports"], 5)

  def test_two_template_policies_are_distinct_but_same_policy_is_ambiguous(self):
    for construct in self.expected:
      _write_archive(self.server, construct)
    full = next(row for row in self.expected if row["construct"] == "full")
    _write_archive(self.server, full, suffix="-default", template=True)
    result = self._import(require_complete=True)
    self.assertEqual(result["exports"], 6)
    self.assertEqual(result["imported_constructs"], 5)
    intake = ServerMsaIntake(Path(result["manifest"]))
    base_input = {"sequences": [{"protein": {"id": chain["id"], "sequence": chain["sequence"],
                                             "modifications": chain["modifications"], "templates": []}}
                                for chain in full["chains"]]}
    off = intake.require(full["construct"], full["construct_id"], base_input, full["input_hash"],
                         template_policy="no_structure_templates")
    default = intake.require(full["construct"], full["construct_id"], base_input, full["input_hash"],
                             template_policy="server_default_templates")
    self.assertEqual(off["provenance"]["template_policy"]["mode"], "no_structure_templates")
    self.assertEqual(default["provenance"]["template_policy"]["mode"], "server_default_templates")
    self.assertNotEqual(off["content_identity"], default["content_identity"])
    with self.assertRaisesRegex(MsaIntakeError, "exactly one"):
      intake.require(full["construct"], full["construct_id"], base_input, full["input_hash"])

    _write_archive(self.server, full, suffix="-duplicate", extra={"note": "same policy duplicate"})
    with self.assertRaisesRegex(MsaIntakeError, "Ambiguous.*no_structure_templates"):
      self._import()

  def test_seed_and_template_representation_are_strict(self):
    full = next(row for row in self.expected if row["construct"] == "full")
    _write_archive(self.server, full, submission_seed=["2"])
    with self.assertRaisesRegex(MsaIntakeError, r"modelSeeds exactly to \[1\]"):
      self._import()

    other = Path(tempfile.mkdtemp(prefix="af3-server-archive-seed-test.", dir="/tmp"))
    other_data = other / "data"
    make_fixture(other_data)
    other_server = other / "server"
    other_server.mkdir()
    flags = [True, False] + [False] * (len(full["chains"]) - 2)
    _write_archive(other_server, full, template_values=flags)
    with self.assertRaisesRegex(MsaIntakeError, "uniformly"):
      import_archives(other_data, other_server, other / "intake.json", other / "assets")

  def test_integer_and_string_seed_representations_bind_the_same_real_seed(self):
    for construct in self.expected:
      if construct is self.expected[0]:
        _write_archive(self.server, construct, request_seed=[1])
      else:
        _write_archive(self.server, construct)
    result = self._import(require_complete=True)
    self.assertEqual(result["exports"], 5)


if __name__ == "__main__":
  unittest.main()
