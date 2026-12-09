#!/usr/bin/env python3
"""Offline tests for catalog registration and bundle staging."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
REGISTER = REPO / "scripts" / "register_af3_assembly_template.py"
STAGE = REPO / "scripts" / "stage_af3_assembly_cluster_bundle.py"
BUILD = REPO / "scripts" / "build_af3_assembly_cluster_deployment.py"
FRAGMENT = REPO / "cluster" / "af3-assembly-pilot-8fc14fc-v1.template.fragment.json"
MANIFEST = REPO / "cluster" / "af3-assembly-pilot-8fc14fc-v1.deploy-manifest.json"
TEMPLATE = "af3-assembly-pilot-8fc14fc-v1"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _registration_root() -> Path:
    root = Path(tempfile.mkdtemp(prefix="af3-assembly-registration-test-"))
    overlay = root / ".cluster-mcp" / TEMPLATE
    (overlay / "scripts").mkdir(parents=True)
    (overlay / "registry").mkdir()
    (overlay / "scripts" / "run_af3_assembly_cluster_job.py").write_text("# synthetic entry\n", encoding="utf-8")
    shutil.copy2(REGISTER, overlay / "scripts" / REGISTER.name)
    shutil.copy2(FRAGMENT, overlay / "registry" / FRAGMENT.name)
    _write(root / "tools" / "slurm_mcp" / "templates.json", {
        "alpha": {"description": "synthetic", "entry": "alpha.py", "args": [],
                  "resources": {"slurm": {"seconds": 60, "cpus": 1, "memory_mib": 1024}},
                  "artifacts": {"summary": "run_summary.json"}},
        "beta": {"description": "synthetic", "entry": "beta.py", "args": [],
                 "resources": {"i1": {"seconds": 60, "min_free_mib": 1024}},
                 "artifacts": {"summary": "run_summary.json"}},
    })
    return root


def _generated_runtime_inputs(root: Path) -> dict[str, Path]:
    paths = {
        "cpp": root / "generated" / "cpp.cpython-312-x86_64-linux-gnu.so",
        "ccd": root / "generated" / "ccd.msgpack",
        "chemical": root / "generated" / "chemical_component_sets.msgpack",
    }
    paths["cpp"].parent.mkdir(parents=True)
    paths["cpp"].write_bytes(b"\x7fELF" + b"synthetic generated native module\n")
    paths["ccd"].write_bytes(b"synthetic generated CCD resource\n")
    paths["chemical"].write_bytes(b"synthetic generated chemical component sets\n")
    return paths


class RegistrationTest(unittest.TestCase):
    def test_dry_run_apply_and_idempotent_retry(self):
        root = _registration_root()
        print(f"offline test root: {root}")
        script = root / ".cluster-mcp" / TEMPLATE / "scripts" / REGISTER.name
        checked = subprocess.run([sys.executable, "-B", str(script), "--expected-before", "2"],
                                 text=True, capture_output=True, check=False)
        self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
        self.assertEqual(json.loads(checked.stdout)["status"], "would_register")
        catalog = root / "tools" / "slurm_mcp" / "templates.json"
        self.assertEqual(len(json.loads(catalog.read_text())), 2)
        applied = subprocess.run([sys.executable, "-B", str(script), "--apply",
                                  "--expected-before", "2"],
                                 text=True, capture_output=True, check=False)
        self.assertEqual(applied.returncode, 0, applied.stderr + applied.stdout)
        self.assertEqual(json.loads(applied.stdout)["status"], "registered")
        merged = json.loads(catalog.read_text())
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[TEMPLATE], json.loads(FRAGMENT.read_text())[TEMPLATE])
        retry = subprocess.run([sys.executable, "-B", str(script), "--apply",
                                "--expected-before", "3"],
                               text=True, capture_output=True, check=False)
        self.assertEqual(retry.returncode, 0, retry.stderr + retry.stdout)
        self.assertEqual(json.loads(retry.stdout)["status"], "already_registered")
        self.assertEqual(len(json.loads(catalog.read_text())), 3)

    def test_wrong_count_does_not_write(self):
        root = _registration_root()
        print(f"offline test root: {root}")
        script = root / ".cluster-mcp" / TEMPLATE / "scripts" / REGISTER.name
        catalog = root / "tools" / "slurm_mcp" / "templates.json"
        before = catalog.read_bytes()
        result = subprocess.run([sys.executable, "-B", str(script), "--apply",
                                 "--expected-before", "1"], text=True,
                                capture_output=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(catalog.read_bytes(), before)

    def test_bundle_matches_manifest_hashes(self):
        target = Path(tempfile.mkdtemp(prefix="af3-assembly-bundle-test-")) / "bundle"
        print(f"offline test target: {target}")
        result = subprocess.run([sys.executable, "-B", str(STAGE), "--manifest", str(MANIFEST),
                                 "--target", str(target)], text=True,
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertEqual(report["source_commit"], "8fc14fc2d3032396a8473f19761455b120073f52")
        self.assertEqual(len(report["files"]), 8)
        for row in report["files"]:
            self.assertTrue((target / row["path"]).is_file())

    def test_isolated_build_uses_only_git_archive_and_whitelist(self):
        root = Path(tempfile.mkdtemp(prefix="af3-assembly-build-test-"))
        target = root / "deployment"
        archive = root / "deployment.tar.gz"
        print(f"offline test root: {root}")
        result = subprocess.run([sys.executable, "-B", str(BUILD), "--target", str(target),
                                 "--archive", str(archive)], text=True,
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertEqual(report["stock"]["commit"], "8fc14fc2d3032396a8473f19761455b120073f52")
        self.assertEqual(report["stock"]["tree_object"], "ce0fb128a6b6822dc98c06abe60b17609324fd76")
        self.assertEqual(report["stock"]["file_count"], 365)
        self.assertEqual(len(report["overlay_files"]), 8)
        self.assertEqual(report["generated_runtime"]["status"], "unprovisioned")
        self.assertEqual(report["generated_runtime"]["files"], [])
        self.assertTrue(archive.is_file())
        self.assertFalse(any(path.name in {"__pycache__", ".venv", ".git", ".pytest_cache"}
                             for path in target.rglob("*")))
        stock_manifest = json.loads((target / "deployment" / "stock-files.json").read_text())
        self.assertEqual(stock_manifest["file_count"], 365)
        profile = json.loads((target / "profile.json").read_text())
        self.assertEqual(profile["source_manifest_sha256"], report["stock"]["manifest_sha256"])
        self.assertEqual(profile["source_tree_sha256"], report["stock"]["tree_sha256"])
        self.assertEqual(profile["launcher_sha256"],
                         "8a56a46e9d51ebc45ae651d2165787508555ee9148dee68ccd411968ae2fae58")
        self.assertEqual(profile["baseline_sha256"],
                         "e429c22a1d1f36306c644238c5dd0058b4d9b4d847da158a0a3d583917baa26a")

    def test_provisioned_build_keeps_stock_and_generated_runtime_disjoint(self):
        root = Path(tempfile.mkdtemp(prefix="af3-assembly-generated-build-test-"))
        target = root / "deployment"
        archive = root / "deployment.tar.gz"
        generated = _generated_runtime_inputs(root)
        print(f"offline test root: {root}")
        result = subprocess.run([
            sys.executable, "-B", str(BUILD), "--target", str(target),
            "--archive", str(archive),
            "--generated-cpp-so", str(generated["cpp"]),
            "--generated-ccd-msgpack", str(generated["ccd"]),
            "--generated-chemical-component-sets-msgpack", str(generated["chemical"]),
        ], text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertEqual(len(report["overlay_files"]), 8)
        self.assertEqual(report["stock"]["file_count"], 365)
        runtime = report["generated_runtime"]
        self.assertEqual(runtime["status"], "provisioned")
        self.assertEqual(len(runtime["files"]), 4)
        runtime_manifest_path = target / runtime["manifest"]
        runtime_manifest = json.loads(runtime_manifest_path.read_text())
        self.assertEqual(runtime_manifest["status"], "provisioned")
        self.assertEqual(runtime_manifest["file_count"], 4)
        self.assertEqual(len(runtime_manifest["files"]), 4)
        stock_manifest = json.loads((target / "deployment" / "stock-files.json").read_text())
        stock_paths = {row["path"] for row in stock_manifest["files"]}
        runtime_paths = {row["path"] for row in runtime_manifest["files"]}
        self.assertEqual(stock_manifest["file_count"], 365)
        self.assertFalse(stock_paths & runtime_paths)
        terms = next(row for row in runtime_manifest["files"]
                     if row["role"] == "output_terms_of_use")
        pinned_terms = next(row for row in stock_manifest["files"]
                            if row["path"] == "OUTPUT_TERMS_OF_USE.md")
        self.assertEqual(terms["path"], "src/alphafold3/OUTPUT_TERMS_OF_USE.md")
        self.assertEqual(terms["bytes"], pinned_terms["bytes"])
        self.assertEqual(terms["sha256"], pinned_terms["sha256"])
        for row in runtime_manifest["files"]:
            path = target / "stock" / row["path"]
            self.assertEqual(path.stat().st_size, row["bytes"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"])
        profile = json.loads((target / "profile.json").read_text())
        self.assertEqual(profile["generated_runtime_manifest"], runtime["manifest"])
        self.assertEqual(profile["generated_runtime_manifest_sha256"],
                         runtime["manifest_sha256"])
        self.assertTrue(archive.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
