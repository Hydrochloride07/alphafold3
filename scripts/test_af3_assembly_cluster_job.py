#!/usr/bin/env python3
"""Offline integration tests for the typed cluster overlay."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import uuid
import venv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import af3_assembly_generated_runtime as generated_runtime  # noqa: E402
import run_af3_assembly_cluster_job as cluster_job  # noqa: E402


REPO = Path(__file__).resolve().parents[1]
JOB = REPO / "scripts" / "run_af3_assembly_cluster_job.py"
ADAPTER = REPO / "scripts" / "run_af3_assembly_cluster_adapter.py"
SNAPSHOT = "8fc14fc000000000000000000000000000000000"
CPP_MODULES = [
    "cif_dict", "fasta_iterator", "indexing", "json_serialize", "membership",
    "mkdssp", "mmcif_atom_site", "mmcif_layout", "mmcif_struct_conn",
    "mmcif_utils", "msa_conversion", "msa_features", "msa_profile", "string_array",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fake_python(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "args=sys.argv[1:]\n"
        "if '-c' in args:\n"
        " if os.environ.get('FAKE_CPP_MISSING'):\n"
        "  print('cpp ABI missing indexing', file=sys.stderr); raise SystemExit(1)\n"
        " print(json.dumps({'python':'3.12.0','package':os.environ['FAKE_PACKAGE'],"
        "'native_module':os.environ['FAKE_NATIVE'],'jax':'fake','gpu_devices':1,"
        "'libcifpp_data_dir':os.environ.get('LIBCIFPP_DATA_DIR'),"
        "'libcifpp_components_exists':bool(os.environ.get('LIBCIFPP_DATA_DIR')) and "
        "pathlib.Path(os.environ['LIBCIFPP_DATA_DIR'],'components.cif').is_file(),"
        "'meta_path':['fake'],"
        "'cpp_abi':{'status':'passed','modules':" + repr(CPP_MODULES) + ","
        "'checks':{'nonzero_indices':[0,2],'membership_isin':[False,True],"
        "'string_array_isin':[False,True]}}}))\n"
        " raise SystemExit(0)\n"
        "out=next(pathlib.Path(a.split('=',1)[1]) for a in args if a.startswith('--output_dir='))\n"
        "dispatch=pathlib.Path(args[args.index('--dispatch-report')+1])\n"
        "dispatch.parent.mkdir(parents=True,exist_ok=True)\n"
        "dispatch.write_text(json.dumps({'status':'fake_launcher_ok',"
        "'libcifpp_data_dir':os.environ.get('LIBCIFPP_DATA_DIR')})+'\\n')\n"
        "(out/'fake').mkdir(parents=True,exist_ok=True)\n"
        "if '--run_data_pipeline=true' in args:\n"
        " (out/'fake'/'pilot_data.json').write_text(json.dumps({'name':'pilot','sequences':"
        "[{'protein':{'id':'A','sequence':'AA'}},{'protein':{'id':'B','sequence':'BB'}}],"
        "'modelSeeds':[1]})+'\\n')\n"
        "else:\n"
        " (out/'fake'/'model.cif').write_text('data_fake\\n')\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _policy(mode: str) -> dict:
    groups = [["A", "B"]] if mode == "cross" else []
    return {
        "schema": "af3.assembly_template_policy/v1",
        "mode": mode,
        "independent_template_copies": True,
        "parent_assembly_id": "pilot-8fc14fc",
        "fixed_chains": ["A", "B"],
        "variable_chains": [],
        "slots": [{
            "slot": 0,
            "source": "assembly",
            "chains": ["A", "B"],
            "templates_by_chain": {"A": "templates/ab.cif", "B": "templates/ab.cif"},
            "chain_map": {"A": "A", "B": "B"},
            "query_to_template": {"A": {"0": 0}, "B": {"0": 1}},
            "allowed_cross_chain_groups": groups,
            "geometry_valid": True,
            "source_digest": "sha256:" + "1" * 64,
        }],
        "allowed_cross_chain_groups": groups,
        "template_digest": "sha256:" + "2" * 64,
    }


def _stock_manifest(stock: Path, commit: str, exclude: set[str] | None = None) -> dict:
    files = []
    total = 0
    exclude = exclude or set()
    for path in sorted(stock.rglob("*")):
        if path.is_file():
            relative = path.relative_to(stock).as_posix()
            if relative in exclude:
                continue
            files.append({"path": relative, "bytes": path.stat().st_size, "sha256": _sha(path)})
            total += path.stat().st_size
    tree = hashlib.sha256()
    for row in files:
        tree.update(row["path"].encode() + b"\0" + row["sha256"].encode() + b"\0")
    return {"schema": "af3.assembly_cluster_stock_manifest/v1", "commit": commit,
            "tree_object": "1" * 40, "tree_sha256": tree.hexdigest(),
            "file_count": len(files), "bytes": total, "files": files}


def _probe_env(overlay: Path) -> dict[str, str]:
    package = overlay / "stock" / "src" / "alphafold3"
    return {
        **os.environ,
        "FAKE_PACKAGE": str(package / "__init__.py"),
        "FAKE_NATIVE": str(package / "cpp.cpython-312-x86_64-linux-gnu.so"),
    }


def _write_profile(overlay: Path, profile: dict) -> None:
    _write(overlay / "profile.json", profile)


def _repin_runtime_manifest(overlay: Path) -> None:
    profile = json.loads((overlay / "profile.json").read_text())
    profile["generated_runtime_manifest_sha256"] = _sha(
        overlay / "deployment" / "generated-runtime-files.json")
    _write_profile(overlay, profile)


def _make_root(*, db: bool = True, smoke: bool = True,
               msa_source: str = "none", precomputed_msa: bool = False,
               paired_msa: bool = False, libcifpp: bool = False) -> Path:
    root = Path(tempfile.mkdtemp(prefix="af3-assembly-cluster-test-"))
    overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
    scripts = overlay / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(JOB, scripts / JOB.name)
    shutil.copy2(ADAPTER, scripts / ADAPTER.name)
    shutil.copy2(Path(__file__).with_name("af3_assembly_generated_runtime.py"),
                 scripts / "af3_assembly_generated_runtime.py")
    source = overlay / "stock"
    (source / "scripts").mkdir(parents=True)
    launcher = source / "scripts" / "run_af3_grid_triattn_a100.py"
    launcher.write_text("# synthetic fake launcher\n", encoding="utf-8")
    baseline = source / "run_alphafold.py"
    baseline.write_text("def main(argv):\n  return 0\nflags.mark_flags_as_required(['output_dir'])\n", encoding="utf-8")
    (source / "OUTPUT_TERMS_OF_USE.md").write_text(
        "# synthetic output terms of use\n", encoding="utf-8")
    package = source / "src" / "alphafold3"
    package.mkdir(parents=True)
    package.joinpath("__init__.py").write_text("", encoding="utf-8")
    package.joinpath("cpp.cpython-312-x86_64-linux-gnu.so").write_bytes(
        b"\x7fELF" + b"fake native module\n")
    converters = package / "constants" / "converters"
    converters.mkdir(parents=True)
    converters.joinpath("ccd.msgpack").write_bytes(b"fake ccd msgpack\n")
    converters.joinpath("chemical_component_sets.msgpack").write_bytes(
        b"fake chemical component sets\n")
    fake_python = root / "fake-python"
    _fake_python(fake_python)
    data = root / "data"
    (data / "policies" / "templates").mkdir(parents=True)
    (data / "policies" / "templates" / "ab.cif").write_text("data_ab\n", encoding="utf-8")
    _write(data / "policies" / "intra.json", _policy("intra"))
    _write(data / "policies" / "cross.json", _policy("cross"))
    fold = {"name": "pilot_fold", "modelSeeds": [1], "sequences": [
        {"protein": {"id": "A", "sequence": "AA"}},
        {"protein": {"id": "B", "sequence": "BB"}},
    ]}
    smoke_fold = json.loads(json.dumps(fold))
    prepared_fold = json.loads(json.dumps(fold))
    if precomputed_msa:
        (data / "prepared" / "msas").mkdir(parents=True)
        for chain_id in ("A", "B"):
            (data / "prepared" / "msas" / f"{chain_id}.a3m").write_text(
                f">query\n{'AA' if chain_id == 'A' else 'BB'}\n", encoding="utf-8")
            if paired_msa:
                (data / "prepared" / "msas" / f"{chain_id}.paired.a3m").write_text(
                    f">query\n{'AA' if chain_id == 'A' else 'BB'}\n", encoding="utf-8")
        for entry in prepared_fold["sequences"]:
            protein = entry["protein"]
            protein["unpairedMsaPath"] = f"msas/{protein['id']}.a3m"
            protein["pairedMsaPath"] = (f"msas/{protein['id']}.paired.a3m"
                                        if paired_msa else "")
    _write(data / "input.json", fold)
    _write(data / "prepared" / "prepared_data.json", prepared_fold)
    _write(data / "prepared" / "smoke_data.json", smoke_fold)
    for name in ("model", "db"):
        (root / name).mkdir()
    if libcifpp:
        resource = data / "resources" / "libcifpp"
        resource.mkdir(parents=True)
        resource.joinpath("components.cif").write_text(
            "data_synthetic\n_chem_comp.id ABC\n", encoding="utf-8")
    runtime_rows = []
    for role, relative in generated_runtime.ROLE_PATHS.items():
        path = source / relative
        if role in generated_runtime.STOCK_RESOURCE_ROLE_PATHS:
            shutil.copyfile(source / generated_runtime.STOCK_SOURCE_PATHS[role], path)
        runtime_rows.append({"role": role, "path": relative.as_posix(),
                             "bytes": path.stat().st_size, "sha256": _sha(path),
                             "origin": "offline synthetic test artifact"})
    runtime_manifest = {
        "schema": generated_runtime.SCHEMA,
        "stock_commit": SNAPSHOT,
        "status": "provisioned",
        "file_count": len(runtime_rows),
        "artifact_set_sha256": generated_runtime.artifact_set_sha256(runtime_rows),
        "files": runtime_rows,
    }
    runtime_manifest_path = overlay / "deployment" / "generated-runtime-files.json"
    _write(runtime_manifest_path, runtime_manifest)
    stock_manifest = _stock_manifest(
        source, SNAPSHOT,
        {relative.as_posix() for relative in generated_runtime.ROLE_PATHS.values()})
    stock_manifest_path = overlay / "deployment" / "stock-files.json"
    _write(stock_manifest_path, stock_manifest)
    profile = {
        "schema": "af3.assembly_cluster_profile/v5",
        "profile_id": "af3-assembly-pilot-8fc14fc-v1",
        "source_snapshot_id": "8fc14fc",
        "source_commit": SNAPSHOT,
        "source_root": str(source),
        "source_manifest_sha256": _sha(stock_manifest_path),
        "source_tree_sha256": stock_manifest["tree_sha256"],
        "generated_runtime_manifest": "deployment/generated-runtime-files.json",
        "generated_runtime_manifest_sha256": _sha(runtime_manifest_path),
        "af3_python": str(fake_python),
        "baseline": str(baseline),
        "baseline_sha256": _sha(baseline),
        "launcher_sha256": _sha(launcher),
        "package_root": str(package),
        "model_dir": str(root / "model"),
        "msa_source": msa_source,
        "data_root": str(data),
        "input_json": "input.json",
        "prepared_data": "prepared/prepared_data.json",
        "policies": {"intra": "policies/intra.json", "cross": "policies/cross.json"},
        "flash_attention_implementation": "triton",
        "buckets": [128, 256],
        "time_cap_seconds": 300,
        "resource_gates": {
            action: {"status": "approved", "evidence": "offline synthetic approval"}
            for action in ("pipeline", "smoke_pipeline", "smoke_stock", "smoke_intra", "smoke_cross",
                           "stock", "intra", "cross")
        },
    }
    if db:
        profile["db_dir"] = str(root / "db")
    if libcifpp:
        profile["libcifpp_data_dir"] = "resources/libcifpp"
    if msa_source == "precomputed_af3_full_msa":
        profile["smoke_prepared_data"] = "prepared/smoke_data.json"
    if smoke:
        profile["inference_smoke"] = {
            "status": "enabled", "msa_mode": "empty_custom_msa",
            "target": "synthetic_benign_cdk4_smoke",
        }
    _write(overlay / "profile.json", profile)
    return root


class ClusterJobTest(unittest.TestCase):
    def test_all_actions_with_fake_launcher(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        job = overlay / "scripts" / JOB.name
        env = _probe_env(overlay)
        checked = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                 text=True, capture_output=True, env=env, check=False)
        self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
        self.assertEqual(json.loads(checked.stdout)["source_snapshot_id"], "8fc14fc")
        for action in ("pipeline", "stock", "intra", "cross"):
            request_id = str(uuid.uuid4())
            output = root / ".cluster-mcp" / "runs" / request_id / "output"
            result = subprocess.run([sys.executable, "-B", str(job), f"--action={action}",
                                     f"--output-dir={output}"],
                                    text=True, capture_output=True, env=env, check=False)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            summary = json.loads((output / "run_summary.json").read_text())
            self.assertEqual(summary["status"], "succeeded")
            self.assertEqual(summary["request_id"], request_id)
            self.assertEqual(summary["seed"], 1 if action != "pipeline" else None)
            self.assertEqual(summary["samples"], 0 if action == "pipeline" else 5)
            self.assertEqual(summary["num_recycles"], 0 if action == "pipeline" else 10)
            self.assertEqual(summary["trunk_forwards"], None if action == "pipeline" else 11)
            self.assertEqual(summary["time_cap_seconds"], 300)
            self.assertEqual(summary["stock"]["commit"], SNAPSHOT)
            self.assertFalse(summary["runtime_smoke"])
            self.assertEqual(summary["scientific_condition"], action != "pipeline")
            if action != "pipeline":
                self.assertIn("--num_diffusion_samples=5", summary["command"])
                self.assertIn("--num_recycles=10", summary["command"])
            else:
                self.assertFalse(any(argument.startswith("--num_recycles=")
                                     for argument in summary["command"]))
            if action in {"intra", "cross"}:
                adapter_path = str(overlay / "scripts" / ADAPTER.name)
                self.assertIn(adapter_path, summary["command"])
                self.assertTrue(any(argument.startswith("--af_unmask_spec=")
                                    for argument in summary["command"]))
            self.assertTrue((output / "artifact_manifest.json").is_file())
            self.assertTrue((output / "predictions.tar.gz").is_file())
            self.assertTrue((output / "prepared_data.json").is_file())
            self.assertTrue((output / "policy.json").is_file())
            policy = json.loads((output / "policy.json").read_text())
            if action in {"intra", "cross"}:
                self.assertEqual(policy["mode"], action)
            else:
                self.assertEqual(policy["status"], "not_applicable")

    def test_smoke_actions_are_separately_labeled(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        job = overlay / "scripts" / JOB.name
        env = _probe_env(overlay)
        cases = (("smoke_pipeline", "data_pipeline"), ("smoke_stock", "stock"),
                 ("smoke_intra", "intra"), ("smoke_cross", "cross"))
        for action, mode in cases:
            request_id = str(uuid.uuid4())
            output = root / ".cluster-mcp" / "runs" / request_id / "output"
            result = subprocess.run([sys.executable, "-B", str(job), f"--action={action}",
                                     f"--output-dir={output}"],
                                    text=True, capture_output=True, env=env, check=False)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            summary = json.loads((output / "run_summary.json").read_text())
            self.assertTrue(summary["runtime_smoke"])
            self.assertFalse(summary["scientific_condition"])
            self.assertEqual(summary["mode"], mode)
            self.assertEqual(summary["time_cap_seconds"], 300)
            if mode == "data_pipeline":
                self.assertIsNone(summary["seed"])
                self.assertEqual(summary["samples"], 0)
                self.assertEqual(summary["num_recycles"], 0)
                self.assertIsNone(summary["trunk_forwards"])
                self.assertFalse(any(argument.startswith("--num_diffusion_samples=")
                                     for argument in summary["command"]))
            else:
                self.assertEqual(summary["seed"], 1)
                self.assertEqual(summary["samples"], 1)
                self.assertEqual(summary["num_recycles"], 1)
                self.assertEqual(summary["trunk_forwards"], 2)
                self.assertIn("--num_diffusion_samples=1", summary["command"])
                self.assertIn("--num_recycles=1", summary["command"])

    def test_resource_gate_is_explicit(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        profile = json.loads((overlay / "profile.json").read_text())
        profile["resource_gates"]["stock"] = {
            "status": "blocked", "evidence": "synthetic 300-second timing not established"}
        _write(overlay / "profile.json", profile)
        job = overlay / "scripts" / JOB.name
        output = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
        result = subprocess.run([sys.executable, "-B", str(job), "--action=stock",
                                 f"--output-dir={output}"], text=True,
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 75, result.stderr + result.stdout)
        summary = json.loads((output / "run_summary.json").read_text())
        self.assertEqual(summary["status"], "resource_blocked")
        self.assertEqual(summary["blocker"], "resource_gate")
        self.assertEqual(summary["time_cap_seconds"], 300)

    def test_absent_database_blocks_scientific_but_allows_empty_msa_smoke(self):
        root = _make_root(db=False, smoke=True)
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        job = overlay / "scripts" / JOB.name
        env = _probe_env(overlay)

        blocked = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
        result = subprocess.run([sys.executable, "-B", str(job), "--action=stock",
                                 f"--output-dir={blocked}"], text=True,
                                capture_output=True, env=env, check=False)
        self.assertEqual(result.returncode, 75, result.stderr + result.stdout)
        summary = json.loads((blocked / "run_summary.json").read_text())
        self.assertEqual(summary["status"], "resource_blocked")
        self.assertEqual(summary["blocker"], "msa_assets_unavailable")
        self.assertEqual(summary["num_recycles"], 10)
        self.assertEqual(summary["trunk_forwards"], 11)
        self.assertTrue(summary["scientific_condition"])
        self.assertNotIn("command", summary)

        smoke = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
        result = subprocess.run([sys.executable, "-B", str(job), "--action=smoke_stock",
                                 f"--output-dir={smoke}"], text=True,
                                capture_output=True, env=env, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        summary = json.loads((smoke / "run_summary.json").read_text())
        self.assertEqual(summary["status"], "succeeded")
        self.assertEqual(summary["prepared_data"]["msa_source"], "empty")
        self.assertTrue(summary["prepared_data"]["synthetic_smoke"])
        self.assertEqual(summary["num_recycles"], 1)
        self.assertEqual(summary["trunk_forwards"], 2)
        self.assertFalse(summary["scientific_condition"])
        self.assertFalse(any(arg.startswith("--db_dir=") for arg in summary["command"]))

    def test_precomputed_af3_msa_assets_allow_scientific_inference_without_db(self):
        root = _make_root(db=False, smoke=True, msa_source="precomputed_af3_assets",
                          precomputed_msa=True)
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        job = overlay / "scripts" / JOB.name
        env = _probe_env(overlay)
        output = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
        result = subprocess.run([sys.executable, "-B", str(job), "--action=intra",
                                 f"--output-dir={output}"], text=True,
                                capture_output=True, env=env, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        summary = json.loads((output / "run_summary.json").read_text())
        self.assertEqual(summary["status"], "succeeded")
        self.assertEqual(summary["prepared_data"]["msa_source"], "precomputed_af3_assets")
        self.assertEqual(set(summary["prepared_data"]["msa_assets"]), {"A", "B"})
        self.assertEqual(summary["num_recycles"], 10)
        self.assertEqual(summary["trunk_forwards"], 11)
        self.assertTrue(summary["scientific_condition"])
        self.assertFalse(any(arg.startswith("--db_dir=") for arg in summary["command"]))

    def test_full_precomputed_msa_is_inference_only_and_checked(self):
        root = _make_root(db=False, smoke=True, msa_source="precomputed_af3_full_msa",
                          precomputed_msa=True, paired_msa=True)
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        job = overlay / "scripts" / JOB.name
        env = _probe_env(overlay)
        checked = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                 text=True, capture_output=True, env=env, check=False)
        self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
        check = json.loads(checked.stdout)
        self.assertEqual(check["msa_source"], "precomputed_af3_full_msa")
        self.assertEqual(set(check["prepared_data"]["msa_assets"]), {"A", "B"})
        for chain in ("A", "B"):
            self.assertEqual(check["prepared_data"]["msa_assets"][chain]["pairedMsa"]["kind"], "path")
        for action in ("stock", "intra", "cross"):
            output = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
            result = subprocess.run([sys.executable, "-B", str(job), f"--action={action}",
                                     f"--output-dir={output}"], text=True,
                                    capture_output=True, env=env, check=False)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            summary = json.loads((output / "run_summary.json").read_text())
            self.assertEqual(summary["status"], "succeeded")
            self.assertEqual(summary["prepared_data"]["msa_source"], "precomputed_af3_full_msa")
            self.assertEqual(summary["samples"], 5)
            self.assertEqual(summary["num_recycles"], 10)
            self.assertEqual(summary["trunk_forwards"], 11)
            self.assertTrue(summary["scientific_condition"])
            self.assertFalse(summary["runtime_smoke"])
            self.assertFalse(any(arg.startswith("--db_dir=") for arg in summary["command"]))
            self.assertIn("--run_data_pipeline=false", summary["command"])
            self.assertIn("--run_inference=true", summary["command"])
        smoke = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
        result = subprocess.run([sys.executable, "-B", str(job), "--action=smoke_stock",
                                 f"--output-dir={smoke}"], text=True,
                                capture_output=True, env=env, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        summary = json.loads((smoke / "run_summary.json").read_text())
        self.assertEqual(summary["status"], "succeeded")
        self.assertEqual(summary["prepared_data"]["msa_source"], "empty")
        self.assertTrue(summary["prepared_data"]["synthetic_smoke"])
        self.assertEqual(summary["samples"], 1)
        self.assertEqual(summary["num_recycles"], 1)
        self.assertEqual(summary["trunk_forwards"], 2)
        self.assertFalse(summary["scientific_condition"])

    def test_full_msa_rejects_empty_paired_assets_without_reducing_science(self):
        root = _make_root(db=False, smoke=True, msa_source="precomputed_af3_full_msa",
                          precomputed_msa=True, paired_msa=False)
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        job = overlay / "scripts" / JOB.name
        env = _probe_env(overlay)
        checked = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                 text=True, capture_output=True, env=env, check=False)
        self.assertEqual(checked.returncode, 65, checked.stderr + checked.stdout)
        self.assertIn("pairedMsa", json.loads(checked.stdout)["reason"])
        output = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
        result = subprocess.run([sys.executable, "-B", str(job), "--action=cross",
                                 f"--output-dir={output}"], text=True,
                                capture_output=True, env=env, check=False)
        self.assertEqual(result.returncode, 75, result.stderr + result.stdout)
        summary = json.loads((output / "run_summary.json").read_text())
        self.assertEqual(summary["status"], "resource_blocked")
        self.assertEqual(summary["blocker"], "full_msa_assets_unavailable")
        self.assertEqual(summary["num_recycles"], 10)
        self.assertEqual(summary["trunk_forwards"], 11)
        self.assertTrue(summary["scientific_condition"])
        self.assertNotIn("command", summary)

    def test_precomputed_msa_mode_rejects_missing_assets(self):
        root = _make_root(db=False, smoke=True, msa_source="precomputed_af3_assets",
                          precomputed_msa=False)
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        output = root / ".cluster-mcp" / "runs" / str(uuid.uuid4()) / "output"
        result = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                 "--action=cross", f"--output-dir={output}"], text=True,
                                capture_output=True, env=_probe_env(overlay), check=False)
        self.assertEqual(result.returncode, 75, result.stderr + result.stdout)
        summary = json.loads((output / "run_summary.json").read_text())
        self.assertEqual(summary["status"], "resource_blocked")
        self.assertEqual(summary["blocker"], "msa_assets_unavailable")
        self.assertEqual(summary["num_recycles"], 10)
        self.assertNotIn("command", summary)

    def test_runtime_probe_rejects_missing_cpp_abi(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        env = _probe_env(overlay)
        env["FAKE_CPP_MISSING"] = "1"
        result = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                 "--check-profile"], text=True, capture_output=True,
                                env=env, check=False)
        self.assertEqual(result.returncode, 65, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "invalid")
        self.assertIn("cpp ABI missing", payload["reason"])

    def test_generated_runtime_packages_pinned_output_terms(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        checked = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                  "--check-profile"], text=True, capture_output=True,
                                 env=_probe_env(overlay), check=False)
        self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
        payload = json.loads(checked.stdout)
        runtime = payload["stock"]["generated_runtime"]
        self.assertEqual(runtime["file_count"], 4)
        rows = {row["role"]: row for row in runtime["files"]}
        terms = rows["output_terms_of_use"]
        source = overlay / "stock" / "OUTPUT_TERMS_OF_USE.md"
        target = overlay / "stock" / terms["path"]
        self.assertEqual(terms["path"], "src/alphafold3/OUTPUT_TERMS_OF_USE.md")
        self.assertEqual(terms["bytes"], source.stat().st_size)
        self.assertEqual(terms["sha256"], _sha(source))
        self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_generated_output_terms_must_match_pinned_stock_file(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        manifest_path = overlay / "deployment" / "generated-runtime-files.json"
        manifest = json.loads(manifest_path.read_text())
        for row in manifest["files"]:
            if row["role"] == "output_terms_of_use":
                row["sha256"] = "0" * 64
                break
        else:
            self.fail("synthetic generated runtime manifest lacks output_terms_of_use")
        manifest["artifact_set_sha256"] = generated_runtime.artifact_set_sha256(
            manifest["files"])
        _write(manifest_path, manifest)
        _repin_runtime_manifest(overlay)
        checked = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                  "--check-profile"], text=True, capture_output=True,
                                 check=False)
        self.assertEqual(checked.returncode, 65, checked.stderr + checked.stdout)
        self.assertIn("does not match the pinned stock", json.loads(checked.stdout)["reason"])

    def test_af3_python_keeps_symlinked_venv_lexical_path(self):
        root = Path(tempfile.mkdtemp(prefix="af3-assembly-venv-test-"))
        print(f"offline test root: {root}")
        venv_dir = root / "venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(venv_dir)
        executable = venv_dir / "bin" / "python"
        self.assertTrue(executable.is_symlink())
        self.assertNotEqual(executable, executable.resolve())
        selected = cluster_job._executable(str(executable), "af3_python")
        self.assertEqual(selected, executable)
        result = subprocess.run(
            [str(selected), "-c",
             "import json, sys; print(json.dumps({'prefix': sys.prefix, 'base': sys.base_prefix}))"],
            text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        observed = json.loads(result.stdout)
        self.assertEqual(observed["prefix"], str(venv_dir))
        self.assertNotEqual(observed["prefix"], observed["base"])

    def test_libcifpp_binding_reaches_probe_and_child(self):
        root = _make_root(libcifpp=True)
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        env = _probe_env(overlay)
        checked = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                  "--check-profile"], text=True, capture_output=True,
                                 env=env, check=False)
        self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
        payload = json.loads(checked.stdout)
        components = root / "data" / "resources" / "libcifpp" / "components.cif"
        self.assertEqual(payload["libcifpp"]["env_name"], "LIBCIFPP_DATA_DIR")
        self.assertEqual(payload["libcifpp"]["data_dir"], str(components.parent))
        self.assertEqual(payload["libcifpp"]["components_cif"], str(components))
        self.assertEqual(payload["libcifpp"]["sha256"], _sha(components))

        request_id = str(uuid.uuid4())
        output = root / ".cluster-mcp" / "runs" / request_id / "output"
        result = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                 "--action=smoke_stock", f"--output-dir={output}"],
                                text=True, capture_output=True, env=env, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        summary = json.loads((output / "run_summary.json").read_text())
        self.assertEqual(summary["libcifpp"], payload["libcifpp"])
        self.assertEqual(summary["runtime_environment"]["LIBCIFPP_DATA_DIR"],
                         str(components.parent))
        self.assertEqual(summary["runtime_probe"]["libcifpp_data_dir"], str(components.parent))
        dispatch = json.loads((output / "dispatch.json").read_text())
        self.assertEqual(dispatch["libcifpp_data_dir"], str(components.parent))

    def test_libcifpp_binding_requires_contained_components_file(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        (root / "data" / "resources" / "libcifpp").mkdir(parents=True)
        profile = json.loads((overlay / "profile.json").read_text())
        profile["libcifpp_data_dir"] = "resources/libcifpp"
        _write_profile(overlay, profile)
        checked = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                  "--check-profile"], text=True, capture_output=True,
                                 check=False)
        self.assertEqual(checked.returncode, 65, checked.stderr + checked.stdout)
        self.assertIn("components.cif", json.loads(checked.stdout)["reason"])

        profile["libcifpp_data_dir"] = str(root / "outside")
        _write_profile(overlay, profile)
        checked = subprocess.run([sys.executable, "-B", str(overlay / "scripts" / JOB.name),
                                  "--check-profile"], text=True, capture_output=True,
                                 check=False)
        self.assertEqual(checked.returncode, 65, checked.stderr + checked.stdout)
        self.assertIn("contained relative path", json.loads(checked.stdout)["reason"])

    def test_rejects_tampered_stock(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        (overlay / "stock" / "run_alphafold.py").write_text("tampered\n", encoding="utf-8")
        job = overlay / "scripts" / JOB.name
        result = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 65, result.stderr + result.stdout)
        self.assertIn("stock", json.loads(result.stdout)["reason"].lower())

    def test_rejects_undeclared_extra_stock_file(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        (overlay / "stock" / "src" / "alphafold3" / "undeclared.bin").write_bytes(
            b"undeclared runtime input\n")
        job = overlay / "scripts" / JOB.name
        result = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 65, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "invalid")
        self.assertIn("undeclared.bin", payload["reason"])
        self.assertIn("extra=", payload["reason"])

    def test_rejects_generated_runtime_digest_mismatch(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        target = (overlay / "stock" / generated_runtime.ROLE_PATHS["ccd_msgpack"])
        target.write_bytes(target.read_bytes() + b"tampered\n")
        job = overlay / "scripts" / JOB.name
        result = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 65, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "invalid")
        self.assertIn("generated runtime file digest mismatch", payload["reason"])

    def test_rejects_generated_runtime_manifest_digest_mismatch(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        manifest = overlay / "deployment" / "generated-runtime-files.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        job = overlay / "scripts" / JOB.name
        result = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 65, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "invalid")
        self.assertIn("generated_runtime_manifest_sha256", payload["reason"])

    def test_rejects_missing_generated_runtime_manifest(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        profile = json.loads((overlay / "profile.json").read_text())
        profile["generated_runtime_manifest"] = "deployment/absent-runtime-files.json"
        _write_profile(overlay, profile)
        job = overlay / "scripts" / JOB.name
        result = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 65, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "invalid")
        self.assertIn("generated_runtime_manifest does not resolve", payload["reason"])

    def test_rejects_generated_manifest_stock_path_collision(self):
        root = _make_root()
        print(f"offline test root: {root}")
        overlay = root / ".cluster-mcp" / "af3-assembly-pilot-8fc14fc-v1"
        stock_manifest_path = overlay / "deployment" / "stock-files.json"
        stock_manifest = json.loads(stock_manifest_path.read_text())
        cpp_relative = generated_runtime.ROLE_PATHS["cpp_shared_object"].as_posix()
        cpp = overlay / "stock" / cpp_relative
        stock_manifest["files"].append({
            "path": cpp_relative, "bytes": cpp.stat().st_size, "sha256": _sha(cpp)})
        stock_manifest["files"].sort(key=lambda row: row["path"])
        stock_manifest["file_count"] = len(stock_manifest["files"])
        stock_manifest["bytes"] = sum(row["bytes"] for row in stock_manifest["files"])
        tree = hashlib.sha256()
        for row in stock_manifest["files"]:
            tree.update(row["path"].encode() + b"\0" + row["sha256"].encode() + b"\0")
        stock_manifest["tree_sha256"] = tree.hexdigest()
        _write(stock_manifest_path, stock_manifest)
        profile = json.loads((overlay / "profile.json").read_text())
        profile["source_manifest_sha256"] = _sha(stock_manifest_path)
        profile["source_tree_sha256"] = stock_manifest["tree_sha256"]
        _write_profile(overlay, profile)
        _repin_runtime_manifest(overlay)
        job = overlay / "scripts" / JOB.name
        result = subprocess.run([sys.executable, "-B", str(job), "--check-profile"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 65, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "invalid")
        self.assertIn("generated runtime path overlaps stock", payload["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
