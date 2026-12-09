#!/usr/bin/env python3
"""Typed MCP entrypoint for frozen AF3 assembly-template pilot actions.

The registered template supplies only ``--action``.  Runtime locations and
frozen inputs come from ``profile.json`` beside this overlay, never from MCP
arguments or a shell command.  The profile is validated before any child
process starts.

Inference MSA modes are explicit: smoke requires empty per-chain MSAs; science
may use a verified database or main-validated precomputed AF3 JSON/A3M assets.
The wrapper never substitutes empty MSAs for a scientific condition.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import time
import uuid

import af3_assembly_generated_runtime as generated_runtime


PROFILE_SCHEMA = "af3.assembly_cluster_profile/v5"
CHECK_SCHEMA = "af3.assembly_cluster_check/v5"
SUMMARY_SCHEMA = "af3.assembly_cluster_summary/v3"
MANIFEST_SCHEMA = "af3.assembly_cluster_artifact_manifest/v3"
PIPELINE_ACTIONS = ("pipeline", "smoke_pipeline")
SMOKE_ACTIONS = ("smoke_stock", "smoke_intra", "smoke_cross")
SCIENTIFIC_ACTIONS = ("stock", "intra", "cross")
ACTIONS = PIPELINE_ACTIONS + SMOKE_ACTIONS + SCIENTIFIC_ACTIONS
SEED = 1
SMOKE_SAMPLES = 1
SMOKE_RECYCLES = 1
SCIENTIFIC_SAMPLES = 5
SCIENTIFIC_RECYCLES = 10
INFERENCE_SMOKE_MSA_MODE = "empty_custom_msa"
FULL_MSA_SOURCE = "precomputed_af3_full_msa"
PRECOMPUTED_MSA_SOURCES = {"precomputed_af3_assets", FULL_MSA_SOURCE}
CPP_ABI_MODULES = {
    "cif_dict": ("CifDict", "from_string", "parse_multi_data_cif"),
    "fasta_iterator": ("parse_fasta", "parse_fasta_include_descriptions"),
    "msa_conversion": ("convert_a3m_to_stockholm", "align_sequence_to_gapless_query"),
    "mmcif_layout": ("from_mmcif",),
    "mmcif_struct_conn": ("get_bond_atom_indices",),
    "indexing": ("index_of", "nonzero_indices", "take_by_key"),
    "membership": ("isin",),
    "mmcif_utils": ("filter", "fix_residues", "map_residue_keys",
                    "selected_polymer_residue_mask", "selected_ligand_residue_mask"),
    "string_array": ("format_float_array", "isin", "remap", "remap_multiple"),
    "mmcif_atom_site": ("get_or_infer_type_symbol", "get_internal_to_author_chain_id_map"),
    "json_serialize": ("structure_confidence_full_to_json",),
    "mkdssp": ("get_dssp",),
    "msa_features": ("extract_msa_features", "extract_species_ids"),
    "msa_profile": ("compute_msa_profile",),
}
ACTION_PROFILE = {
    "pipeline": {"mode": "data_pipeline", "runtime_smoke": False, "samples": 0, "recycles": 0},
    "smoke_pipeline": {"mode": "data_pipeline", "runtime_smoke": True, "samples": 0, "recycles": 0},
    "smoke_stock": {"mode": "stock", "runtime_smoke": True,
                    "samples": SMOKE_SAMPLES, "recycles": SMOKE_RECYCLES},
    "smoke_intra": {"mode": "intra", "runtime_smoke": True,
                    "samples": SMOKE_SAMPLES, "recycles": SMOKE_RECYCLES},
    "smoke_cross": {"mode": "cross", "runtime_smoke": True,
                    "samples": SMOKE_SAMPLES, "recycles": SMOKE_RECYCLES},
    "stock": {"mode": "stock", "runtime_smoke": False,
              "samples": SCIENTIFIC_SAMPLES, "recycles": SCIENTIFIC_RECYCLES},
    "intra": {"mode": "intra", "runtime_smoke": False,
              "samples": SCIENTIFIC_SAMPLES, "recycles": SCIENTIFIC_RECYCLES},
    "cross": {"mode": "cross", "runtime_smoke": False,
              "samples": SCIENTIFIC_SAMPLES, "recycles": SCIENTIFIC_RECYCLES},
}
REGISTRATION_CAP_SECONDS = 300
INTERNAL_MARGIN_SECONDS = 10
HEX64 = re.compile(r"[0-9a-f]{64}")
SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
SNAPSHOT_ID = re.compile(r"[0-9a-f]{7,40}")
CHAIN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")

SCRIPT_PATH = Path(__file__).resolve()
OVERLAY_ROOT = SCRIPT_PATH.parents[1]
PROJECT_ROOT = OVERLAY_ROOT.parents[1]
DEPLOYMENT_ROOT = OVERLAY_ROOT
STOCK_ROOT = DEPLOYMENT_ROOT / "stock"
STOCK_MANIFEST = DEPLOYMENT_ROOT / "deployment" / "stock-files.json"
PROFILE_PATH = OVERLAY_ROOT / "profile.json"
LAUNCHER_RELATIVE = Path("scripts/run_af3_grid_triattn_a100.py")
LIBCIFPP_DATA_ENV = "LIBCIFPP_DATA_DIR"
LIBCIFPP_COMPONENTS = "components.cif"


class ProfileError(ValueError):
    """The staged profile is incomplete or unsafe."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _read_json(path: Path, limit: int = 8 * 1024 * 1024) -> object:
    info = path.stat()
    if not path.is_file() or info.st_size > limit:
        raise ProfileError(f"Expected a bounded regular JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _string(value: object, field: str, *, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value:
        raise ProfileError(f"{field} must be a non-empty string")
    if pattern is not None and not pattern.fullmatch(value):
        raise ProfileError(f"{field} has an invalid format")
    return value


def _integer(value: object, field: str, *, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ProfileError(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _object(value: object, field: str, *, required: set[str], optional: set[str] = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise ProfileError(f"{field} must be an object")
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing:
        raise ProfileError(f"{field} is missing keys: {sorted(missing)}")
    if unknown:
        raise ProfileError(f"{field} has unknown keys: {sorted(unknown)}")
    return value


def _absolute(value: object, field: str) -> Path:
    path = Path(_string(value, field))
    if not path.is_absolute():
        raise ProfileError(f"{field} must be absolute")
    try:
        return path.resolve(strict=True)
    except OSError as error:
        raise ProfileError(f"{field} does not resolve: {path}") from error


def _executable(value: object, field: str) -> Path:
    path = Path(_string(value, field))
    if not path.is_absolute():
        raise ProfileError(f"{field} must be absolute")
    lexical = Path(os.path.abspath(path))
    try:
        target = lexical.resolve(strict=True)
    except OSError as error:
        raise ProfileError(f"{field} does not resolve: {lexical}") from error
    if not target.is_file() or not os.access(lexical, os.X_OK):
        raise ProfileError(f"{field} must resolve to an executable regular file: {lexical}")
    return lexical


def _inside(path: Path, root: Path, field: str) -> Path:
    if not path.is_relative_to(root):
        raise ProfileError(f"{field} escapes its declared root: {path}")
    return path


def _regular_file(value: object, field: str, *, root: Path | None = None) -> Path:
    path = _absolute(value, field)
    if root is not None:
        _inside(path, root, field)
    if not path.is_file():
        raise ProfileError(f"{field} must be a regular file: {path}")
    return path


def _directory(value: object, field: str, *, root: Path | None = None) -> Path:
    path = _absolute(value, field)
    if root is not None:
        _inside(path, root, field)
    if not path.is_dir():
        raise ProfileError(f"{field} must be a directory: {path}")
    return path


def _profile_relative(value: object, field: str, root: Path) -> Path:
    text = _string(value, field)
    relative = Path(text)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ProfileError(f"{field} must be a contained relative path")
    try:
        candidate = (root / relative).resolve(strict=True)
    except OSError as error:
        raise ProfileError(f"{field} does not resolve: {root / relative}") from error
    return _inside(candidate, root, field)


def _sha_field(value: object, field: str) -> str:
    text = _string(value, field)
    if not HEX64.fullmatch(text):
        raise ProfileError(f"{field} must be a lowercase SHA-256 digest")
    return text


def _libcifpp_binding(profile: dict, data_root: Path) -> dict | None:
    value = profile.get("libcifpp_data_dir")
    if value is None:
        return None
    data_dir = _profile_relative(value, "libcifpp_data_dir", data_root)
    if not data_dir.is_dir():
        raise ProfileError(f"libcifpp_data_dir must be a directory: {data_dir}")
    components = (data_dir / LIBCIFPP_COMPONENTS).resolve(strict=True)
    _inside(components, data_root, "libcifpp_data_dir components.cif")
    if components.is_symlink() or not components.is_file():
        raise ProfileError(
            f"libcifpp_data_dir must contain a regular {LIBCIFPP_COMPONENTS}: {components}")
    size = components.stat().st_size
    if size < 1:
        raise ProfileError(f"libcifpp components.cif must be non-empty: {components}")
    with components.open("rb") as handle:
        if b"_chem_comp.id" not in handle.read(1024 * 1024):
            raise ProfileError(
                "libcifpp components.cif does not look like a chemical component file: "
                f"{components}")
    return {
        "field": "libcifpp_data_dir",
        "data_dir": data_dir,
        "components_cif": components,
        "bytes": size,
        "sha256": _sha256(components),
        "env_name": LIBCIFPP_DATA_ENV,
    }


def _runtime_environment(profile: dict) -> dict[str, str]:
    source_root = profile["source_root"]
    paths = (source_root / "src", source_root, source_root / "mod")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(str(path) for path in paths if path.is_dir()),
    }
    if profile["libcifpp"] is not None:
        env[LIBCIFPP_DATA_ENV] = str(profile["libcifpp"]["data_dir"])
    return env


def _libcifpp_record(profile: dict) -> dict | None:
    binding = profile["libcifpp"]
    if binding is None:
        return None
    return {
        "field": binding["field"],
        "env_name": binding["env_name"],
        "data_dir": str(binding["data_dir"]),
        "components_cif": str(binding["components_cif"]),
        "bytes": binding["bytes"],
        "sha256": binding["sha256"],
    }


def _validate_input(data: object, *, source: str) -> dict:
    value = _object(data, source, required={"sequences"}, optional={"name", "modelSeeds", "dialect", "version"})
    sequences = value["sequences"]
    if not isinstance(sequences, list) or not sequences:
        raise ProfileError(f"{source}.sequences must be a non-empty array")
    chain_ids: list[str] = []
    for index, entry in enumerate(sequences):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ProfileError(f"{source}.sequences[{index}] must contain exactly one chain type")
        kind, chain = next(iter(entry.items()))
        if kind not in {"protein", "dna", "rna", "ligand"} or not isinstance(chain, dict):
            raise ProfileError(f"{source}.sequences[{index}] has an unsupported chain type")
        chain_id = _string(chain.get("id"), f"{source}.sequences[{index}].id", pattern=CHAIN_ID)
        chain_ids.append(chain_id)
    if len(set(chain_ids)) != len(chain_ids):
        raise ProfileError(f"{source} contains duplicate chain IDs")
    if value.get("modelSeeds") != [SEED]:
        raise ProfileError(f"{source}.modelSeeds must be exactly [{SEED}]")
    if "name" in value and not SAFE_NAME.fullmatch(str(value["name"])):
        raise ProfileError(f"{source}.name is not a safe AF3 job name")
    return {"value": value, "chain_ids": chain_ids}


def _validate_policy(data: object, *, mode: str, data_root: Path, policy_path: Path,
                     field: str) -> dict:
    required = {"schema", "mode", "independent_template_copies", "parent_assembly_id",
                "fixed_chains", "variable_chains", "slots", "allowed_cross_chain_groups",
                "template_digest"}
    value = _object(data, field, required=required)
    if value["schema"] != "af3.assembly_template_policy/v1" or value["mode"] != mode:
        raise ProfileError(f"{field} must be an {mode} assembly-template policy")
    if value["independent_template_copies"] is not True:
        raise ProfileError(f"{field} must enable independent template copies")
    _string(value["parent_assembly_id"], f"{field}.parent_assembly_id")
    if not SHA256.fullmatch(_string(value["template_digest"], f"{field}.template_digest")):
        raise ProfileError(f"{field}.template_digest is invalid")
    fixed = value["fixed_chains"]
    variable = value["variable_chains"]
    if (not isinstance(fixed, list) or not fixed or not isinstance(variable, list)
            or not all(isinstance(item, str) and CHAIN_ID.fullmatch(item) for item in fixed + variable)
            or set(fixed) & set(variable)):
        raise ProfileError(f"{field} has invalid chain roles")
    slots = value["slots"]
    if not isinstance(slots, list) or not slots:
        raise ProfileError(f"{field}.slots must be a non-empty array")
    resolved_templates: dict[int, dict[str, Path]] = {}
    seen_slots: set[int] = set()
    for index, slot in enumerate(slots):
        slot = _object(slot, f"{field}.slots[{index}]", required={
            "slot", "source", "chains", "templates_by_chain", "chain_map",
            "query_to_template", "allowed_cross_chain_groups", "geometry_valid",
            "source_digest"})
        number = _integer(slot["slot"], f"{field}.slots[{index}].slot", minimum=0)
        if number in seen_slots:
            raise ProfileError(f"{field} has duplicate slot {number}")
        seen_slots.add(number)
        chains = slot["chains"]
        if (not isinstance(chains, list) or not chains
                or any(not isinstance(chain, str) or chain not in fixed for chain in chains)):
            raise ProfileError(f"{field}.slots[{index}].chains must contain fixed chains only")
        if slot["source"] not in {"single_chain", "assembly"} or slot["geometry_valid"] is not True:
            raise ProfileError(f"{field}.slots[{index}] is not a geometry-valid known source")
        if slot["source"] == "single_chain" and len(chains) != 1:
            raise ProfileError(f"{field}.slots[{index}] single-chain slot must contain one chain")
        if slot["source"] == "assembly" and len(chains) < 2:
            raise ProfileError(f"{field}.slots[{index}] assembly slot must contain multiple chains")
        mapped = slot["templates_by_chain"]
        if not isinstance(mapped, dict) or set(mapped) != set(chains):
            raise ProfileError(f"{field}.slots[{index}].templates_by_chain does not cover its chains")
        resolved_templates[number] = {}
        for chain in chains:
            raw_path = Path(_string(mapped[chain], f"{field}.slots[{index}].{chain}"))
            candidate = raw_path if raw_path.is_absolute() else policy_path.parent / raw_path
            candidate = candidate.resolve(strict=True)
            resolved_templates[number][chain] = _inside(
                candidate, data_root, f"{field}.slots[{index}].{chain}")
        chain_map = slot["chain_map"]
        if not isinstance(chain_map, dict) or set(chain_map) != set(chains):
            raise ProfileError(f"{field}.slots[{index}].chain_map does not cover its chains")
        for chain, donor in chain_map.items():
            _string(donor, f"{field}.slots[{index}].chain_map.{chain}", pattern=CHAIN_ID)
        query_map = slot["query_to_template"]
        if not isinstance(query_map, dict) or set(query_map) != set(chains):
            raise ProfileError(f"{field}.slots[{index}].query_to_template does not cover its chains")
        for chain, mapping in query_map.items():
            if not isinstance(mapping, dict) or not mapping:
                raise ProfileError(f"{field}.slots[{index}].{chain} has no query mapping")
            normalized: dict[str, int] = {}
            for query_index, template_index in mapping.items():
                if not str(query_index).isdigit() or type(template_index) is not int or template_index < 0:
                    raise ProfileError(f"{field}.slots[{index}].{chain} has invalid indices")
                normalized[str(int(query_index))] = template_index
            query_map[chain] = normalized
        groups = slot["allowed_cross_chain_groups"]
        if not isinstance(groups, list) or any(
                not isinstance(group, list) or len(group) != 2 or any(chain not in chains for chain in group)
                for group in groups):
            raise ProfileError(f"{field}.slots[{index}] has invalid cross permissions")
        if not SHA256.fullmatch(_string(slot["source_digest"], f"{field}.slots[{index}].source_digest")):
            raise ProfileError(f"{field}.slots[{index}].source_digest is invalid")
    if mode == "cross" and not any(slot["allowed_cross_chain_groups"] for slot in slots):
        raise ProfileError(f"{field} cross mode has no declared cross group")
    return {"value": value, "templates": resolved_templates}


def _verify_generated_runtime(source: Path, declared: dict[str, dict], commit: str,
                              manifest_path: Path, manifest_digest: object,
                              observed: dict[str, Path]) -> dict:
    if manifest_path != (DEPLOYMENT_ROOT / generated_runtime.MANIFEST_RELATIVE).resolve():
        raise ProfileError("generated_runtime_manifest must be deployment/generated-runtime-files.json")
    manifest_bytes = manifest_path.read_bytes()
    if len(manifest_bytes) > 1024 * 1024:
        raise ProfileError("generated runtime manifest is too large")
    if hashlib.sha256(manifest_bytes).hexdigest() != _sha_field(
            manifest_digest, "generated_runtime_manifest_sha256"):
        raise ProfileError("generated_runtime_manifest_sha256 does not match the manifest")
    manifest = _object(json.loads(manifest_bytes), "generated runtime manifest", required={
        "schema", "stock_commit", "status", "file_count", "artifact_set_sha256", "files"})
    if manifest["schema"] != generated_runtime.SCHEMA:
        raise ProfileError("Unsupported generated runtime manifest schema")
    if manifest["stock_commit"] != commit:
        raise ProfileError("generated runtime manifest commit does not match stock")
    if manifest["status"] != "provisioned":
        raise ProfileError("generated runtime manifest is not provisioned")
    rows = manifest["files"]
    if not isinstance(rows, list) or len(rows) != len(generated_runtime.ROLE_PATHS):
        raise ProfileError("generated runtime manifest must list exactly four files")
    if type(manifest["file_count"]) is not int or manifest["file_count"] != len(rows):
        raise ProfileError("generated runtime manifest file_count is invalid")
    expected_roles = set(generated_runtime.ROLE_PATHS)
    allowed: dict[str, dict] = {}
    roles: set[str] = set()
    for index, row in enumerate(rows):
        row = _object(row, f"generated runtime files[{index}]", required={
            "role", "path", "bytes", "sha256", "origin"})
        role = _string(row["role"], f"generated runtime files[{index}].role")
        if role not in expected_roles or role in roles:
            raise ProfileError("generated runtime manifest has an invalid or duplicate role")
        roles.add(role)
        relative = Path(_string(row["path"], f"generated runtime files[{index}].path"))
        if relative != generated_runtime.ROLE_PATHS[role]:
            raise ProfileError(f"generated runtime path does not match role {role}")
        key = relative.as_posix()
        if key in declared or key in allowed:
            raise ProfileError("generated runtime path overlaps stock or another runtime file")
        if type(row["bytes"]) is not int or row["bytes"] < 1:
            raise ProfileError("generated runtime file has an invalid byte count")
        origin = _string(row["origin"], f"generated runtime files[{index}].origin")
        if len(origin) > 2000:
            raise ProfileError("generated runtime origin is too long")
        allowed[key] = {"bytes": row["bytes"], "sha256": _sha_field(
            row["sha256"], f"generated runtime files[{index}].sha256"), "role": role}
    if roles != expected_roles:
        raise ProfileError("generated runtime manifest is incomplete")
    terms_role = "output_terms_of_use"
    terms_key = generated_runtime.ROLE_PATHS[terms_role].as_posix()
    source_key = generated_runtime.STOCK_SOURCE_PATHS[terms_role].as_posix()
    source_row = declared.get(source_key)
    terms_row = allowed.get(terms_key)
    if source_row is None or terms_row is None:
        raise ProfileError("generated runtime is missing the pinned stock output terms resource")
    if (terms_row["bytes"] != source_row["bytes"]
            or terms_row["sha256"] != source_row["sha256"]):
        raise ProfileError(
            "generated runtime OUTPUT_TERMS_OF_USE.md does not match the pinned stock "
            f"{source_key}")
    if manifest["artifact_set_sha256"] != generated_runtime.artifact_set_sha256(rows):
        raise ProfileError("generated runtime artifact_set_sha256 is invalid")
    extra = sorted(set(observed) - set(declared) - set(allowed))
    missing = sorted(set(allowed) - set(observed))
    if missing or extra:
        raise ProfileError(
            f"generated runtime overlay differs from its manifest: missing={missing[:5]} extra={extra[:5]}")
    total = 0
    for relative in sorted(allowed):
        path = observed[relative]
        row = allowed[relative]
        if path.stat().st_size != row["bytes"] or _sha256(path) != row["sha256"]:
            raise ProfileError(f"generated runtime file digest mismatch: {relative}")
        total += row["bytes"]
    cpp = observed[generated_runtime.ROLE_PATHS["cpp_shared_object"].as_posix()]
    if not cpp.read_bytes()[:4] == b"\x7fELF":
        raise ProfileError("generated runtime cpp shared object is not ELF")
    return {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "artifact_set_sha256": manifest["artifact_set_sha256"],
        "file_count": len(allowed),
        "bytes": total,
        "files": [{"role": allowed[key]["role"], "path": key,
                   "bytes": allowed[key]["bytes"], "sha256": allowed[key]["sha256"]}
                  for key in sorted(allowed)],
    }


def _verify_deployed_stock(source: Path, snapshot: str, commit_value: object,
                           manifest_digest: object, tree_digest: object,
                           runtime_manifest_path: Path,
                           runtime_manifest_digest: object) -> dict:
    expected_root = STOCK_ROOT.resolve(strict=True)
    if source != expected_root:
        raise ProfileError(f"source_root must be the deployed stock checkout: {expected_root}")
    commit = _string(commit_value, "source_commit")
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not commit.startswith(snapshot):
        raise ProfileError("source_commit must be the full lowercase 8fc14fc commit")
    manifest_path = STOCK_MANIFEST.resolve(strict=True)
    manifest_bytes = manifest_path.read_bytes()
    if len(manifest_bytes) > 8 * 1024 * 1024:
        raise ProfileError("stock manifest is too large")
    if hashlib.sha256(manifest_bytes).hexdigest() != _sha_field(
            manifest_digest, "source_manifest_sha256"):
        raise ProfileError("source_manifest_sha256 does not match deployment/stock-files.json")
    manifest = _object(json.loads(manifest_bytes), "stock manifest", required={
        "schema", "commit", "tree_object", "tree_sha256", "file_count", "bytes", "files"})
    if manifest["schema"] != "af3.assembly_cluster_stock_manifest/v1":
        raise ProfileError("Unsupported stock manifest schema")
    if manifest["commit"] != commit:
        raise ProfileError("stock manifest commit does not match source_commit")
    expected_tree = _sha_field(tree_digest, "source_tree_sha256")
    if manifest["tree_sha256"] != expected_tree:
        raise ProfileError("source_tree_sha256 does not match the stock manifest")
    rows = manifest["files"]
    if not isinstance(rows, list) or not rows:
        raise ProfileError("stock manifest files must be a non-empty array")
    if type(manifest["file_count"]) is not int or manifest["file_count"] != len(rows):
        raise ProfileError("stock manifest file_count is invalid")
    declared: dict[str, dict] = {}
    for index, row in enumerate(rows):
        row = _object(row, f"stock manifest files[{index}]", required={"path", "bytes", "sha256"})
        relative = Path(_string(row["path"], f"stock manifest files[{index}].path"))
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ProfileError("stock manifest contains an unsafe path")
        key = relative.as_posix()
        if key in declared:
            raise ProfileError("stock manifest contains duplicate paths")
        if type(row["bytes"]) is not int or row["bytes"] < 0:
            raise ProfileError("stock manifest contains an invalid byte count")
        declared[key] = {"bytes": row["bytes"], "sha256": _sha_field(
            row["sha256"], f"stock manifest files[{index}].sha256")}
    observed: dict[str, Path] = {}
    for directory, dirs, files in os.walk(source, followlinks=False):
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise ProfileError("stock checkout contains a symbolic-link directory")
        for name in files:
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                raise ProfileError(f"stock checkout contains an unsupported file: {path}")
            observed[path.relative_to(source).as_posix()] = path
    missing = sorted(set(declared) - set(observed))[:5]
    if missing:
        raise ProfileError(f"stock checkout is missing declared files: {missing}")
    runtime = _verify_generated_runtime(source, declared, commit, runtime_manifest_path,
                                        runtime_manifest_digest, observed)
    total = 0
    digest = hashlib.sha256()
    for relative in sorted(declared):
        path = observed[relative]
        row = declared[relative]
        if path.stat().st_size != row["bytes"] or _sha256(path) != row["sha256"]:
            raise ProfileError(f"stock file digest mismatch: {relative}")
        digest.update(relative.encode("utf-8") + b"\0" + row["sha256"].encode("ascii") + b"\0")
        total += row["bytes"]
    if digest.hexdigest() != expected_tree:
        raise ProfileError("stock checkout tree digest does not match source_tree_sha256")
    if manifest["bytes"] != total:
        raise ProfileError("stock manifest byte total is invalid")
    return {"commit": commit, "tree_object": manifest["tree_object"], "tree_sha256": expected_tree,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "file_count": len(declared), "bytes": total,
            "generated_runtime": runtime}


def _load_profile() -> dict:
    profile = _object(_read_json(PROFILE_PATH), "profile", required={
        "schema", "profile_id", "source_snapshot_id", "source_commit", "source_root",
        "source_manifest_sha256", "source_tree_sha256", "af3_python",
        "generated_runtime_manifest", "generated_runtime_manifest_sha256",
        "baseline", "baseline_sha256", "launcher_sha256", "package_root",
        "model_dir", "data_root", "input_json", "prepared_data",
        "policies", "flash_attention_implementation", "buckets",
        "time_cap_seconds", "resource_gates"},
        optional={"db_dir", "inference_smoke", "msa_source", "smoke_prepared_data",
                  "libcifpp_data_dir"})
    if profile["schema"] != PROFILE_SCHEMA:
        raise ProfileError(f"Unsupported profile schema: {profile['schema']}")
    profile_id = _string(profile["profile_id"], "profile_id", pattern=re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}"))
    snapshot = _string(profile["source_snapshot_id"], "source_snapshot_id", pattern=SNAPSHOT_ID)
    source = _directory(profile["source_root"], "source_root")
    runtime_manifest = _profile_relative(
        profile["generated_runtime_manifest"], "generated_runtime_manifest", DEPLOYMENT_ROOT)
    stock = _verify_deployed_stock(source, snapshot, profile["source_commit"],
                                   profile["source_manifest_sha256"],
                                   profile["source_tree_sha256"], runtime_manifest,
                                   profile["generated_runtime_manifest_sha256"])
    launcher = _regular_file(str(source / LAUNCHER_RELATIVE), "source launcher")
    if _sha256(launcher) != _sha_field(profile["launcher_sha256"], "launcher_sha256"):
        raise ProfileError("The pinned 8fc14fc launcher digest does not match")
    python = _executable(profile["af3_python"], "af3_python")
    baseline = _regular_file(profile["baseline"], "baseline", root=source)
    if _sha256(baseline) != _sha_field(profile["baseline_sha256"], "baseline_sha256"):
        raise ProfileError("The pinned baseline digest does not match")
    baseline_text = baseline.read_text(encoding="utf-8", errors="replace")[:262144]
    if ("flags.mark_flags_as_required(['output_dir'])" not in baseline_text
            or "def main(" not in baseline_text):
        raise ProfileError("baseline does not look like AlphaFold 3 run_alphafold.py")
    package = _directory(profile["package_root"], "package_root", root=source)
    if not (package / "__init__.py").is_file():
        raise ProfileError("package_root is not an alphafold3 package")
    model_dir = _directory(profile["model_dir"], "model_dir")
    db_dir = None
    if profile.get("db_dir") is not None:
        db_dir = _directory(profile["db_dir"], "db_dir")
    smoke_setting = _object(profile.get("inference_smoke", {
        "status": "disabled", "msa_mode": INFERENCE_SMOKE_MSA_MODE,
        "target": "synthetic_benign_cdk4",
    }), "inference_smoke", required={"status", "msa_mode", "target"})
    if smoke_setting["msa_mode"] != INFERENCE_SMOKE_MSA_MODE:
        raise ProfileError("inference_smoke.msa_mode is unsupported")
    if smoke_setting["status"] not in {"enabled", "disabled"}:
        raise ProfileError("inference_smoke.status must be enabled or disabled")
    if not SAFE_NAME.fullmatch(_string(smoke_setting["target"], "inference_smoke.target")):
        raise ProfileError("inference_smoke.target is not a safe label")
    msa_source = _string(profile.get("msa_source", "none"), "msa_source")
    if msa_source not in {"none", *PRECOMPUTED_MSA_SOURCES}:
        raise ProfileError(
            "msa_source must be none, precomputed_af3_assets, or precomputed_af3_full_msa")
    if db_dir is None and smoke_setting["status"] != "enabled" and msa_source not in PRECOMPUTED_MSA_SOURCES:
        raise ProfileError(
            "db_dir may be omitted only for enabled empty-MSA smoke or precomputed AF3 MSA assets")
    data_root = _directory(profile["data_root"], "data_root")
    libcifpp = _libcifpp_binding(profile, data_root)
    input_json = _profile_relative(profile["input_json"], "input_json", data_root)
    raw_input = _validate_input(_read_json(input_json), source="input_json")
    prepared = profile["prepared_data"]
    prepared_path = None if prepared is None else _profile_relative(prepared, "prepared_data", data_root)
    smoke_prepared = profile.get("smoke_prepared_data")
    smoke_prepared_path = (None if smoke_prepared is None else
                           _profile_relative(smoke_prepared, "smoke_prepared_data", data_root))
    if (smoke_setting["status"] == "enabled" and msa_source == FULL_MSA_SOURCE
            and smoke_prepared_path is None):
        raise ProfileError("full MSA deployment requires a separate smoke_prepared_data input")
    policies = _object(profile["policies"], "policies", required={"intra", "cross"})
    policy_paths = {
        mode: _profile_relative(policies[mode], f"policies.{mode}", data_root)
        for mode in ("intra", "cross")
    }
    flash = _string(profile["flash_attention_implementation"], "flash_attention_implementation")
    if flash not in {"triton", "cudnn", "xla"}:
        raise ProfileError("flash_attention_implementation is not supported")
    buckets = profile["buckets"]
    if (not isinstance(buckets, list) or not buckets or any(type(item) is not int or item < 1 for item in buckets)
            or buckets != sorted(set(buckets))):
        raise ProfileError("buckets must be a strictly increasing positive integer array")
    if profile["time_cap_seconds"] != REGISTRATION_CAP_SECONDS:
        raise ProfileError(
            f"time_cap_seconds must be exactly {REGISTRATION_CAP_SECONDS} for this registration")
    gates = _object(profile["resource_gates"], "resource_gates", required=set(ACTIONS))
    normalized_gates = {}
    for action in ACTIONS:
        gate = _object(gates[action], f"resource_gates.{action}", required={"status", "evidence"})
        status = _string(gate["status"], f"resource_gates.{action}.status")
        if status not in {"approved", "blocked"}:
            raise ProfileError(f"resource_gates.{action}.status is invalid")
        evidence = _string(gate["evidence"], f"resource_gates.{action}.evidence")
        normalized_gates[action] = {"status": status, "evidence": evidence[:2000]}
    return {
        "raw": profile,
        "profile_id": profile_id,
        "snapshot": snapshot,
        "stock": stock,
        "source_root": source,
        "launcher": launcher,
        "python": python,
        "baseline": baseline,
        "package_root": package,
        "model_dir": model_dir,
        "db_dir": db_dir,
        "inference_smoke": smoke_setting,
        "msa_source": msa_source,
        "data_root": data_root,
        "libcifpp": libcifpp,
        "input_json": input_json,
        "input": raw_input,
        "prepared_data": prepared_path,
        "smoke_prepared_data": smoke_prepared_path,
        "policies": policy_paths,
        "flash": flash,
        "buckets": buckets,
        "gates": normalized_gates,
        "profile_sha256": _sha256(PROFILE_PATH),
    }


def _request_id(output_dir: Path) -> str:
    try:
        value = str(uuid.UUID(output_dir.parent.name))
    except (ValueError, AttributeError) as error:
        raise ProfileError("output-dir must be .cluster-mcp/runs/<UUID>/output") from error
    return value


def _probe_runtime(profile: dict, action: str, timeout: float) -> dict:
    mode = ACTION_PROFILE[action]["mode"]
    code = (
        "import json, os, pathlib, sys\n"
        "import alphafold3, alphafold3.cpp\n"
        f"required={json.dumps(CPP_ABI_MODULES, sort_keys=True)}\n"
        "missing=[]\n"
        "for module, names in required.items():\n"
        " sub=getattr(alphafold3.cpp, module, None)\n"
        " if sub is None:\n"
        "  missing.append(module + ':*')\n"
        " else:\n"
        "  missing.extend(module + ':' + name for name in names"
        " if not callable(getattr(sub, name, None)))\n"
        "if missing:\n"
        " raise RuntimeError('cpp ABI missing ' + ','.join(missing))\n"
        "import numpy as np\n"
        "from alphafold3.cpp import indexing, membership, string_array\n"
        "checks={\n"
        " 'nonzero_indices': indexing.nonzero_indices("
        "np.array([True, False, True], dtype=bool)).tolist(),\n"
        " 'membership_isin': membership.isin("
        "np.array([1, 2], dtype=np.int64), {2}).tolist(),\n"
        " 'string_array_isin': string_array.isin("
        "np.array(['a', 'b'], dtype=object), {'b'}).tolist(),\n"
        "}\n"
        "if checks != {'nonzero_indices': [0, 2], 'membership_isin': [False, True],"
        " 'string_array_isin': [False, True]}:\n"
        " raise RuntimeError('cpp ABI smoke mismatch ' + json.dumps(checks, sort_keys=True))\n"
        "result={'python':sys.version.split()[0],"
        "'package':str(pathlib.Path(alphafold3.__file__).resolve()),"
        "'native_module':str(pathlib.Path(alphafold3.cpp.__file__).resolve()),"
        "'libcifpp_data_dir':os.environ.get('LIBCIFPP_DATA_DIR'),"
        "'libcifpp_components_exists':bool(os.environ.get('LIBCIFPP_DATA_DIR')) and "
        "pathlib.Path(os.environ['LIBCIFPP_DATA_DIR'], 'components.cif').is_file(),"
        "'meta_path':[type(finder).__name__ for finder in sys.meta_path],"
        "'cpp_abi':{'status':'passed','modules':sorted(required),'checks':checks}}\n"
        "if sys.argv[1] != 'data_pipeline':\n"
        " import jax\n"
        " result['jax']=jax.__version__\n"
        " result['gpu_devices']=len(jax.devices('gpu'))\n"
        "print(json.dumps(result,sort_keys=True))\n"
    )
    command = [str(profile["python"]), "-B", "-c", code, mode]
    probe_env = _runtime_environment(profile)
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=max(1.0, timeout), env=probe_env)
    if result.returncode:
        raise ProfileError(f"AF3 runtime probe failed with {result.returncode}: {result.stderr.strip()[:1000]}")
    try:
        probe = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        raise ProfileError("AF3 runtime probe returned invalid JSON") from error
    package = Path(probe["package"]).resolve()
    try:
        _inside(package, profile["package_root"], "probe package")
    except ProfileError as error:
        raise ProfileError(
            f"{error}; sys.meta_path={probe.get('meta_path')}. A stock-runtime editable .pth "
            "can preempt PYTHONPATH. Verified narrow workaround: run with '-S -B' and "
            "PYTHONPATH=<deployment>/stock/src:<deployment>/stock:<venv-site-packages>; "
            "this wrapper reports but does not apply that broad interpreter change."
        ) from error
    native_module = Path(probe["native_module"]).resolve()
    _inside(native_module, profile["package_root"], "probe native_module")
    if native_module.suffix != ".so":
        raise ProfileError(f"AF3 native module is not a shared object: {native_module}")
    binding = profile["libcifpp"]
    if binding is not None:
        if probe.get("libcifpp_data_dir") != str(binding["data_dir"]):
            raise ProfileError(
                f"AF3 runtime probe did not inherit {LIBCIFPP_DATA_ENV}="
                f"{binding['data_dir']}; observed {probe.get('libcifpp_data_dir')!r}")
        if probe.get("libcifpp_components_exists") is not True:
            raise ProfileError(
                f"AF3 runtime probe could not verify {binding['components_cif']} through "
                f"{LIBCIFPP_DATA_ENV}")
    abi = probe.get("cpp_abi")
    if (not isinstance(abi, dict) or abi.get("status") != "passed"
            or abi.get("modules") != sorted(CPP_ABI_MODULES)
            or abi.get("checks") != {
                "nonzero_indices": [0, 2],
                "membership_isin": [False, True],
                "string_array_isin": [False, True],
            }):
        raise ProfileError("AF3 native cpp ABI validation did not pass")
    if mode != "data_pipeline" and probe.get("gpu_devices", 0) < 1:
        raise ProfileError("AF3 runtime probe found no GPU")
    return probe


def _time_cap(spec: dict) -> int:
    return REGISTRATION_CAP_SECONDS


def _require_empty_msa(value: dict, source: str) -> None:
    for index, entry in enumerate(value["sequences"]):
        kind, chain = next(iter(entry.items()))
        if kind != "protein":
            continue
        for key in ("unpairedMsa", "pairedMsa"):
            text = chain.get(key)
            path = chain.get(f"{key}Path")
            if text not in {None, ""} or path not in {None, ""}:
                raise ProfileError(
                    f"{source}.sequences[{index}] must contain intentionally empty "
                    f"{key} and {key}Path for inference smoke")


def _msa_asset(value: str, field: str, source_parent: Path, data_root: Path) -> dict:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = source_parent / candidate
    candidate = _inside(candidate.resolve(strict=True), data_root, field)
    if not candidate.is_file():
        raise ProfileError(f"{field} must be a regular A3M file: {candidate}")
    size = candidate.stat().st_size
    if size < 1 or size > 64 * 1024 * 1024:
        raise ProfileError(f"{field} must be a non-empty bounded A3M file: {candidate}")
    return {"kind": "path", "path": str(candidate), "bytes": size, "sha256": _sha256(candidate)}


def _inspect_precomputed_msa(value: dict, source_parent: Path, data_root: Path,
                             *, require_paired: bool = False) -> dict:
    assets = {}
    for index, entry in enumerate(value["sequences"]):
        kind, chain = next(iter(entry.items()))
        if kind != "protein":
            continue
        chain_id = chain["id"]
        record = assets.setdefault(chain_id, {})
        for key in ("unpairedMsa", "pairedMsa"):
            inline = chain.get(key)
            path_value = chain.get(f"{key}Path")
            if inline not in {None, ""} and path_value not in {None, ""}:
                raise ProfileError(
                    f"precomputed MSA for chain {chain_id} sets both {key} and {key}Path")
            if path_value not in {None, ""}:
                record[key] = _msa_asset(path_value, f"precomputed MSA {chain_id}.{key}",
                                          source_parent, data_root)
            elif inline not in {None, ""}:
                if not isinstance(inline, str) or not inline.strip():
                    raise ProfileError(f"precomputed MSA {chain_id}.{key} is empty")
                encoded = inline.encode("utf-8")
                record[key] = {"kind": "inline", "bytes": len(encoded),
                               "sha256": hashlib.sha256(encoded).hexdigest()}
            elif key == "unpairedMsa":
                raise ProfileError(f"precomputed MSA mode requires chain {chain_id}.unpairedMsa")
            elif require_paired:
                raise ProfileError(f"full precomputed MSA mode requires chain {chain_id}.pairedMsa")
            else:
                record[key] = {"kind": "empty", "bytes": 0,
                               "sha256": hashlib.sha256(b"").hexdigest()}
    if not assets:
        raise ProfileError("precomputed MSA mode requires at least one protein chain")
    return assets


def _normalize_input(value: dict, policy: dict | None, source_parent: Path,
                     destination: Path, data_root: Path, *, empty_msa: bool = False) -> dict:
    normalized = json.loads(json.dumps(value))
    normalized["modelSeeds"] = [SEED]
    proteins = {}
    all_chain_ids = []
    for entry in normalized["sequences"]:
        kind, chain = next(iter(entry.items()))
        chain_id = chain["id"]
        all_chain_ids.append(chain_id)
        if kind == "protein":
            proteins[chain_id] = chain
        for key in ("unpairedMsaPath", "pairedMsaPath"):
            if empty_msa:
                chain.pop(key, None)
                continue
            path_value = chain.get(key)
            if path_value:
                candidate = Path(path_value)
                if not candidate.is_absolute():
                    candidate = source_parent / candidate
                candidate = candidate.resolve(strict=True)
                _inside(candidate, data_root, f"input MSA {key}")
                chain[key] = os.path.relpath(candidate, destination.parent)
    for protein in proteins.values():
        protein["templates"] = []
        if empty_msa:
            protein["unpairedMsa"] = ""
            protein["pairedMsa"] = ""
        elif protein.get("unpairedMsa") is None and not protein.get("unpairedMsaPath"):
            protein["unpairedMsa"] = ""
        if not empty_msa and protein.get("pairedMsa") is None and not protein.get("pairedMsaPath"):
            protein["pairedMsa"] = ""
    if policy is None:
        if any(chain.get("templates") for entry in normalized["sequences"] for chain in [next(iter(entry.values()))]):
            raise ProfileError("Stock input retained template rows")
        return normalized
    fixed = set(policy["value"]["fixed_chains"])
    variable = set(policy["value"]["variable_chains"])
    if fixed | variable != set(all_chain_ids) or fixed & variable:
        raise ProfileError("Policy roles do not exactly cover the inference input chains")
    if not fixed.issubset(proteins):
        raise ProfileError("A fixed assembly chain is not a protein input")
    for slot in sorted(policy["value"]["slots"], key=lambda item: item["slot"]):
        for chain_id in slot["chains"]:
            mapping = slot["query_to_template"][chain_id]
            query_indices = sorted(map(int, mapping))
            template_path = policy["templates"][slot["slot"]][chain_id]
            proteins[chain_id]["templates"].append({
                "mmcifPath": os.path.relpath(template_path, destination.parent),
                "queryIndices": query_indices,
                "templateIndices": [mapping[str(index)] for index in query_indices],
            })
    return normalized


def _rewrite_policy(policy: dict, destination: Path) -> dict:
    value = json.loads(json.dumps(policy["value"]))
    for slot in value["slots"]:
        for chain_id, template_path in policy["templates"][slot["slot"]].items():
            slot["templates_by_chain"][chain_id] = os.path.relpath(template_path, destination.parent)
    return value


def _run_command(command: list[str], *, cwd: Path, env: dict[str, str], stdout_path: Path,
                 stderr_path: Path, deadline: float) -> tuple[int, bool]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return 75, True
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            while True:
                code = process.poll()
                if code is not None:
                    return code, False
                if time.monotonic() >= deadline:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                    return 75, True
                time.sleep(0.1)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def _prepare_policy_or_stock(profile: dict, action: str, output: Path) -> tuple[Path | None, dict | None, dict]:
    spec = ACTION_PROFILE[action]
    mode = spec["mode"]
    empty_msa = (spec["runtime_smoke"] and mode in {"stock", "intra", "cross"}
                 and profile["inference_smoke"]["status"] == "enabled")
    prepared_source = (profile["smoke_prepared_data"] if empty_msa and profile["smoke_prepared_data"] is not None
                       else profile["prepared_data"])
    if prepared_source is None:
        raise ProfileError(f"{action} requires profile.prepared_data")
    source_data = _read_json(prepared_source)
    validated = _validate_input(source_data, source="prepared_data")
    policy = None
    policy_path = None
    if mode in {"intra", "cross"}:
        policy_path = profile["policies"][mode]
        policy = _validate_policy(_read_json(policy_path), mode=mode,
                                  data_root=profile["data_root"], policy_path=policy_path,
                                  field=f"policies.{mode}")
        destination_policy = output / "policy.json"
        _write_json(destination_policy, _rewrite_policy(policy, destination_policy))
        policy_path = destination_policy
    msa_assets = None
    if empty_msa:
        _require_empty_msa(validated["value"], "prepared_data")
    elif profile["msa_source"] in PRECOMPUTED_MSA_SOURCES:
        msa_assets = _inspect_precomputed_msa(
            validated["value"], prepared_source.parent, profile["data_root"],
            require_paired=profile["msa_source"] == FULL_MSA_SOURCE)
    normalized = _normalize_input(validated["value"], policy, prepared_source.parent,
                                  output / "prepared_data.json", profile["data_root"],
                                  empty_msa=empty_msa)
    _write_json(output / "prepared_data.json", normalized)
    return policy_path, policy, {
        "chains": validated["chain_ids"],
        "sha256": _sha256(prepared_source),
        "msa_mode": INFERENCE_SMOKE_MSA_MODE if empty_msa else "input",
        "synthetic_smoke": empty_msa,
        "msa_source": "empty" if empty_msa else profile["msa_source"],
        "msa_assets": msa_assets,
    }


def _prepare_pipeline_input(profile: dict, output: Path) -> dict:
    normalized = _normalize_input(profile["input"]["value"], None, profile["input_json"].parent,
                                  output / "pipeline_input.json", profile["data_root"])
    path = output / "pipeline_input.json"
    _write_json(path, normalized)
    return {"chains": profile["input"]["chain_ids"], "sha256": _sha256(profile["input_json"]), "path": path}


def _copy_pipeline_result(output: Path) -> Path:
    candidates = sorted((output / "af3").rglob("*_data.json"))
    if len(candidates) != 1 or not candidates[0].is_file():
        raise ProfileError(f"Data pipeline produced {len(candidates)} data JSON files; expected one")
    destination = output / "prepared_data.json"
    destination.write_bytes(candidates[0].read_bytes())
    return destination


def _archive(output: Path) -> None:
    target = output / "predictions.tar.gz"
    source = output / "af3"
    with tarfile.open(target, "w:gz", compresslevel=1) as bundle:
        if source.is_dir():
            for path in sorted(source.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    bundle.add(path, arcname=path.relative_to(source).as_posix())


def _manifest(output: Path, request_id: str, action: str) -> dict:
    rows = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.name != "artifact_manifest.json":
            rows.append({"path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size,
                         "sha256": _sha256(path)})
    value = {"schema": MANIFEST_SCHEMA, "request_id": request_id, "action": action, "files": rows}
    _write_json(output / "artifact_manifest.json", value)
    return value


def _blocked(output: Path, profile: dict, action: str, request_id: str, gate: dict) -> int:
    spec = ACTION_PROFILE[action]
    cap = _time_cap(spec)
    summary = {
        "schema": SUMMARY_SCHEMA, "status": "resource_blocked", "request_id": request_id,
        "action": action, "profile_id": profile["profile_id"], "source_snapshot_id": profile["snapshot"],
        "stock": profile["stock"],
        "mode": spec["mode"], "runtime_smoke": spec["runtime_smoke"],
        "scientific_condition": not spec["runtime_smoke"] and spec["mode"] != "data_pipeline",
        "db_dir": None if profile["db_dir"] is None else str(profile["db_dir"]),
        "msa_source": profile["msa_source"], "inference_smoke": profile["inference_smoke"],
        "seed": SEED if spec["samples"] else None, "samples": spec["samples"],
        "num_recycles": spec["recycles"], "trunk_forwards": spec["recycles"] + 1 if spec["recycles"] else None,
        "time_cap_seconds": cap, "blocker": gate.get("code", "resource_gate"),
        "reason": gate["evidence"],
        "resource_gate": gate, "started_at": _utc_now(), "finished_at": _utc_now(), "wall_seconds": 0,
        "required_resources": ({"backend": "slurm", "seconds": cap, "cpus": 4, "memory_mib": 16384}
                               if spec["mode"] == "data_pipeline" else
                               {"backend": "i1", "seconds": cap, "min_free_mib": 73728}),
    }
    _write_json(output / "run_summary.json", summary)
    _write_json(output / "dispatch.json", {"status": "not_launched", "reason": "resource_gate"})
    _manifest(output, request_id, action)
    print(json.dumps(summary, sort_keys=True))
    return 75


def _environment_gate(profile: dict, action: str) -> dict | None:
    spec = ACTION_PROFILE[action]
    if (spec["runtime_smoke"] and spec["mode"] in {"stock", "intra", "cross"}
            and profile["inference_smoke"]["status"] != "enabled"):
        return {
            "status": "blocked",
            "code": "inference_smoke_disabled",
            "evidence": (
                "Inference smoke requires inference_smoke.status=enabled and intentional "
                "empty per-input MSAs; it must not run as a scientific precomputed-MSA case."
            ),
        }
    if profile["db_dir"] is None and spec["mode"] == "data_pipeline":
        return {
            "status": "blocked",
            "code": "database_unavailable",
            "evidence": (
                "No verified MSA database/HMMER tools are configured (db_dir is absent). "
                "The data-pipeline action requires a real database and remains blocked."
            ),
        }
    if (profile["db_dir"] is None and not spec["runtime_smoke"]
            and profile["msa_source"] not in PRECOMPUTED_MSA_SOURCES):
        return {
            "status": "blocked",
            "code": "msa_assets_unavailable",
            "evidence": (
                "No verified MSA database/HMMER tools and no validated precomputed AF3 "
                "JSON/A3M assets are configured. Ten-recycle scientific actions remain "
                "blocked; empty-MSA inference smoke is not a scientific substitute."
            ),
        }
    if profile["db_dir"] is None and not spec["runtime_smoke"]:
        prepared = profile["prepared_data"]
        try:
            if prepared is None:
                raise ProfileError("profile.prepared_data is required for precomputed MSA assets")
            value = _validate_input(_read_json(prepared), source="prepared_data")
            _inspect_precomputed_msa(value["value"], profile["prepared_data"].parent,
                                      profile["data_root"],
                                      require_paired=profile["msa_source"] == FULL_MSA_SOURCE)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            code = ("full_msa_assets_unavailable"
                    if profile["msa_source"] == FULL_MSA_SOURCE else "msa_assets_unavailable")
            return {
                "status": "blocked",
                "code": code,
                "evidence": (
                    "Precomputed AF3 JSON/A3M MSA assets are not yet locally validated for "
                    f"this scientific action: {type(error).__name__}: {str(error)[:500]}"
                ),
            }
    return None


def _command(profile: dict, action: str, output: Path, input_path: Path,
             policy_path: Path | None) -> list[str]:
    spec = ACTION_PROFILE[action]
    mode = spec["mode"]
    adapter = SCRIPT_PATH.with_name("run_af3_assembly_cluster_adapter.py")
    baseline_or_adapter = str(profile["baseline"]) if mode == "stock" else str(adapter)
    common = [
        str(profile["python"]), "-B", str(profile["launcher"]),
        "--mode", "off", "--no-require-worktree-imports",
        "--run-alphafold", baseline_or_adapter,
        "--dispatch-report", str(output / "dispatch.json"), "--",
    ]
    if mode == "data_pipeline":
        if profile["db_dir"] is None:
            raise ProfileError("pipeline requires a verified database directory")
        return common + [
            f"--json_path={input_path}",
            f"--output_dir={output / 'af3'}",
            f"--db_dir={profile['db_dir']}",
            "--run_data_pipeline=true", "--run_inference=false",
        ]
    if spec["runtime_smoke"] and mode in {"stock", "intra", "cross"}:
        if profile["inference_smoke"]["status"] != "enabled":
            raise ProfileError("inference smoke requires inference_smoke.status=enabled")
        if profile["db_dir"] is not None and action not in {"smoke_stock", "smoke_intra", "smoke_cross"}:
            raise ProfileError("empty-MSA smoke mode is limited to inference smoke actions")
        flags = [
            f"--json_path={input_path}",
            f"--output_dir={output / 'af3'}",
            f"--model_dir={profile['model_dir']}",
            "--run_data_pipeline=false", "--run_inference=true",
            f"--flash_attention_implementation={profile['flash']}",
            f"--num_diffusion_samples={spec['samples']}",
            f"--num_recycles={spec['recycles']}",
            "--buckets=" + ",".join(map(str, profile["buckets"])),
        ]
        if policy_path is not None:
            flags.insert(0, f"--af_unmask_spec={policy_path}")
        return common + flags
    if profile["db_dir"] is None and profile["msa_source"] not in PRECOMPUTED_MSA_SOURCES:
        raise ProfileError(
            "inference requires either a verified database directory, enabled empty-MSA smoke, "
            "or validated precomputed AF3 MSA assets")
    flags = [
        f"--json_path={input_path}",
        f"--output_dir={output / 'af3'}",
        f"--model_dir={profile['model_dir']}",
        "--run_data_pipeline=false", "--run_inference=true",
        f"--flash_attention_implementation={profile['flash']}",
        f"--num_diffusion_samples={spec['samples']}",
        f"--num_recycles={spec['recycles']}",
        "--buckets=" + ",".join(map(str, profile["buckets"])),
    ]
    if profile["db_dir"] is not None:
        flags.insert(3, f"--db_dir={profile['db_dir']}")
    if policy_path is not None:
        flags.insert(0, f"--af_unmask_spec={policy_path}")
    return common + flags


def _run(profile: dict, action: str, output_dir: Path) -> int:
    started = time.monotonic()
    started_at = _utc_now()
    spec = ACTION_PROFILE[action]
    mode = spec["mode"]
    cap = _time_cap(spec)
    output = output_dir.resolve()
    request_id = _request_id(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    gate = profile["gates"][action]
    if gate["status"] != "approved":
        return _blocked(output, profile, action, request_id, gate)
    environment_gate = _environment_gate(profile, action)
    if environment_gate is not None:
        return _blocked(output, profile, action, request_id, environment_gate)
    deadline = started + cap - INTERNAL_MARGIN_SECONDS
    summary = {
        "schema": SUMMARY_SCHEMA, "status": "preflight", "request_id": request_id, "action": action,
        "profile_id": profile["profile_id"], "source_snapshot_id": profile["snapshot"],
        "stock": profile["stock"],
        "mode": mode, "runtime_smoke": spec["runtime_smoke"],
        "scientific_condition": not spec["runtime_smoke"] and mode != "data_pipeline",
        "time_cap_seconds": cap, "resource_gate": gate,
        "profile_sha256": profile["profile_sha256"],
        "launcher": {"path": str(profile["launcher"]), "sha256": _sha256(profile["launcher"])},
        "baseline": {"path": str(profile["baseline"]), "sha256": _sha256(profile["baseline"])},
        "python": str(profile["python"]), "package_root": str(profile["package_root"]),
        "model_dir": str(profile["model_dir"]),
        "db_dir": None if profile["db_dir"] is None else str(profile["db_dir"]),
        "inference_smoke": profile["inference_smoke"],
        "msa_source": profile["msa_source"],
        "input_json": str(profile["input_json"]), "prepared_data": None, "policy": None,
        "seed": SEED if spec["samples"] else None, "samples": spec["samples"],
        "num_recycles": spec["recycles"], "trunk_forwards": spec["recycles"] + 1 if spec["recycles"] else None,
        "started_at": started_at,
    }
    try:
        probe = _probe_runtime(profile, action, min(30.0, deadline - time.monotonic()))
        summary["runtime_probe"] = probe
        if mode == "data_pipeline":
            prepared = _prepare_pipeline_input(profile, output)
            input_path = prepared["path"]
            summary["pipeline_input"] = {key: value for key, value in prepared.items() if key != "path"}
        else:
            policy_path, policy, prepared = _prepare_policy_or_stock(profile, action, output)
            input_path = output / "prepared_data.json"
            summary["prepared_data"] = {key: value for key, value in prepared.items()}
            if policy is not None:
                summary["policy"] = {"path": str(policy_path), "sha256": _sha256(policy_path),
                                     "mode": policy["value"]["mode"],
                                     "template_digest": policy["value"]["template_digest"]}
        command = _command(profile, action, output, input_path,
                           output / "policy.json" if mode in {"intra", "cross"} else None)
        summary["command"] = command
        env = {**_runtime_environment(profile),
               "AF3_ASSEMBLY_BASELINE": str(profile["baseline"]),
               "AF3_ASSEMBLY_PACKAGE_ROOT": str(profile["package_root"]),
               "AF3_ASSEMBLY_SOURCE_ROOT": str(profile["source_root"]),
               "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        summary["libcifpp"] = _libcifpp_record(profile)
        summary["runtime_environment"] = {
            "PYTHONPATH": env["PYTHONPATH"],
            LIBCIFPP_DATA_ENV: env.get(LIBCIFPP_DATA_ENV),
        }
        code, timed_out = _run_command(command, cwd=profile["source_root"], env=env,
                                       stdout_path=output / "runner.stdout.log",
                                       stderr_path=output / "runner.stderr.log", deadline=deadline)
        if timed_out:
            summary.update(status="resource_blocked", blocker="wall_limit",
                           reason=f"action exceeded the {cap}-second cap")
            code = 75
        elif code:
            summary.update(status="failed", blocker="child_exit", reason=f"AF3 launcher exited {code}")
        else:
            if mode == "data_pipeline":
                prepared_path = _copy_pipeline_result(output)
                summary["prepared_data"] = {"artifact": "prepared_data.json", "sha256": _sha256(prepared_path)}
            if mode not in {"intra", "cross"}:
                _write_json(output / "policy.json", {
                    "schema": "af3.assembly_cluster_policy_marker/v1",
                    "status": "not_applicable",
                    "mode": mode,
                })
            summary.update(status="succeeded", blocker=None, reason=None)
        summary["exit_code"] = code
    except subprocess.TimeoutExpired:
        summary.update(status="resource_blocked", blocker="preflight_timeout",
                       reason="AF3 runtime probe exceeded the time cap", exit_code=75)
        code = 75
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        summary.update(status="preflight_failed", blocker=type(error).__name__, reason=str(error)[:2000],
                       exit_code=65)
        code = 65
    summary["wall_seconds"] = round(time.monotonic() - started, 3)
    summary["finished_at"] = _utc_now()
    _archive(output)
    if not (output / "dispatch.json").is_file():
        _write_json(output / "dispatch.json", {"status": "not_written"})
    _write_json(output / "run_summary.json", summary)
    _manifest(output, request_id, action)
    print(json.dumps({"request_id": request_id, "action": action, "status": summary["status"],
                      "exit_code": code}, sort_keys=True))
    return code


def _check() -> int:
    profile = _load_profile()
    msa_assets = None
    if profile["prepared_data"] is not None:
        prepared = _validate_input(_read_json(profile["prepared_data"]), source="prepared_data")
        if profile["msa_source"] in PRECOMPUTED_MSA_SOURCES:
            msa_assets = _inspect_precomputed_msa(
                prepared["value"], profile["prepared_data"].parent, profile["data_root"],
                require_paired=profile["msa_source"] == FULL_MSA_SOURCE)
    else:
        if profile["msa_source"] in PRECOMPUTED_MSA_SOURCES:
            raise ProfileError("precomputed MSA source requires profile.prepared_data")
        prepared = None
    smoke_prepared = None
    if profile["smoke_prepared_data"] is not None:
        smoke_prepared = _validate_input(_read_json(profile["smoke_prepared_data"]),
                                         source="smoke_prepared_data")
        _require_empty_msa(smoke_prepared["value"], "smoke_prepared_data")
    policies = {
        mode: _validate_policy(_read_json(profile["policies"][mode]), mode=mode,
                               data_root=profile["data_root"], policy_path=profile["policies"][mode],
                               field=f"policies.{mode}")
        for mode in ("intra", "cross")
    }
    probe = _probe_runtime(profile, "smoke_stock", 60.0)
    result = {
        "schema": CHECK_SCHEMA, "status": "valid",
        "profile_id": profile["profile_id"], "source_snapshot_id": profile["snapshot"],
        "stock": profile["stock"],
        "source_root": str(profile["source_root"]), "launcher": str(profile["launcher"]),
        "launcher_sha256": _sha256(profile["launcher"]), "baseline": str(profile["baseline"]),
        "baseline_sha256": _sha256(profile["baseline"]), "python": str(profile["python"]),
        "package_root": str(profile["package_root"]), "runtime_probe": probe,
        "db_dir": None if profile["db_dir"] is None else str(profile["db_dir"]),
        "libcifpp": _libcifpp_record(profile),
        "msa_source": profile["msa_source"], "inference_smoke": profile["inference_smoke"],
        "prepared_data": None if prepared is None else {"chains": prepared["chain_ids"],
                                                        "sha256": _sha256(profile["prepared_data"]),
                                                        "msa_assets": msa_assets},
        "smoke_prepared_data": None if smoke_prepared is None else {
            "chains": smoke_prepared["chain_ids"],
            "sha256": _sha256(profile["smoke_prepared_data"]),
            "msa_source": "empty",
        },
        "policies": {mode: policy["value"]["template_digest"] for mode, policy in policies.items()},
        "resource_gates": profile["gates"],
        "actions": {action: ACTION_PROFILE[action] for action in ACTIONS},
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-profile", action="store_true")
    parser.add_argument("--action", choices=ACTIONS)
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.check_profile:
        if args.action or args.output_dir:
            _parser().error("--check-profile cannot be combined with job arguments")
        try:
            return _check()
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, subprocess.TimeoutExpired) as error:
            print(json.dumps({"schema": CHECK_SCHEMA, "status": "invalid",
                              "error_type": type(error).__name__, "reason": str(error)[:2000]}, sort_keys=True))
            return 65
    if args.action is None or args.output_dir is None:
        _parser().error("--action and --output-dir are required")
    try:
        profile = _load_profile()
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        output = args.output_dir.resolve()
        output.mkdir(mode=0o700, parents=True, exist_ok=True)
        request_id = args.output_dir.parent.name
        summary = {"schema": SUMMARY_SCHEMA, "status": "preflight_failed", "request_id": request_id,
                   "action": args.action, "blocker": type(error).__name__, "reason": str(error)[:2000],
                   "time_cap_seconds": _time_cap(ACTION_PROFILE[args.action]),
                   "started_at": _utc_now(), "finished_at": _utc_now()}
        _write_json(output / "run_summary.json", summary)
        _write_json(output / "dispatch.json", {"status": "not_launched", "reason": "profile_invalid"})
        _manifest(output, request_id, args.action)
        print(json.dumps(summary, sort_keys=True))
        return 65
    return _run(profile, args.action, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
