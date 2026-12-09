#!/usr/bin/env python3
"""Build a self-contained isolated deployment from git archive 8fc14fc.

The package has a stock checkout created only from the pinned commit, an
explicit overlay whitelist, and a per-file stock manifest.  Launcher and
baseline digests are derived from that stock checkout; only real-environment
paths remain placeholders for a read-only preflight to resolve.  This helper
performs no network access and never overwrites or deletes paths.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import time

import af3_assembly_generated_runtime as generated_runtime


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
DEFAULT_OVERLAY_MANIFEST = REPO / "cluster" / "af3-assembly-pilot-8fc14fc-v1.deploy-manifest.json"
COMMIT = "8fc14fc2d3032396a8473f19761455b120073f52"
SHORT = "8fc14fc"
PACKAGE_NAME = "af3-assembly-cluster-deploy-8fc14fc-v1"
LAUNCHER_RELATIVE = "scripts/run_af3_grid_triattn_a100.py"
BASELINE_RELATIVE = "run_alphafold.py"


class BuildError(ValueError):
    """The source or destination is unsafe."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> object:
    info = path.stat()
    if not path.is_file() or info.st_size > 8 * 1024 * 1024:
        raise BuildError(f"Expected a bounded regular JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        if data:
            self.digest.update(data)
        return data


def _git(*args: str) -> str:
    result = subprocess.run(["git", "-C", str(REPO), *args], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise BuildError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _extract_stock(destination: Path) -> str:
    commit = _git("rev-parse", f"{COMMIT}^{{commit}}")
    if commit != COMMIT:
        raise BuildError(f"Expected commit {COMMIT}, found {commit}")
    process = subprocess.Popen(["git", "-C", str(REPO), "archive", "--format=tar", COMMIT],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    reader = HashingReader(process.stdout)
    try:
        with tarfile.open(fileobj=reader, mode="r|") as archive:
            for member in archive:
                name = Path(member.name)
                if name.is_absolute() or not name.parts or ".." in name.parts:
                    raise BuildError(f"Unsafe git archive member: {member.name}")
                if not (member.isfile() or member.isdir()):
                    raise BuildError(f"Unsupported git archive member: {member.name}")
                archive.extract(member, destination, filter="data")
    except Exception:
        process.kill()
        process.wait()
        raise
    process.wait()
    if process.returncode:
        raise BuildError(process.stderr.read().decode("utf-8", "replace"))
    return reader.digest.hexdigest()


def _stock_manifest(stock: Path) -> dict:
    files = []
    total = 0
    for directory, dirs, names in os.walk(stock, followlinks=False):
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise BuildError(f"Stock checkout contains a symlink: {Path(directory) / name}")
        for name in names:
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if not stat.S_ISREG(mode):
                raise BuildError(f"Stock checkout contains a non-regular file: {path}")
            relative = path.relative_to(stock).as_posix()
            digest = _sha256(path)
            size = path.stat().st_size
            files.append({"path": relative, "bytes": size, "sha256": digest})
            total += size
    files.sort(key=lambda row: row["path"])
    tree = hashlib.sha256()
    for row in files:
        tree.update(row["path"].encode("utf-8") + b"\0" + row["sha256"].encode("ascii") + b"\0")
    return {
        "schema": "af3.assembly_cluster_stock_manifest/v1",
        "commit": COMMIT,
        "tree_object": _git("rev-parse", f"{COMMIT}^{{tree}}"),
        "tree_sha256": tree.hexdigest(),
        "file_count": len(files),
        "bytes": total,
        "files": files,
    }


def _declared_stock_digest(stock: Path, manifest: dict, relative: str) -> str:
    rows = [row for row in manifest["files"] if row["path"] == relative]
    if len(rows) != 1:
        raise BuildError(f"Expected exactly one stock manifest row for {relative}")
    row = rows[0]
    path = stock / relative
    if not path.is_file() or path.stat().st_size != row["bytes"] or _sha256(path) != row["sha256"]:
        raise BuildError(f"Stock manifest disagreement for {relative}")
    return row["sha256"]


def _stage_generated_runtime(stock: Path, target: Path,
                             sources: dict[str, Path | None], stock_manifest: dict) -> dict:
    manifest_path = target / generated_runtime.MANIFEST_RELATIVE
    provided = {role: source for role, source in sources.items() if source is not None}
    if provided and set(provided) != set(generated_runtime.GENERATED_ROLE_PATHS):
        raise BuildError("Provide all three generated runtime files or none")
    rows = []
    for role, relative in generated_runtime.GENERATED_ROLE_PATHS.items():
        if role not in provided:
            continue
        source = provided[role].expanduser().resolve(strict=True)
        if not source.is_file() or source.is_symlink():
            raise BuildError(f"Generated runtime source must be a regular file: {source}")
        if source.name != relative.name:
            raise BuildError(
                f"Generated runtime source has the wrong leaf name for {role}: {source.name}")
        size = source.stat().st_size
        if size < 1 or size > 1024 * 1024 * 1024:
            raise BuildError(f"Generated runtime source has an unsafe size: {source}")
        if role == "cpp_shared_object" and source.read_bytes()[:4] != b"\x7fELF":
            raise BuildError(f"Generated cpp shared object is not ELF: {source}")
        digest = _sha256(source)
        destination = stock / relative
        if destination.exists():
            raise BuildError(f"Generated runtime target already exists: {destination}")
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        destination.chmod(0o600)
        if destination.stat().st_size != size or _sha256(destination) != digest:
            raise BuildError(f"Generated runtime copy verification failed: {destination}")
        rows.append({"role": role, "path": relative.as_posix(), "bytes": size,
                     "sha256": digest, "origin": str(source)})
    if provided:
        role = "output_terms_of_use"
        source_relative = generated_runtime.STOCK_SOURCE_PATHS[role]
        source = stock / source_relative
        pinned = _declared_stock_digest(stock, stock_manifest, source_relative.as_posix())
        digest = _sha256(source)
        if digest != pinned:
            raise BuildError(
                "Tracked OUTPUT_TERMS_OF_USE.md does not match the pinned stock manifest")
        destination = stock / generated_runtime.STOCK_RESOURCE_ROLE_PATHS[role]
        if destination.exists():
            raise BuildError(f"Stock package resource target already exists: {destination}")
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        destination.chmod(0o600)
        if (destination.stat().st_size != source.stat().st_size
                or _sha256(destination) != pinned):
            raise BuildError(f"Stock package resource copy verification failed: {destination}")
        rows.append({
            "role": role,
            "path": generated_runtime.STOCK_RESOURCE_ROLE_PATHS[role].as_posix(),
            "bytes": source.stat().st_size,
            "sha256": pinned,
            "origin": f"stock:{source_relative.as_posix()}",
        })
    manifest = {
        "schema": generated_runtime.SCHEMA,
        "stock_commit": COMMIT,
        "status": "provisioned" if rows else "unprovisioned",
        "file_count": len(rows),
        "artifact_set_sha256": generated_runtime.artifact_set_sha256(rows),
        "files": rows,
    }
    _write_json(manifest_path, manifest)
    return {
        "manifest": generated_runtime.MANIFEST_RELATIVE.as_posix(),
        "manifest_sha256": _sha256(manifest_path),
        "status": manifest["status"],
        "artifact_set_sha256": manifest["artifact_set_sha256"],
        "files": rows,
    }

def _validate_generated_sources(sources: dict[str, Path | None]) -> dict[str, Path]:
    provided = {role: source for role, source in sources.items() if source is not None}
    if provided and set(provided) != set(generated_runtime.GENERATED_ROLE_PATHS):
        raise BuildError("Provide all three generated runtime files or none")
    validated = {}
    for role, source in provided.items():
        relative = generated_runtime.GENERATED_ROLE_PATHS[role]
        candidate = source.expanduser().resolve(strict=True)
        if not candidate.is_file() or candidate.is_symlink():
            raise BuildError(f"Generated runtime source must be a regular file: {candidate}")
        if candidate.name != relative.name:
            raise BuildError(
                f"Generated runtime source has the wrong leaf name for {role}: {candidate.name}")
        size = candidate.stat().st_size
        if size < 1 or size > 1024 * 1024 * 1024:
            raise BuildError(f"Generated runtime source has an unsafe size: {candidate}")
        if role == "cpp_shared_object" and candidate.read_bytes()[:4] != b"\x7fELF":
            raise BuildError(f"Generated cpp shared object is not ELF: {candidate}")
        validated[role] = candidate
    return validated


def _artifact_set_sha256(manifest: dict) -> str:
    digest = hashlib.sha256()
    for row in sorted(manifest["files"], key=lambda item: item["target"]):
        digest.update(row["target"].encode("utf-8") + b"\0"
                      + row["sha256"].encode("ascii") + b"\0")
    return digest.hexdigest()


def _copy_overlay(target: Path, overlay_manifest: Path) -> list[dict]:
    manifest = _read_json(overlay_manifest)
    if not isinstance(manifest, dict) or manifest.get("schema") != "af3.assembly_cluster_deploy_manifest/v2":
        raise BuildError("Unsupported overlay deployment manifest")
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise BuildError("Overlay manifest has no files")
    if manifest.get("artifact_set_sha256") != _artifact_set_sha256(manifest):
        raise BuildError("Overlay artifact-set digest does not match its file rows")
    copied = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"source", "target", "bytes", "sha256"}:
            raise BuildError(f"Invalid overlay row {index}")
        raw_source = WORKSPACE / row["source"]
        if raw_source.is_symlink():
            raise BuildError(f"Overlay source must not be a symbolic link: {row['source']}")
        source = raw_source.resolve()
        if not source.is_relative_to(WORKSPACE) or not source.is_file():
            raise BuildError(f"Overlay source is missing or escapes the workspace: {row['source']}")
        relative = Path(row["target"])
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise BuildError(f"Unsafe overlay target: {row['target']}")
        if relative.name in {".env", "credentials", "id_rsa", "id_ed25519"} or relative.suffix in {".pyc", ".pem", ".key"}:
            raise BuildError(f"Refusing sensitive or cache-like overlay target: {relative}")
        if source.stat().st_size != row["bytes"] or _sha256(source) != row["sha256"]:
            raise BuildError(f"Overlay source hash mismatch: {row['source']}")
        destination = target / relative
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        destination.chmod(0o600)
        copied.append({"path": relative.as_posix(), "bytes": row["bytes"], "sha256": row["sha256"]})
    return copied


def _archive_tree(target: Path, archive_path: Path) -> str:
    with archive_path.open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            root = tarfile.TarInfo(PACKAGE_NAME)
            root.type = tarfile.DIRTYPE
            root.mode = 0o700
            root.mtime = 0
            archive.addfile(root)
            for path in sorted(target.rglob("*")):
                relative = path.relative_to(target).as_posix()
                info = archive.gettarinfo(str(path), arcname=f"{PACKAGE_NAME}/{relative}")
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o700 if path.is_dir() else 0o600
                if path.is_file():
                    with path.open("rb") as handle:
                        archive.addfile(info, handle)
                else:
                    archive.addfile(info)
    return _sha256(archive_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--overlay-manifest", type=Path, default=DEFAULT_OVERLAY_MANIFEST)
    parser.add_argument("--generated-cpp-so", type=Path)
    parser.add_argument("--generated-ccd-msgpack", type=Path)
    parser.add_argument("--generated-chemical-component-sets-msgpack", type=Path)
    args = parser.parse_args(argv)
    generated_sources = {
        "cpp_shared_object": args.generated_cpp_so,
        "ccd_msgpack": args.generated_ccd_msgpack,
        "chemical_component_sets_msgpack": args.generated_chemical_component_sets_msgpack,
    }
    try:
        validated_generated = _validate_generated_sources(generated_sources)
    except OSError as error:
        raise SystemExit(f"Generated runtime source cannot be resolved: {error}") from error
    target = args.target.resolve()
    if target.exists():
        raise SystemExit(f"Destination already exists; inspect it instead: {target}")
    if args.archive is not None and args.archive.resolve().exists():
        raise SystemExit(f"Archive already exists; inspect it instead: {args.archive.resolve()}")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    target.mkdir(mode=0o700)
    stock = target / "stock"
    stock.mkdir(mode=0o700)
    archive_sha256 = _extract_stock(stock)
    manifest = _stock_manifest(stock)
    manifest_path = target / "deployment" / "stock-files.json"
    _write_json(manifest_path, manifest)
    runtime = _stage_generated_runtime(stock, target, validated_generated, manifest)
    overlay = _copy_overlay(target, args.overlay_manifest.resolve(strict=True))

    profile_path = target / "profile.json"
    profile = _read_json(profile_path)
    if not isinstance(profile, dict):
        raise BuildError("Copied profile must be a JSON object")
    profile.update(
        source_commit=COMMIT,
        source_manifest_sha256=_sha256(manifest_path),
        source_tree_sha256=manifest["tree_sha256"],
        generated_runtime_manifest=runtime["manifest"],
        generated_runtime_manifest_sha256=runtime["manifest_sha256"],
        launcher_sha256=_declared_stock_digest(stock, manifest, LAUNCHER_RELATIVE),
        baseline_sha256=_declared_stock_digest(stock, manifest, BASELINE_RELATIVE),
    )
    _write_json(profile_path, profile)
    for row in overlay:
        if row["path"] == "profile.json":
            row["bytes"] = profile_path.stat().st_size
            row["sha256"] = _sha256(profile_path)
            break
    else:
        raise BuildError("Overlay manifest must include profile.json")
    deployment = {
        "schema": "af3.assembly_cluster_deployment/v1",
        "deployment_name": PACKAGE_NAME,
        "template": "af3-assembly-pilot-8fc14fc-v1",
        "stock": {
            "commit": COMMIT,
            "tree_object": manifest["tree_object"],
            "tree_sha256": manifest["tree_sha256"],
            "archive_sha256": archive_sha256,
            "manifest": "deployment/stock-files.json",
            "manifest_sha256": _sha256(manifest_path),
            "file_count": manifest["file_count"],
            "bytes": manifest["bytes"],
        },
        "overlay_files": overlay,
        "generated_runtime": runtime,
        "profile": {
            "path": "profile.json",
            "placeholder": True,
            "placeholder_scope": "real-environment paths only",
            "resolved_digests": ["launcher_sha256", "baseline_sha256"],
            "generated_runtime_manifest": runtime["manifest"],
            "required_edits": ["source_root", "af3_python", "baseline", "package_root",
                               "model_dir", "data_root"],
            "optional_environment_edits": [
                "db_dir: required only for pipeline or database-backed inference",
                "msa_source: set precomputed_af3_assets only after main-validated AF3 JSON/A3M assets exist",
            ],
        },
        "preflight_required": [
            "verify extracted stock tree against deployment/stock-files.json",
            "resolve absolute deployment profile paths inside the isolated deployment",
            "probe the chosen AF3 Python, package import, JAX GPU device, models and databases",
            "run the overlay entry with --check-profile before registration",
        ],
    }
    _write_json(target / "deployment" / "deployment-manifest.json", deployment)
    result = {"status": "built", "target": str(target), "archive": None,
              "archive_sha256": None, **deployment}
    if args.archive is not None:
        archive_path = args.archive.resolve()
        archive_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        result["archive_sha256"] = _archive_tree(target, archive_path)
        result["archive"] = str(archive_path)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
