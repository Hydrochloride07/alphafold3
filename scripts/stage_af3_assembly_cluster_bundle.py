#!/usr/bin/env python3
"""Stage the manifest-listed cluster overlay into a new local directory.

The destination is intentionally exclusive: this helper never overwrites or
removes an existing bundle.  It verifies every source byte against the
deployment manifest before copying, so ``cluster_scp`` can upload one verified
directory tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
DEFAULT_MANIFEST = REPO / "cluster" / "af3-assembly-pilot-8fc14fc-v1.deploy-manifest.json"
SCHEMA = "af3.assembly_cluster_deploy_manifest/v2"


class StagingError(ValueError):
    """The deployment manifest or destination is unsafe."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> object:
    info = path.stat()
    if not path.is_file() or info.st_size > 1024 * 1024:
        raise StagingError(f"Expected a bounded regular JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _contained(path: Path, root: Path, field: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise StagingError(f"{field} escapes {root}")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest_path = args.manifest.resolve(strict=True)
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise SystemExit(f"Expected a {SCHEMA} manifest")
    if not isinstance(manifest.get("source_commit"), str) or not manifest["source_commit"]:
        raise SystemExit("Manifest must pin source_commit")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise SystemExit("Manifest must list files")
    target = args.target.resolve()
    if target.exists():
        raise SystemExit(f"Destination already exists; inspect it instead of overwriting: {target}")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = []
    seen = set()
    for index, row in enumerate(files):
        if not isinstance(row, dict) or set(row) != {"source", "target", "bytes", "sha256"}:
            raise SystemExit(f"Invalid file row {index}")
        source = _contained(WORKSPACE / row["source"], WORKSPACE, f"files[{index}].source")
        relative = Path(row["target"])
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise SystemExit(f"Invalid target path: {row['target']}")
        if relative in seen:
            raise SystemExit(f"Duplicate target path: {relative}")
        seen.add(relative)
        if not source.is_file():
            raise SystemExit(f"Missing source file: {source}")
        size = source.stat().st_size
        digest = _sha256(source)
        if row["bytes"] != size or row["sha256"] != digest:
            raise SystemExit(f"Manifest hash mismatch for {row['source']}")
        verified.append((source, target / relative, size, digest))

    target.mkdir(mode=0o700)
    for source, destination, size, digest in verified:
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        destination.chmod(0o600)
    bundle = {
        "schema": "af3.assembly_cluster_bundle/v1",
        "source_commit": manifest["source_commit"],
        "overlay": manifest["overlay"],
        "target": str(target),
        "files": [{"path": str(destination.relative_to(target)), "bytes": size, "sha256": digest}
                  for _, destination, size, digest in verified],
    }
    (target / "bundle_manifest.json").write_text(
        json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "staged", **bundle}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
