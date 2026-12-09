#!/usr/bin/env python3
"""Shared contract for the isolated AF3 generated-runtime overlay."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Mapping


SCHEMA = "af3.assembly_generated_runtime_manifest/v1"
MANIFEST_RELATIVE = Path("deployment") / "generated-runtime-files.json"
GENERATED_ROLE_PATHS = {
    "cpp_shared_object": Path("src/alphafold3/cpp.cpython-312-x86_64-linux-gnu.so"),
    "ccd_msgpack": Path("src/alphafold3/constants/converters/ccd.msgpack"),
    "chemical_component_sets_msgpack": Path(
        "src/alphafold3/constants/converters/chemical_component_sets.msgpack"),
}
STOCK_SOURCE_PATHS = {
    "output_terms_of_use": Path("OUTPUT_TERMS_OF_USE.md"),
}
STOCK_RESOURCE_ROLE_PATHS = {
    "output_terms_of_use": Path("src/alphafold3/OUTPUT_TERMS_OF_USE.md"),
}
ROLE_PATHS = {**GENERATED_ROLE_PATHS, **STOCK_RESOURCE_ROLE_PATHS}


def artifact_set_sha256(rows: Iterable[Mapping[str, object]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: str(item["role"])):
        digest.update(str(row["role"]).encode("utf-8") + b"\0")
        digest.update(str(row["path"]).encode("utf-8") + b"\0")
        digest.update(str(row["sha256"]).encode("ascii") + b"\0")
    return digest.hexdigest()
