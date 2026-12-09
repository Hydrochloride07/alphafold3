#!/usr/bin/env python3
"""Validate and atomically register the frozen assembly-template fragment.

This helper runs beside the staged overlay.  It never accepts shell commands,
never contacts the cluster, and refuses to replace an existing template with a
different definition.  Without ``--apply`` it only reports the proposed merge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time


TEMPLATE = "af3-assembly-pilot-8fc14fc-v1"
FRAGMENT = Path("registry") / f"{TEMPLATE}.template.fragment.json"
CATALOG_RELATIVE = Path("tools") / "slurm_mcp" / "templates.json"
ACTIONS = ("pipeline", "smoke_pipeline", "smoke_stock", "smoke_intra",
           "smoke_cross", "stock", "intra", "cross")
ARTIFACTS = ("summary", "manifest", "dispatch", "prepared_data", "policy", "predictions")
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")

SCRIPT_PATH = Path(__file__).resolve()
OVERLAY_ROOT = SCRIPT_PATH.parents[1]
PROJECT_ROOT = OVERLAY_ROOT.parents[1]


class RegistrationError(ValueError):
    """The fragment or catalog is unsafe or inconsistent."""


def _read_json(path: Path, limit: int = 8 * 1024 * 1024) -> object:
    info = path.stat()
    if not path.is_file() or info.st_size > limit:
        raise RegistrationError(f"Expected a bounded regular JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_integer(value: object, field: str) -> int:
    if type(value) is not int or value < 1:
        raise RegistrationError(f"{field} must be a positive integer")
    return value


def _fragment() -> dict:
    path = OVERLAY_ROOT / FRAGMENT
    value = _read_json(path)
    if not isinstance(value, dict) or list(value) != [TEMPLATE]:
        raise RegistrationError(f"{FRAGMENT} must contain exactly the {TEMPLATE} entry")
    spec = value[TEMPLATE]
    if not isinstance(spec, dict):
        raise RegistrationError("Template definition must be an object")
    required = {"description", "entry", "args", "resources", "route", "parameters", "artifacts"}
    if not required.issubset(spec) or set(spec) - required:
        raise RegistrationError(f"Template fields must be exactly {sorted(required)}")
    if not isinstance(spec["description"], str) or not spec["description"].strip():
        raise RegistrationError("Template description must be non-empty")
    entry = Path(spec["entry"])
    if entry.is_absolute() or not entry.parts or ".." in entry.parts or entry.suffix != ".py":
        raise RegistrationError("Template entry must be a contained Python path")
    if not (PROJECT_ROOT / entry).resolve().is_relative_to(PROJECT_ROOT) or not (PROJECT_ROOT / entry).is_file():
        raise RegistrationError(f"Template entry does not exist inside the project: {entry}")
    if spec["args"] != []:
        raise RegistrationError("This template must not carry fixed shell arguments")

    resources = spec["resources"]
    if not isinstance(resources, dict) or set(resources) != {"slurm", "i1"}:
        raise RegistrationError("resources must define exactly slurm and i1")
    slurm = resources["slurm"]
    if not isinstance(slurm, dict) or set(slurm) != {"seconds", "cpus", "memory_mib"}:
        raise RegistrationError("Invalid Slurm resource fields")
    if slurm["seconds"] != 300 or slurm["seconds"] % 60:
        raise RegistrationError("Slurm registration must be exactly 300 seconds")
    _positive_integer(slurm["cpus"], "resources.slurm.cpus")
    _positive_integer(slurm["memory_mib"], "resources.slurm.memory_mib")
    i1 = resources["i1"]
    if not isinstance(i1, dict) or set(i1) != {"seconds", "min_free_mib"}:
        raise RegistrationError("Invalid i1 resource fields")
    if i1["seconds"] != 300:
        raise RegistrationError("i1 registration must be exactly 300 seconds")
    _positive_integer(i1["min_free_mib"], "resources.i1.min_free_mib")

    parameters = spec["parameters"]
    if not isinstance(parameters, dict) or set(parameters) != {"action"}:
        raise RegistrationError("The only permitted parameter is action")
    action = parameters["action"]
    if not isinstance(action, dict) or set(action) != {"choices", "default"}:
        raise RegistrationError("action must define choices and default only")
    if action["choices"] != list(ACTIONS) or action["default"] != "pipeline":
        raise RegistrationError("action choices or default do not match the frozen action set")
    route = spec["route"]
    if not isinstance(route, dict) or set(route) != {"parameter", "backends"}:
        raise RegistrationError("Invalid route fields")
    expected = {name: ("slurm" if name in {"pipeline", "smoke_pipeline"} else "i1") for name in ACTIONS}
    if route["parameter"] != "action" or route["backends"] != expected:
        raise RegistrationError("route must send pipeline actions to Slurm and GPU actions to i1")

    artifacts = spec["artifacts"]
    if not isinstance(artifacts, dict) or tuple(sorted(artifacts)) != tuple(sorted(ARTIFACTS)):
        raise RegistrationError(f"artifacts must define exactly {ARTIFACTS}")
    for name, filename in artifacts.items():
        if not isinstance(filename, str) or Path(filename).name != filename or filename in {".", ".."}:
            raise RegistrationError(f"Artifact {name} must be a direct output filename")
    return {"name": TEMPLATE, "spec": spec, "sha256": _sha256(path)}


def _write_catalog(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.monotonic_ns()}")
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--expected-before", type=int)
    args = parser.parse_args(argv)
    catalog_path = (PROJECT_ROOT / CATALOG_RELATIVE).resolve()
    if not catalog_path.is_relative_to(PROJECT_ROOT):
        raise SystemExit("Catalog escaped the project root")
    fragment = _fragment()
    catalog = _read_json(catalog_path)
    if not isinstance(catalog, dict):
        raise SystemExit("Template catalog must be a JSON object")
    existing = catalog.get(TEMPLATE)
    if existing is not None:
        if existing != fragment["spec"]:
            raise SystemExit("Template name already exists with a different definition")
        status = "already_registered"
        merged = catalog
    else:
        if args.expected_before is not None and len(catalog) != args.expected_before:
            raise SystemExit(
                f"Catalog has {len(catalog)} templates, expected {args.expected_before}; stop and re-inspect")
        if args.apply and args.expected_before is None:
            raise SystemExit("--apply requires --expected-before from a fresh cluster_templates check")
        merged = {**catalog, TEMPLATE: fragment["spec"]}
        status = "would_register"
    result = {
        "schema": "af3.assembly_cluster_registration/v1",
        "status": status,
        "apply": args.apply,
        "template": TEMPLATE,
        "fragment": str(OVERLAY_ROOT / FRAGMENT),
        "fragment_sha256": fragment["sha256"],
        "catalog": str(catalog_path),
        "templates_before": len(catalog),
        "templates_after": len(merged),
    }
    if args.apply and status == "would_register":
        _write_catalog(catalog_path, merged)
        result["status"] = "registered"
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
