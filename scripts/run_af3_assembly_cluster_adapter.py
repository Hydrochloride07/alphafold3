#!/usr/bin/env python
"""Cluster-only adapter that injects the overlay assembly runtime.

The stock AlphaFold 3 package, baseline script, and Grid launcher remain at
their verified snapshot paths.  Only ``assembly_templates`` and its pure mask
helper are loaded from the immutable overlay and registered in ``sys.modules``.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import sys


OVERLAY_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = OVERLAY_ROOT / "runtime"


def _prepend(path: Path) -> None:
    value = str(path)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)


def _required_env(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    path = Path(value).expanduser().resolve(strict=True)
    return path


def _inject_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load overlay module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


SOURCE_ROOT = _required_env("AF3_ASSEMBLY_SOURCE_ROOT").resolve(strict=True)
BASELINE_PATH = _required_env("AF3_ASSEMBLY_BASELINE")
PACKAGE_ROOT = _required_env("AF3_ASSEMBLY_PACKAGE_ROOT")

for path in (SOURCE_ROOT, SOURCE_ROOT / "src", SOURCE_ROOT / "mod", RUNTIME_ROOT):
    if path.is_dir():
        _prepend(path)

package = importlib.import_module("alphafold3")
package_path = Path(package.__file__).resolve()
if not package_path.is_relative_to(PACKAGE_ROOT):
    raise SystemExit(f"alphafold3 resolved to {package_path}, not {PACKAGE_ROOT}")

model_package = importlib.import_module("alphafold3.model")
_inject_module("alphafold3.model.assembly_template_masks", RUNTIME_ROOT / "assembly_template_masks.py")
assembly_templates = _inject_module(
    "alphafold3.model.assembly_templates", RUNTIME_ROOT / "assembly_templates.py"
)
setattr(model_package, "assembly_template_masks", sys.modules["alphafold3.model.assembly_template_masks"])
setattr(model_package, "assembly_templates", assembly_templates)


def _import_baseline():
    spec = importlib.util.spec_from_file_location("_af3_assembly_cluster_baseline", BASELINE_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load baseline run_alphafold.py: {BASELINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = _import_baseline()


def _stock_flag_api():
    """Returns the pinned stock flags module and registry.

    The pinned 8fc14fc baseline imports ``from absl import flags`` and exposes
    ``flags.FLAGS``.  Other stock snapshots may export a module-level ``FLAGS``
    instead.  The Abseil registry is the final fallback, but only after the
    baseline has been imported so both point at the same parsed registry.
    """
    flags_module = getattr(baseline, "flags", None)
    registry = getattr(flags_module, "FLAGS", None)
    if registry is None:
        registry = getattr(baseline, "FLAGS", None)
    if registry is None:
        import absl.flags as absl_flags

        flags_module = absl_flags
        registry = absl_flags.FLAGS
    if flags_module is None or not callable(getattr(flags_module, "DEFINE_string", None)):
        import absl.flags as absl_flags

        flags_module = absl_flags
    return flags_module, registry


_FLAGS_MODULE, _STOCK_FLAGS = _stock_flag_api()
baseline_app = getattr(baseline, "app", None)
if not callable(getattr(baseline_app, "run", None)):
    raise SystemExit("Baseline run_alphafold.py does not expose the absl app API")
if not callable(getattr(baseline, "main", None)):
    raise SystemExit("Baseline run_alphafold.py does not expose main")

if "af_unmask_spec" in _STOCK_FLAGS:
    _AF_UNMASK_SPEC = _STOCK_FLAGS["af_unmask_spec"]
else:
    _AF_UNMASK_SPEC = _FLAGS_MODULE.DEFINE_string(
        "af_unmask_spec",
        None,
        "Path to an af3.assembly_template_policy/v1 JSON policy. Omit for stock AF3.",
    )

_ORIGINAL_MAIN = baseline.main


def main(argv):
    spec_path = _AF_UNMASK_SPEC.value
    if spec_path:
        policy = assembly_templates.load_policy(spec_path)
        print(
            "AF3 assembly adapter active: "
            f"mode={policy.mode} "
            f"independent_template_copies={policy.independent_template_copies} "
            f"policy_digest={policy.raw['template_digest']} "
            f"policy={spec_path}"
        )
        assembly_templates.install(policy)
    return _ORIGINAL_MAIN(argv)


app = baseline_app
flags = _FLAGS_MODULE


if __name__ == "__main__":
    flags.mark_flags_as_required(["output_dir"])
    app.run(main)
