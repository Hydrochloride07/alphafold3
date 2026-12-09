#!/usr/bin/env python3
"""Offline regression for cluster adapter compatibility with stock flags APIs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


REPO = Path(__file__).resolve().parents[1]
ADAPTER = REPO / "scripts" / "run_af3_assembly_cluster_adapter.py"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_fixture(root: Path, *, exported_flags: bool) -> tuple[Path, Path, Path]:
    fake = root / "fake"
    _write(fake / "absl" / "__init__.py", "")
    _write(fake / "absl" / "app.py", "def run(main):\n  return main([])\n")
    _write(
        fake / "absl" / "flags.py",
        textwrap.dedent(
            """
            class _Flag:
              def __init__(self, name, default):
                self.name = name
                self.default = default
                self.value = default

            class _FlagValues:
              def __init__(self):
                self._flags = {}

              def __contains__(self, name):
                return name in self._flags

              def __getitem__(self, name):
                return self._flags[name]

            FLAGS = _FlagValues()

            def DEFINE_string(name, default, help_text, **kwargs):
              del help_text, kwargs
              flag = _Flag(name, default)
              FLAGS._flags[name] = flag
              return flag

            def mark_flags_as_required(names):
              del names
            """
        ).lstrip(),
    )
    package = fake / "alphafold3"
    _write(package / "__init__.py", "")
    _write(package / "model" / "__init__.py", "")

    overlay = root / "overlay"
    scripts = overlay / "scripts"
    scripts.mkdir(parents=True)
    adapter = scripts / ADAPTER.name
    adapter.write_bytes(ADAPTER.read_bytes())
    _write(
        overlay / "runtime" / "assembly_template_masks.py",
        "VALUE = 'masks'\n",
    )
    _write(
        overlay / "runtime" / "assembly_templates.py",
        textwrap.dedent(
            """
            INSTALLED = []

            class Policy:
              mode = 'intra'
              independent_template_copies = True
              raw = {'template_digest': 'sha256:' + '0' * 64}

            def load_policy(path):
              return Policy()

            def install(policy):
              INSTALLED.append(policy)
            """
        ).lstrip(),
    )

    stock = root / "stock"
    stock.mkdir()
    baseline = stock / "run_alphafold.py"
    if exported_flags:
        baseline_text = """
            from absl import app
            from absl import flags as _flags
            FLAGS = _flags.FLAGS
            def main(argv):
              return 9
            """
    else:
        baseline_text = """
            from absl import app
            from absl import flags
            def main(argv):
              return 7
            flags.mark_flags_as_required(['output_dir'])
            """
    _write(baseline, textwrap.dedent(baseline_text).lstrip())
    return adapter, baseline, stock


class AdapterCompatibilityTest(unittest.TestCase):
    def _run(self, *, exported_flags: bool) -> dict:
        root = Path(tempfile.mkdtemp(prefix="af3-adapter-compat-test-"))
        print(f"offline test root: {root}")
        adapter, baseline, stock = _make_fixture(root, exported_flags=exported_flags)
        policy = root / "policy.json"
        _write(policy, "{}\n")
        package = stock / "src" / "alphafold3"
        _write(package / "__init__.py", "")
        _write(package / "model" / "__init__.py", "")
        env = {
            **os.environ,
            "PYTHONPATH": str(root / "fake"),
            "AF3_ASSEMBLY_SOURCE_ROOT": str(stock),
            "AF3_ASSEMBLY_BASELINE": str(baseline),
            "AF3_ASSEMBLY_PACKAGE_ROOT": str(package),
        }
        code = textwrap.dedent(
            """
            import importlib.util, json, sys
            from pathlib import Path
            adapter = Path(sys.argv[1])
            policy = sys.argv[2]
            spec = importlib.util.spec_from_file_location('adapter_regression', adapter)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            assert module._AF_UNMASK_SPEC.name == 'af_unmask_spec'
            assert module._AF_UNMASK_SPEC.default is None
            module._AF_UNMASK_SPEC.value = policy
            module._ORIGINAL_MAIN = lambda argv: 23
            result = module.main(['adapter-regression'])
            assert result == 23
            assert len(module.assembly_templates.INSTALLED) == 1
            assert module.assembly_templates.INSTALLED[0].mode == 'intra'
            assert module.flags.__name__ == 'absl.flags'
            assert module.app.__name__ == 'absl.app'
            print(json.dumps({
                'flag': module._AF_UNMASK_SPEC.name,
                'installed': len(module.assembly_templates.INSTALLED),
                'baseline_main': module.baseline.main.__name__,
            }, sort_keys=True))
            """
        ).lstrip()
        checked = subprocess.run(
            [sys.executable, "-B", "-c", code, str(adapter), str(policy)],
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
        self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
        return json.loads(checked.stdout.strip().splitlines()[-1])

    def test_pinned_stock_flags_module_is_supported(self):
        result = self._run(exported_flags=False)
        self.assertEqual(result["flag"], "af_unmask_spec")
        self.assertEqual(result["installed"], 1)
        self.assertEqual(result["baseline_main"], "main")

    def test_exported_baseline_flags_registry_is_supported(self):
        result = self._run(exported_flags=True)
        self.assertEqual(result["flag"], "af_unmask_spec")
        self.assertEqual(result["installed"], 1)
        self.assertEqual(result["baseline_main"], "main")


if __name__ == "__main__":
    unittest.main(verbosity=2)
