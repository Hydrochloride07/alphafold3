# AF3 Assembly Template CPU Test Report

## Scope and provenance

- Worktree: `/home/ikarus/hpc/folding/af3-assembly-templates`
- Branch: `exp/af3-assembly-templates`
- Baseline: `8fc14fc2d3032396a8473f19761455b120073f52`
- Stock checkout `/home/ikarus/hpc/folding/alphafold3` remains at the same
  baseline with a clean status. `run_alphafold.py` is byte-identical between
  checkouts. `AF_unmasked` commit `0bab9d1` exists and is the Docker merge
  commit; that repository is also clean and was not modified.
- No Server, cluster, remote, viral, screening, design, or GPU work was run.

## Tests

Lightweight tests (genuine installed Python packages, no native stand-ins):

```bash
/home/ikarus/hpc/folding/alphafold3/.venv/bin/python - <<'PY'
import alphafold3.model as model
model.__path__.insert(0, '/home/ikarus/hpc/folding/af3-assembly-templates/src/alphafold3/model')
import pytest
raise SystemExit(pytest.main(['-q', 'src/alphafold3/model/assembly_templates_test.py']))
PY
```

Result: `3 passed in 1.63s`. Coverage includes identical intra/cross tensors,
per-slot permissions with a no-cross assembly slot, padding masks, empty-cross
policies, invalid geometry, and unassigned-role rejection.

Actual AF3 feature/embedding/CLI fixtures:

```bash
AF3_CPP_EXTENSION=/home/ikarus/hpc/folding/alphafold3/.venv/lib/python3.12/site-packages/alphafold3/cpp.cpython-312-x86_64-linux-gnu.so \
/home/ikarus/hpc/folding/alphafold3/.venv/bin/python \
  scripts/run_af3_assembly_cpu_fixtures.py
```

Result: all synthetic CPU fixtures passed. The fixture output directory is
`/tmp/af3-assembly-cpu-i3r3k4ko`.

- Real `Templates.compute_features`: same-sequence physical copy swap, exact
  duplicate assets produced by planner materialization, stock asym-ID mapping,
  and zero B/padding coordinates.
- Real `SingleTemplateEmbedding`: matched pre-embedding tensor digest
  `sha256:d5bcdf68c302ec379c9cb17a868b04ad36c313bdda691b18e16eb0da81f30b2f`.
- Single-chain perturbation: intra max delta `1.61678e-06`, cross max delta
  `1.77682`; common rigid motion max delta `1.58697e-06` (tolerance `1e-5`).
- Template CLI: byte-identical intra/cross assets and recipe except `mode`;
  receptor-only per-chain mmCIFs exclude B/background and non-required atoms.
  Coordinate read-back max error was `0`; both modes produced template digest
  `sha256:b3cd32af2f215139b3a1a1d6bfdbbbea51b6b2cf4ed6af8448afe3d8c21dfaca`.
- Empty-permission dual-slot policies validate, including the planner's
  `slot1_mask_closed` representation. `mode=off` leaves the real feature and
  embedding methods untouched.

## Historical synthetic-harness limitation

The actual-AF3 fixture script is explicitly isolated from the production
launcher. It loads the genuine installed `.so` plus Python stand-ins only for
`indexing`, object/array `membership.isin`, selected-mask array conversion, and
`map_residue_keys`. These stand-ins are confined to
`scripts/af3_assembly_cpu_harness/`; there is no global `sitecustomize` or
production native substitution.

The installed `.so` and the stock-overlay `.so` resolve to the same file
(SHA-256 `d0fd9aa004f88340c173c2732d7e00d7704a771243c598fd4e486a571c66db14`)
and lack the source-required bindings above. Consequently the genuine launcher
smoke command currently fails during stock import, before adapter loading:

```text
ImportError: cannot import name 'indexing' from 'alphafold3.cpp'
```

An isolated offline wheel build was attempted in `/tmp`; CMake unexpectedly
tried to fetch pybind11 and failed with `Could not resolve host: github.com`.
No dependency was downloaded. No further build/network attempts were made.

These particular CPU fixtures used the disclosed stand-ins and were not, by
themselves, genuine-native disabled-path or GPU evidence. The offline native
validation below supersedes the import and real-CDK4 preparation limitations;
it does not retrofit the stand-in run into genuine-native evidence.

## Genuine native offline validation

An exact-baseline source tree and all eight pinned dependency archives were
built fully disconnected in
`/tmp/af3-assembly-native-8fc14fc-offline-zKMR7n`. The clean configure log is
`configure-python312-clean.log`; both pybind11 and AF3 selected CPython
`3.12.14`, the CPython 3.12 headers, and the matching NumPy headers. The cache
and log contain no Python 3.13 or `/usr/bin/python3` selection. Build and
install completed with `FETCHCONTENT_FULLY_DISCONNECTED=ON` and no additional
downloads. The extension SHA-256 is
`40973a92d4c0151e8ae5fc5366cd85270d10aeb7ae975eeebb8ca6679394c0a0`.

The isolated runtime is
`/tmp/af3-assembly-native-8fc14fc-runtime.58sZQkw4`. It contains exact baseline
Python source, the new native `.so`, additive assembly modules, and links to
the stock CCD resources. Tests used `python -S` with an explicit `PYTHONPATH`,
which avoids the host editable-install finder without a `sitecustomize`, a
global startup hook, or Python native stand-ins. Native import and functional
ABI smoke passed for `indexing`, object-array `membership.isin`, and
`mmcif_utils.map_residue_keys`:

```bash
LIBCIFPP_DATA_DIR=/home/ikarus/hpc/folding/alphafold3/.venv/lib/python3.12/site-packages/share/libcifpp \
PYTHONPATH=/tmp/af3-assembly-native-8fc14fc-runtime.58sZQkw4/src:/tmp/af3-assembly-native-8fc14fc-runtime.58sZQkw4/mod:/home/ikarus/hpc/folding/alphafold3/.venv/lib/python3.12/site-packages \
/home/ikarus/hpc/folding/alphafold3/.venv/bin/python -S \
  /tmp/af3-assembly-native-8fc14fc-runtime.58sZQkw4/native_runtime_smoke.py
```

Result: CPython `3.12.14`, extension suffix
`.cpython-312-x86_64-linux-gnu.so`, all module origins under the isolated
runtime, no editable finder or `sitecustomize`, and all native checks passed.
The scoped unit tests also passed under this genuine runtime: `3 passed in
1.88s` (`/tmp/af3-native-cdk4-genuine.Uv5negpd/native_unit_tests.log`).

Real CDK4/Cyclin D1 preparation used frozen native-plan task
`49f6881f3a52a9d022649678` and the non-viral 6P8E experimental assembly. The
exact query and source-task record are in
`/tmp/af3-native-cdk4-genuine.Uv5negpd`. The genuine preparation command is
reproducible with the same environment and:

```bash
/home/ikarus/hpc/folding/alphafold3/.venv/bin/python -S \
  /tmp/af3-assembly-native-8fc14fc-runtime.58sZQkw4/scripts/prepare_af3_assembly_templates.py \
  --assembly-cif /home/ikarus/hpc/folding/data/af3_assembly_templates/reference/cdk4_cyclin_d1_6p8e_a1/experimental.cif \
  --input-json /tmp/af3-native-cdk4-genuine.Uv5negpd/template_query.json \
  --parent-assembly-id content-native-49f6881f3a52a9d022649678 \
  --fixed-chain A --chain-map A=A --fixed-chain B --chain-map B=B \
  --allowed-cross A,B --mode cross \
  --output-dir /tmp/af3-native-cdk4-genuine.Uv5negpd/template \
  --policy-out /tmp/af3-native-cdk4-genuine.Uv5negpd/template/policy.json
```

Result: passed. Receptor A produced 1,232 atoms with 249 mappings and backbone
coverage `0.9919678714859438`; receptor B produced 1,284 atoms with 302
mappings and backbone coverage `0.8609271523178808`. Both aligned fractions
were `1.0`; CLI and independent native read-back coordinate maximum absolute
errors were both `0`. Only `N/CA/C/O/CB` atom rows and the expected stock 18
`_atom_site` columns remained. Variable chain C and source background chains
were absent from both receptor assets. The combined template digest is
`sha256:bbdcacf20085e1a401912c77f4684dd2f020fabd74fb517307099251a2aeb170`.
The independent audit is `verification.json`; receptor asset SHA-256 values
are `09316e1636261182d4372247e4af9bb7ccbd9816d6a406b104a5727bc857fb2a`
(A) and `eccd6ca9e9d9a216dbf13cf0bf463e0ea37c4e52ebe09fc56bf370f5c4f12989`
(B).

The first real launcher smoke exposed an adapter integration error: pinned stock
AF3 provides `flags.FLAGS` through `baseline.flags`, not as `baseline.FLAGS`.
The adapter now resolves the stock flags module/registry compatibly and keeps the
`DEFINE_string` flag object for parsed lookup in `main`; it also accepts stock
snapshots that export `baseline.FLAGS`. The offline adapter regression exercises
both APIs and verifies that `main` calls the overlay `install` hook. Stock and
adapter launcher help then both completed their native imports in `--mode off`,
emitted dispatch records, and produced byte-identical help output; Abseil
returned its expected help status `1`. A separate genuine-native adapter smoke
passed flag/app/main contract checks and confirmed `mode=off` leaves the real
`Templates.compute_features` and `TemplateEmbedding.__call__` methods unchanged
on JAX/JAXLIB `0.10.2` CPU. Evidence is in
`native_adapter_disabled_smoke.json`, `launcher_*_dispatch.json`, and
`launcher_*help*.log` under the CDK4 artifact directory.

No model inference was run. The remaining acceptance gate is the runbook's
real-GPU no/intra/cross comparison with sealed weights, databases, backend and
outputs, including the stock no-template numerical regression. Import, CLI
preparation, and method-identity smoke are not substitutes for that GPU gate.

## Cluster wrapper offline regression

Command:

```bash
cd /home/ikarus/hpc/folding/af3-assembly-templates
python3 -B scripts/test_af3_assembly_cluster_adapter.py -v
python3 -B scripts/test_af3_assembly_cluster_job.py -v
python3 -B scripts/test_af3_assembly_cluster_registration.py -v
```

Result:

```text
adapter:      2 tests, OK
cluster job: 20 tests, OK
registration: 5 tests, OK
```

Coverage includes:

- all eight typed actions with a fake launcher;
- strict separation of one-sample/one-recycle/two-forward empty-MSA smoke from
  five-sample/ten-recycle/eleven-forward science;
- absence of a database blocking pipeline and 10-recycle science while allowing
  explicitly labeled empty-MSA inference smoke;
- validated precomputed AF3 JSON/A3M assets allowing inference without
  HMMER/database and without relaxing path/hash checks;
- missing precomputed assets returning `resource_blocked` rather than reducing
  the scientific condition;
- native cpp ABI rejection when a required binding is absent;
- undeclared extra-file rejection, generated-runtime hash mismatch, missing
  generated manifest, and stock/generated path-collision rejection;
- catalog dry-run/apply/idempotency, expected-count protection, manifest hash
  verification, and deterministic eight-file isolated builds with a provisioned
  four-file generated runtime (three generated files plus the pinned output
  terms resource);
- cluster adapter support for both pinned `baseline.flags.FLAGS` and an exported
  `baseline.FLAGS`, including the flag lookup and overlay `install` call in
  `main`.

The final post-refresh build check produced the same archive SHA-256 from two
independent targets:

```text
build14 53a5c864a9c56a85fe2a34f5e90affa0e7cfbc09fb5839c858ea45524c074d72
build15 53a5c864a9c56a85fe2a34f5e90affa0e7cfbc09fb5839c858ea45524c074d72
```

The staging helper copied all eight manifest files to
`/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14.staging`; each copied byte
count and SHA-256 matched the deployment manifest, and no extra files were
present beyond `bundle_manifest.json`.  The generated-runtime manifest is
separate from the 365-file tracked-stock manifest; its four paths are disjoint
from tracked stock.

All scientific `stock`/`intra`/`cross` actions remain 1 seed, 5 samples, 10
recycles, and 11 trunk forwards.  The `smoke_*` actions remain 1 sample, 1
recycle, and 2 trunk forwards; no test or wrapper path converts a scientific
action into a smoke run.

The historical local `alphafold3` cpp extension was also probed directly and
lacks the `indexing` submodule.  It is not the Kimi-built generated artifact and
is not used.  Main reported remote glibc 2.39 and GLIBCXX_3.4.32, satisfying the
Kimi artifact's local requirement floor, but that is not ABI acceptance; the
exact-overlay import/ABI probe remains a hard registration gate.
