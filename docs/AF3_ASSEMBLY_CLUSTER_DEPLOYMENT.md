# AF3 assembly-template isolated cluster deployment

Status: offline artifacts prepared.  No network, SSH, MCP remote call, deletion,
registration, submission, AlphaFold Server Browser action, or MSA import was
performed while preparing this deployment.  Local intake of AlphaFold Server
downloads is owned by Plan GLM; this overlay only consumes its output after main
validates the assets.

The confirmed-absent old `.local/flash-pairformer/grid-autotune-pdb-8fc14fc`
checkout is not a source or runtime assumption.  The deployment instead carries
its own stock checkout generated locally by `git archive 8fc14fc`, an explicit
eight-file overlay whitelist, and a separate generated-runtime manifest.

Do not substitute any `.local/flash-pairformer/grid-autotune-pdb-*` snapshot.
The launcher and baseline are taken only from the packaged `8fc14fc` stock tree
whose hashes are recorded in `deployment/stock-files.json`.

## Pinned package

- Stock commit: `8fc14fc2d3032396a8473f19761455b120073f52`
- Stock tree object: `ce0fb128a6b6822dc98c06abe60b17609324fd76`
- Stock files: `365`, `56,266,676` bytes
- Stock manifest SHA-256: `<reported by the final build>`
- Stock tree SHA-256: `a37cfafae56495d2dc066d30b42c1c8393fd4e539ea0fda1c85b9fa6ead13283`
- Outer archive SHA-256: `<reported by the final build>`
- Overlay artifact-set SHA-256: `f38e38bb480189f3019fa42d4f30c30e85b595eff798ad3846bec339ed87c7ff`
- Reviewed runtime source: `af3-assembly-templates/cluster/runtime-reviewed/assembly_templates.f194fd984db88284.py`
- Reviewed runtime SHA-256: `f194fd984db88284d6183170df0f41f5aa8c2939f815c74fca1a3ac1a411eee7`

The archive is byte-reproducible.  The final generated-runtime builds must
produce identical bytes from two independent targets.  The reviewed runtime
snapshot is pinned under `cluster/runtime-reviewed/` so a concurrent worktree
edit cannot silently replace the packaged runtime.

Local review artifacts:

- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14.tar.gz`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14.json`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14/deployment/deployment-manifest.json`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14/deployment/stock-files.json`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14/deployment/generated-runtime-files.json`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14.staging`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14.staging.json`
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build15` (reproducibility check)
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build15.tar.gz` (same archive SHA-256)
- `/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build15.json`

`build1` through `build13` are superseded evidence only.  In particular, the
old builds lack the generated-runtime manifest and profile v5 full-MSA contract.
Do not upload them.  Use `build14` or a fresh deterministic build with the
command below.

## Upload and staging strategy

The builder output is one self-contained directory and one canonical archive.
Recommended handoff for the `cluster_scp`-owned path:

1. Build or extract the verified package only under a new local directory.
   Do not use an existing `alphafold3/.cluster-mcp/af3-assembly-pilot-8fc14fc-v1`
   directory unless its eight overlay hashes, 365-file stock manifest, and
   four-entry generated-runtime manifest exactly match the final report.
2. Upload the verified package once with `cluster_scp` and `overwrite=false`
   to the new remote isolated path.  The local and remote MCP roots both use
   `~/.cluster-mcp` under the AlphaFold 3 project, so one recursive upload
   covers stock, overlay, and generated runtime.
3. Verify the remote tree and per-file hashes only through documented MCP
   `cluster_ssh` reads; do not create or mutate unrelated project paths.
4. If an archive-only transfer is preferred, upload the `.tar.gz` as a new file
   under `.cluster-mcp/`, then extract it with an explicit command into a new
   isolated directory.  Do not extract over `stock/` or any baseline path.

The build report is written to
`/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14.json`; it records the
archive hash, the eight overlay hashes, the 365-file stock manifest/tree hashes,
and the four generated-runtime/resource hashes.  The independent staging report is
written to
`/tmp/af3-assembly-cluster-deploy-8fc14fc-v1-build14.staging.json`; it records
the eight staged overlay files under the new staging directory.  Both reports
are evidence only and are not uploaded.

## Isolated layout

```text
.cluster-mcp/af3-assembly-pilot-8fc14fc-v1/
  scripts/run_af3_assembly_cluster_job.py
  scripts/af3_assembly_generated_runtime.py
  scripts/run_af3_assembly_cluster_adapter.py
  scripts/register_af3_assembly_template.py
  runtime/assembly_templates.py
  runtime/assembly_template_masks.py
  registry/af3-assembly-pilot-8fc14fc-v1.template.fragment.json
  profile.json
  stock/                              # git archive 8fc14fc only
  deployment/stock-files.json         # generated 365-file manifest
  deployment/generated-runtime-files.json  # three generated + one stock resource
  deployment/deployment-manifest.json
```

No caches, `.git`, `.venv`, `__pycache__`, credentials, private keys, or Server
artifacts are copied by the builder.  The overlay whitelist is the eight files
recorded in `cluster/af3-assembly-pilot-8fc14fc-v1.deploy-manifest.json`.

### Generated runtime overlay

A fresh `git archive` contains no compiled cpp extension or generated converter
resources.  The package therefore separates tracked stock from generated runtime
instead of weakening either check:

- `deployment/stock-files.json` declares exactly the `365` tracked
  `8fc14fc` files.  Every path, byte count, SHA-256, and the stock tree digest is
  checked unchanged.
- `deployment/generated-runtime-files.json` declares exactly four disjoint
  runtime/resource paths:
  - `src/alphafold3/cpp.cpython-312-x86_64-linux-gnu.so`
  - `src/alphafold3/constants/converters/ccd.msgpack`
  - `src/alphafold3/constants/converters/chemical_component_sets.msgpack`
  - `src/alphafold3/OUTPUT_TERMS_OF_USE.md`
- The last path is not an external generated input.  It is a faithful copy of
  the tracked stock root `OUTPUT_TERMS_OF_USE.md`, staged automatically with the
  provisioned runtime because `write_outputs` reads the file beside
  `alphafold3.cpp`.  The runtime row's byte count and SHA-256 must equal the
  pinned root-file row in `deployment/stock-files.json`.
- The generated manifest records a role, target path, byte count, SHA-256, and
  non-secret local origin for each entry.  Its own digest and artifact-set
  digest are pinned in `profile.json`.
- `--check-profile` polls the stock tree for every observed file.  Any file that
  is neither one of the 365 tracked paths nor one of the four exact runtime
  paths fails closed.  A missing, wrong-hash, wrong-role, colliding, non-ELF-cpp
  runtime file, or output-terms copy that differs from the pinned stock root
  file also fails closed.

The generated `.so` is not accepted merely because it is ELF.  Main's reported
remote glibc `2.39`, x86-64, and `GLIBCXX_3.4.32` satisfy the local extension's
floor (`GLIBC_2.38`), but exact-overlay import and ABI probes remain mandatory
before registration.  CPU stand-ins are never accepted as the native module.

## Provisional profile versus real environment

`profile.json` in a fresh package is deliberately provisional.  The builder
fills the immutable stock commit, manifest hash, tree hash, launcher digest, and
baseline digest from the packaged stock checkout, but leaves these
environment-dependent paths unresolved:

- `source_root`
- `af3_python`
- `baseline`
- `package_root`
- `model_dir`
- `data_root`

`db_dir` is intentionally absent in the example.  It is required for the
`pipeline` action and for database-backed inference, but not for an explicitly
enabled empty-MSA smoke or for a future scientifically approved run whose
pre-input AF3 JSON/A3M MSA assets have already been validated.  `msa_source`
selects the latter contract and defaults to `none`.

The generated launcher digest is
`8a56a46e9d51ebc45ae651d2165787508555ee9148dee68ccd411968ae2fae58` and the
baseline digest is
`e429c22a1d1f36306c644238c5dd0058b4d9b4d847da158a0a3d583917baa26a`.  These
must remain derived from the packaged stock tree; do not substitute a digest
from an unrelated historical release.

The profile example uses `/ABSOLUTE/PATH/...` placeholders.  Running the entry
against those placeholders fails closed, as required:

```text
{"error_type": "ProfileError", "reason": "source_root does not resolve: /ABSOLUTE/PATH/TO/.cluster-mcp/af3-assembly-pilot-8fc14fc-v1/stock", "schema": "af3.assembly_cluster_check/v5", "status": "invalid"}
```

Do not describe those paths as real until main resolves and probes them.

## MSA source contract

The cluster wrapper distinguishes three inference MSA states and never silently
converts one into another:

- `empty_custom_msa` smoke.  Only `smoke_stock`, `smoke_intra`, and
  `smoke_cross` may use this.  Every protein chain must have intentionally empty
  `unpairedMsa`, `pairedMsa`, `unpairedMsaPath`, and `pairedMsaPath`.  This is a
  one-sample, one-recycle runtime check, is labeled
  `"prepared_data": {"synthetic_smoke": true}`, and is never a scientific
  condition.
- `precomputed_af3_full_msa` inference.  The profile sets
  `"msa_source": "precomputed_af3_full_msa"` for the main-provided AlphaFold
  Server exports.  Every protein chain must have both a non-empty unpaired A3M
  and a non-empty paired A3M in the prepared AF3 JSON, inline or as a path
  contained by `data_root`.  Each A3M is hash-recorded in the run summary.
  Inference runs with `--run_data_pipeline=false --run_inference=true`, omits
  `--db_dir`, and never invokes HMMER.  This mode requires a distinct
  `smoke_prepared_data` input for empty-MSA smoke.  It makes no claim that main
  has imported or biologically validated an export; those are main-owned gates.
- `precomputed_af3_assets` inference.  The profile sets
  `"msa_source": "precomputed_af3_assets"`, `db_dir` may be omitted, and the
  prepared AF3 JSON must contain a non-empty unpaired MSA for every protein
  chain, either inline or as an A3M path contained by `data_root`.  Every A3M
  file must be a non-empty regular file no larger than 64 MiB and is
  hash-recorded in the run summary.  Paired MSA may be empty.
- Database-backed pipeline or inference.  `db_dir` must be a verified directory.
  This remains the only route for `pipeline` and for a scientific action without
  precomputed MSA assets.

The AlphaFold Server Browser download and A3M/AF3 JSON intake are main/Plan GLM
work, not this worker's action.  No Server import is claimed here.  The
`stock`, `intra`, and `cross` resource gates stay blocked until the exact
precomputed assets are present and the complete 300-second ten-recycle timing is
measured.

Stable handoff shape for precomputed inference (paths relative to the prepared
AF3 JSON; all files must remain under `data_root`):

```json
{
  "msa_source": "precomputed_af3_full_msa",
  "prepared_data": "prepared/prepared_data.json"
}
```

```json
{
  "sequences": [
    {"protein": {
      "id": "A",
      "sequence": "MAIN_VALIDATED_QUERY_SEQUENCE",
      "unpairedMsaPath": "msas/A.unpaired.a3m",
      "pairedMsaPath": ""
    }}
  ]
}
```

The actual sequence and A3M content are supplied by main/Plan GLM; this worker
does not import, synthesize, or validate biological content beyond the structural
and path checks above.

### Conditional historical Python candidate

Main reported a historical runtime at
`/home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/.venv/bin/python`
with Python 3.12.14, JAX/JAXLIB 0.10.2, and a genuine native `alphafold3.cpp`
extension in that same release.  This is a conditional candidate, not a proven
baseline for this deployment:

- The exact `8fc14fc` source tree is not deployed remotely, so the historical installation cannot substitute for the isolated stock checkout.
- Main verified
  `/home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/model/af3.bin`
  as a `1,146,811,260`-byte regular file.  The model-directory symlink target,
  `versions.json`, and model identity still need read-only confirmation.
- Main found no standard MSA database or HMMER executable in the project or
  expected shared paths.  Pipeline and database-backed scientific gates remain
  blocked.  This does not block a separately labeled empty-MSA smoke, nor a
  future scientific run with validated precomputed AF3 JSON/A3M assets.
- Importing the historical package is insufficient.  The interpreter may be
  used only if the exact isolated stock overlay imports both `alphafold3` and
  `alphafold3.cpp` from the deployment's own `stock/src/alphafold3` package and
  the cpp ABI probe succeeds.
- Do not copy a historical cpp binary into the stock tree without a separate
  hash-pinned native-extension overlay review.  Such a change would invalidate
  the stock manifest and is outside this package.

Read-only probes for main:

```text
cluster_ssh({
  "command": "test -x /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/.venv/bin/python; readlink -f /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/.venv/bin/python; /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/.venv/bin/python -B -c 'import pathlib,sys,jax,jaxlib,alphafold3,alphafold3.cpp; print(sys.executable); print(sys.version.split()[0]); print(jax.__version__); print(jaxlib.__version__); print(pathlib.Path(alphafold3.__file__).resolve()); print(pathlib.Path(alphafold3.cpp.__file__).resolve())'; sha256sum /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/.venv/lib/python3.12/site-packages/alphafold3/cpp*.so",
  "timeout_sec": 60
})
```

The reported package and cpp paths must be in the same
`release-32946d9-v1` installation.  Record the .so digest, but do not treat that
probe as exact-overlay ABI validation.

After the isolated package is staged, the exact-overlay probe is:

```text
cluster_ssh({
  "command": "EXACT_AF3_PYTHON -B -c 'import pathlib,sys; sys.path.insert(0, "<REMOTE_PROJECT>/.cluster-mcp/af3-assembly-pilot-8fc14fc-v1/stock/src"); import alphafold3,alphafold3.cpp; print(pathlib.Path(alphafold3.__file__).resolve()); print(pathlib.Path(alphafold3.cpp.__file__).resolve())'",
  "timeout_sec": 60
})
```

Both printed paths must resolve inside
`<REMOTE_PROJECT>/.cluster-mcp/af3-assembly-pilot-8fc14fc-v1/stock/src/alphafold3`.
The normal `--check-profile` runtime probe is authoritative and additionally
requires every `8fc14fc` cpp submodule and representative ABI operations to
load and execute (`indexing.nonzero_indices`, integer `membership.isin`, and
object-string `string_array.isin`).  If `import alphafold3.cpp` fails, the ABI
probe fails, or either path resolves to the historical release, leave
`af3_python` unresolved and do not register.

## Main-owned read-only preflight

All commands below are proposed `cluster_ssh` operations.  Main handles the
actual network and remote calls.

### 1. Project root and catalog

Main's saved inventory is `/tmp/af3-assembly-cluster-template-inventory.json`.
Offline review found exactly `553` unique template names and no AF3
assembly-template launcher.  Treat the live `cluster_templates()` result as
authoritative immediately before registration; the saved inventory is evidence,
not a substitute for that check.

```text
cluster_ssh({
  "command": "pwd; test -f .cluster-mcp/config.json; test -f tools/slurm_mcp/templates.json; test ! -e .cluster-mcp/af3-assembly-pilot-8fc14fc-v1; python3.12 -B -c 'import json; d=json.load(open(\"tools/slurm_mcp/templates.json\")); print(\"count\",len(d)); print(\"target_absent\",\"af3-assembly-pilot-8fc14fc-v1\" not in d)'",
  "timeout_sec": 30
})
```

Expected before registration: count `553`, target absent.  Do not `cat` the MCP
config and do not emit its GPU UUID.

### 2. Existing Python candidates

```text
cluster_ssh({
  "command": "command -v python3.12; find .local .venv venv miniforge3 anaconda3 /home/hcl26/alphafold3/.local -maxdepth 6 -type f -path '*/bin/python*' -perm -u+x -print 2>/dev/null",
  "timeout_sec": 30
})
```

This only enumerates candidates.  It does not assume that the MCP project has a
`.venv` and does not assume that an AF3 environment exists.

### 3. GPU identity and free memory

```text
cluster_ssh({
  "command": "nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits",
  "timeout_sec": 30
})
```

### 4. Existing models and databases

Verify the exact historical weight and model declaration without reading any
credential or MCP config:

```text
cluster_ssh({
  "command": "test -f /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/model/af3.bin; stat -c '%s %n' /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/model/af3.bin; readlink -f /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/model; test -f /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/model/versions.json && sed -n '1,80p' /home/hcl26/alphafold3/.local/demo-ablation/release-32946d9-v1/model/versions.json",
  "timeout_sec": 30
})
```

Expected weight size is `1146811260` bytes.  Do not silently use a different
weight.  The `versions.json` output is model metadata, not a credential.

```text
cluster_ssh({
  "command": "find .local /home/hcl26/alphafold3/.local -maxdepth 7 -type f \\( -name 'af3.bin' -o -name 'af3.bin.zst' -o -name 'versions.json' \\) -print",
  "timeout_sec": 30
})
```

```text
cluster_ssh({
  "command": "for tool in hmmbuild hmmscan jackhmmer nhmmer; do command -v \"$tool\" || echo \"missing:$tool\"; done; find . /home/hcl26/alphafold3/.local -maxdepth 4 -type d \\( -name database -o -name databases -o -name public_databases \\) -print 2>/dev/null",
  "timeout_sec": 30
})
```

The expected current result is no standard MSA database/HMMER.  That blocks
`pipeline` and database-backed scientific inference, but not an explicitly
labeled empty-MSA smoke or a future run with validated precomputed full
unpaired/paired A3M assets.  Main handles Server exports and local intake.

```text
cluster_ssh({
  "command": "find .local /home/hcl26/alphafold3/.local -maxdepth 6 -type d \\( -name model -o -name models -o -name database -o -name databases -o -name public_databases \\) -print",
  "timeout_sec": 30
})
```

### 5. Exact Python/package probe

After main chooses an exact executable from the candidate list, substitute it
for `EXACT_AF3_PYTHON`:

```text
cluster_ssh({
  "command": "EXACT_AF3_PYTHON -B -c 'import pathlib,sys,alphafold3; print(sys.executable); print(sys.version.split()[0]); print(pathlib.Path(alphafold3.__file__).resolve())'",
  "timeout_sec": 60
})
```

The package path must be the isolated deployment package:

```text
<REMOTE_PROJECT>/.cluster-mcp/af3-assembly-pilot-8fc14fc-v1/stock/src/alphafold3/__init__.py
```

This probe must also print the native module:

```text
cluster_ssh({
  "command": "EXACT_AF3_PYTHON -B -c 'import pathlib,sys,alphafold3,alphafold3.cpp; print(sys.executable); print(sys.version.split()[0]); print(pathlib.Path(alphafold3.__file__).resolve()); print(pathlib.Path(alphafold3.cpp.__file__).resolve())'",
  "timeout_sec": 60
})
```

Both package and cpp paths must resolve inside the isolated deployment package.
If the probe imports another AlphaFold 3 tree, or cpp resolves to a historical
installation, do not reuse that interpreter for this experiment.

```text
cluster_ssh({
  "command": "EXACT_AF3_PYTHON -B -c 'import jax; print(jax.__version__); print(jax.devices(\"gpu\"))'",
  "timeout_sec": 60
})
```

Require one visible GPU.  Record the exact executable, JAX version, device list,
model directory, database directory, `versions.json`, and frozen data root in
the preflight record.

## Build the isolated package locally

Run from the workspace root.  The destination must not already exist.

```text
python3 -B af3-assembly-templates/scripts/build_af3_assembly_cluster_deployment.py \
  --target alphafold3/.cluster-mcp/af3-assembly-pilot-8fc14fc-v1 \
  --archive /tmp/af3-assembly-cluster-deploy-8fc14fc-v1-main.tar.gz \
  --generated-cpp-so /tmp/af3-assembly-native-8fc14fc-offline-zKMR7n/install/alphafold3/cpp.cpython-312-x86_64-linux-gnu.so \
  --generated-ccd-msgpack /home/ikarus/hpc/folding/alphafold3/src/alphafold3/constants/converters/ccd.msgpack \
  --generated-chemical-component-sets-msgpack /home/ikarus/hpc/folding/alphafold3/src/alphafold3/constants/converters/chemical_component_sets.msgpack
```

The builder runs only local `git archive`, copies only the overlay whitelist,
computes the stock manifest and tree digest, fills the launcher and baseline
digests from that stock tree, and writes the provisional profile.  It copies
the three generated runtime inputs into disjoint stock paths, adds a faithful
package copy of the pinned root `OUTPUT_TERMS_OF_USE.md`, hashes every entry,
and writes `deployment/generated-runtime-files.json`.  It verifies the overlay
artifact-set digest and refuses stale or symlinked overlay sources.  It never
deletes or overwrites a path.  A package built without all three generated
inputs is marked `unprovisioned` and is not runnable.

If the target exists, stop and inspect it.  Do not overwrite it with `scp`.

## Complete the profile before upload

Set these values in the local staged `profile.json`.  Keep the generated stock
hashes unchanged:

- `source_root` = `<REMOTE_PROJECT>/.cluster-mcp/af3-assembly-pilot-8fc14fc-v1/stock`
- `baseline` = `<source_root>/run_alphafold.py`
- `package_root` = `<source_root>/src/alphafold3`
- `af3_python` = the exact executable proven by the read-only probe
- `model_dir` = the exact proven model directory
- `data_root` = the exact frozen pilot data root staged by main

Optional environmental fields:

- `db_dir` = the exact proven database directory, required for `pipeline` and
  database-backed inference.  It is not required for empty-MSA smoke.
- `msa_source` = `precomputed_af3_full_msa` only after main has staged and
  locally validated per-input AF3 JSON/A3M assets under `data_root`, including
  the paired A3M for every protein chain.  Keep it `none` by default.  With
  precomputed assets, `db_dir` may be omitted for inference.
- `libcifpp_data_dir` = a relative directory under `data_root` containing a
  real `components.cif`.  Omit the field, or set it to `null`, when the runtime
  intentionally inherits an already verified `LIBCIFPP_DATA_DIR`.  The
  experimental wrapper reflects the resolved directory as
  `LIBCIFPP_DATA_DIR` in both the runtime probe and the actual launcher
  subprocess; a configured profile value overrides an inherited environment
  value.

The generated `source_manifest_sha256`, `source_tree_sha256`,
`baseline_sha256`, and `launcher_sha256` must not be edited.  They must come
from the generated stock tree, not from an unrelated snapshot.  The
historical `release-32946d9-v1` Python may be entered as `af3_python` only
after the exact-overlay cpp/ABI probe above succeeds.

All eight resource gates remain blocked by default.  In particular,
`stock`, `intra`, and `cross` are five-sample, ten-recycle, eleven-forward
scientific conditions and must not be approved or quietly reduced to a smoke
configuration.  They remain blocked until validated precomputed MSA assets are
present and a measured full-condition timing fits the 300-second cap.
`smoke_*` actions are one-sample, one-recycle, two-forward empty-MSA runtime
checks and are never scientific conditions.

Main may approve one named `smoke_*` gate only after `--check-profile` and an
explicit bounded 300-second authorization.  Main must not approve a scientific
gate without measured evidence that the complete ten-recycle condition fits 300
seconds and without verifying all precomputed-input hashes.

## libcifpp resource binding

A freshly compiled `8fc14fc` cpp extension performs the libcifpp data lookup at
`import alphafold3.cpp`.  Import therefore fails before any inference flag is
parsed unless `LIBCIFPP_DATA_DIR` names a directory containing the real
`components.cif`.  The Python environment's `site-packages/share/libcifpp`
path is not guaranteed to exist remotely, so a deployment may provide its own
read-only resource directory under `data_root`.

Example profile fragment:

```json
{
  "data_root": "/frozen/af3-assembly-pilot-cdk4",
  "libcifpp_data_dir": "resources/libcifpp"
}
```

The wrapper requires all of the following before launching anything:

- the field is a contained relative path whose resolved directory is under
  `data_root`;
- the directory contains a regular, non-symlink `components.cif`;
- the file is non-empty and its first MiB contains `_chem_comp.id`;
- the resolved `components.cif` SHA-256 and byte count are recorded.

The same `_runtime_environment` result is used by `--check-profile` and by the
launcher subprocess.  The check result and `run_summary.json` record the
binding as:

```json
{
  "libcifpp": {
    "field": "libcifpp_data_dir",
    "env_name": "LIBCIFPP_DATA_DIR",
    "data_dir": "/frozen/af3-assembly-pilot-cdk4/resources/libcifpp",
    "components_cif": "/frozen/af3-assembly-pilot-cdk4/resources/libcifpp/components.cif",
    "bytes": 520363053,
    "sha256": "..."
  }
}
```

The runtime probe also reports `libcifpp_data_dir`,
`libcifpp_components_exists`, and the observed `sys.meta_path`.  A configured
binding is accepted only when the probe reports the exact resolved data
directory and confirms the components file exists.  The probe performs the real
`import alphafold3.cpp`, so a path name alone is not evidence that libcifpp
accepted the file.

Recommended read-only verification before approval:

```text
LIBCIFPP_DATA_DIR=<data_root>/resources/libcifpp   <exact-af3-python> -B -c 'import pathlib, alphafold3.cpp; print(pathlib.Path(alphafold3.cpp.__file__).resolve())'
```

If `components.cif` is absent, import fails with
`Could not find the libcifpp components.cif file`.  Do not create a fake or
truncated file to satisfy the import; stage the genuine resource under
`data_root` and record its digest.

## Stock-runtime editable import shadowing

A scikit-build editable install installs a `ScikitBuildRedirectingFinder` into
`sys.meta_path` from its `.pth` file at interpreter startup.  That finder runs
before `PathFinder`, so `PYTHONPATH=<deployment>/stock/src` alone does not
guarantee that `alphafold3` comes from the deployment.  Setting
`SKBUILD_EDITABLE_SKIP` after startup does not remove the already-installed
finder; it only guards editable rebuild recursion.

The verified narrow workaround is to run the selected interpreter with site
startup disabled and add the environment's site-packages explicitly:

```text
PYTHONPATH=<deployment>/stock/src:<deployment>/stock:<venv-site-packages>   <exact-af3-python> -S -B   -c 'import pathlib, alphafold3, alphafold3.cpp; print(pathlib.Path(alphafold3.__file__).resolve()); print(pathlib.Path(alphafold3.cpp.__file__).resolve())'
```

Both paths must resolve inside `<deployment>/stock/src/alphafold3`.  Determine
`<venv-site-packages>` from the same interpreter with
`python -c 'import sysconfig; print(sysconfig.get_path("purelib"))'`.

By default the wrapper only verifies and reports this condition.  If the probe
package escapes `package_root`, the error includes the observed `sys.meta_path`
and this workaround.  The wrapper does not automatically switch every action to
`-S`, because that can also skip site-specific `.pth` hooks needed by unrelated
native libraries; broad activation requires separate acceptance testing.

## Regenerating a staged package

The local `cluster/af3-assembly-pilot-8fc14fc-v1.deploy-manifest.json` pins the
overlay file hashes, so editing the wrapper or profile example invalidates an
older staged package.  Do not overwrite that package.  Build a new immutable
target and archive from the updated workspace:

```text
python3 -B af3-assembly-templates/scripts/build_af3_assembly_cluster_deployment.py   --target /tmp/af3-assembly-cluster-deploy-8fc14fc-v1-libcifpp   --archive /tmp/af3-assembly-cluster-deploy-8fc14fc-v1-libcifpp.tar.gz   --generated-cpp-so <verified-cpp.so>   --generated-ccd-msgpack <verified-ccd.msgpack>   --generated-chemical-component-sets-msgpack <verified-chemical-component-sets.msgpack>
```

The builder refuses an existing target, re-verifies the overlay artifact-set
digest, and regenerates the stock and generated-runtime manifests from the
packaged stock tree.  Compare the new report with the current deployment
manifest, then re-run `--check-profile` on the new package after main resolves
and stages the real paths.  Upload only to a new remote path with
`overwrite=false`; never extract or copy over the existing staged deployment.

## Upload through MCP

The local package is under the local `alphafold3` MCP root, so it is visible to
`cluster_scp`:

```text
cluster_scp({
  "direction": "upload",
  "local_path": ".cluster-mcp/af3-assembly-pilot-8fc14fc-v1",
  "remote_path": ".cluster-mcp/af3-assembly-pilot-8fc14fc-v1",
  "recursive": true,
  "overwrite": false,
  "timeout_sec": 600
})
```

The remote parent `.cluster-mcp` already exists.  The destination must be new.
If it exists after an uncertain upload, inspect the existing directory and stop;
do not retry with `overwrite=true` and do not change the template name.

The profile contains remote absolute paths.  If main edits it after upload, use
a single explicit file overwrite only for `profile.json` and record the old/new
hash.  Do not upload the whole directory with overwrite.

## Verify the isolated deployment

Run the staged entry with the exact Python selected above:

```text
cluster_ssh({
  "command": "EXACT_AF3_PYTHON -B .cluster-mcp/af3-assembly-pilot-8fc14fc-v1/scripts/run_af3_assembly_cluster_job.py --check-profile",
  "timeout_sec": 120
})
```

This checks the stock manifest and every stock file, the exact launcher and
baseline digests, the generated-runtime manifest and its four exact entries,
including the pinned output-terms resource, package containment, frozen input
and policy schemas, the AF3 import (including
the native module path), and one GPU device.  It does not submit work.  If the
conditional historical Python is used, its `runtime_probe` must report the
deployment's stock package path, not `release-32946d9-v1`.

Accept only `status: valid` with:

- `source_snapshot_id: 8fc14fc`
- `stock.commit: 8fc14fc2d3032396a8473f19761455b120073f52`
- `stock.tree_object: ce0fb128a6b6822dc98c06abe60b17609324fd76`
- `stock.file_count: 365`
- `stock.generated_runtime.file_count: 4` and a provisioned generated manifest
- `time_cap_seconds: 300` in the declared action table
- `actions.smoke_*` marked `runtime_smoke: true`
- `actions.stock/intra/cross` marked `runtime_smoke: false`, samples `5`, recycles `10`

If the profile still contains `ABSOLUTE/PATH`, the check fails before any job.

## Registration

Re-run the catalog read-only check immediately before registration.  Require
`553` templates and absence of `af3-assembly-pilot-8fc14fc-v1`.

Dry run:

```text
cluster_ssh({
  "command": "EXACT_AF3_PYTHON -B .cluster-mcp/af3-assembly-pilot-8fc14fc-v1/scripts/register_af3_assembly_template.py --expected-before 553",
  "timeout_sec": 60
})
```

Require `status: would_register`, `templates_before: 553`,
`templates_after: 554`, and the expected fragment digest.

Apply only after the profile check and explicit integration approval:

```text
cluster_ssh({
  "command": "EXACT_AF3_PYTHON -B .cluster-mcp/af3-assembly-pilot-8fc14fc-v1/scripts/register_af3_assembly_template.py --apply --expected-before 553",
  "timeout_sec": 60
})
```

The helper refuses duplicates, refuses a changed definition under the same
name, writes atomically, and is idempotent.  It does not accept shell input.
Then call `cluster_templates` and confirm the new template and its eight action
choices.

## Submission and tracking

Generate one fresh UUID per intended distinct submission.  Reuse exactly that
UUID after an uncertain response or retry.

Smoke example, only when main has explicitly approved the named smoke gate:

```text
cluster_submit({
  "template": "af3-assembly-pilot-8fc14fc-v1",
  "params": {"action": "smoke_stock"},
  "request_id": "<NEW-UUID>"
})
```

The smoke summary must report `runtime_smoke: true`,
`scientific_condition: false`, `num_recycles: 1`, `trunk_forwards: 2`, and
`prepared_data.msa_source: empty`.

Ten-recycle scientific examples:

```text
cluster_submit({
  "template": "af3-assembly-pilot-8fc14fc-v1",
  "params": {"action": "stock"},
  "request_id": "<NEW-UUID>"
})
```

```text
cluster_submit({
  "template": "af3-assembly-pilot-8fc14fc-v1",
  "params": {"action": "intra"},
  "request_id": "<NEW-UUID>"
})
```

```text
cluster_submit({
  "template": "af3-assembly-pilot-8fc14fc-v1",
  "params": {"action": "cross"},
  "request_id": "<NEW-UUID>"
})
```

If a scientific gate is blocked, submission returns an explicit
`resource_blocked` summary instead of running a reduced condition.  That is the
correct evidence when 300 seconds is insufficient.  Do not change the request
to one recycle, one sample, or a different action.

For `precomputed_af3_full_msa`, the run summary records
`prepared_data.msa_source: precomputed_af3_full_msa` and a per-protein
`prepared_data.msa_assets` map with `kind`, `bytes`, and `sha256`.  A missing,
empty unpaired or paired, oversized, outside-root, or conflicting inline/path
MSA is rejected; the scientific action is returned as `resource_blocked` with
`blocker: full_msa_assets_unavailable`.  No HMMER/database invocation is
attempted in this mode.  The smoke input remains the distinct intentionally
empty-MSA input and is never counted as a scientific run.

Track with:

```text
cluster_status({"run_id": "<SAME-UUID>"})
cluster_logs({"run_id": "<SAME-UUID>", "stream": "stdout", "max_bytes": 8192})
cluster_logs({"run_id": "<SAME-UUID>", "stream": "stderr", "max_bytes": 8192})
cluster_artifacts({"run_id": "<SAME-UUID>", "artifact_id": "summary"})
cluster_artifacts({"run_id": "<SAME-UUID>", "artifact_id": "manifest"})
```

Artifact IDs declared by the template are `summary`, `manifest`, `dispatch`,
`prepared_data`, `policy`, and `predictions`.  `policy` is a real policy for
`intra`/`cross` and a `not_applicable` marker for `pipeline`/`stock`.

## Time and resource contract

- Every registered action has a 300-second cap.
- The entry stops its child at 290 seconds, leaving a 10-second cleanup margin.
- A wall-limit result is `resource_blocked`, blocker `wall_limit`.
- A blocked gate is `resource_blocked`, blocker `resource_gate`, with the gate
  evidence in `run_summary.json`.
- Existing larger template approvals belong to their own workloads and do not
  authorize these actions.
- `smoke_*` results are runtime-only evidence and must never be reused as any
  scientific condition.
- `stock`/`intra`/`cross` are five samples, ten recycles, eleven trunk forwards.

## Prohibitions

- No AlphaFold Server work.
- No viral targets and no new-design work.
- No arbitrary shell input to the template.
- No direct SSH outside the registered MCP tools.
- No reading or emitting credentials.
- No remote baseline or unrelated registry mutation.
- No deployment or submission before the profile and timing gates pass.
- No retry with a new request ID after an uncertain submission.

