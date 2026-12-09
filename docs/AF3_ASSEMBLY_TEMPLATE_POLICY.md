# AF3 Assembly Template Policy

This is the additive contract consumed by
`scripts/run_af3_assembly_adapter.py` through `--af_unmask_spec`.  The JSON is
resolved relative to its containing file and is treated as immutable input.

## Policy object

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `schema` | string | yes | Exactly `af3.assembly_template_policy/v1`. |
| `mode` | string | yes | `off`, `intra`, or `cross`. |
| `independent_template_copies` | boolean | yes | When `true`, equal-sequence receptor chains are featurised from their actual physical template copies and are never coalesced by sequence cache identity. |
| `parent_assembly_id` | string | yes | Stable identifier for the registered fixed-receptor parent assembly. |
| `fixed_chains` | string array | yes | AF3 input-chain IDs that may receive assembly-template geometry. |
| `variable_chains` | string array | yes | B/background AF3 input-chain IDs; they never receive or donate template geometry. |
| `slots` | object array | yes | Ordered template slots.  Every protein input chain used by a slot must have a template. |
| `template_digest` | string | yes | `sha256:<hex>` over canonicalized template assets and mappings. |

## Slot object

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `slot` | integer | yes | Non-negative and unique.  Slot zero normally contains single-chain templates. |
| `source` | string | yes | `single_chain` or `assembly`. |
| `chains` | string array | yes | AF3 input-chain IDs represented by this slot. |
| `templates_by_chain` | object | yes | Maps each `chains` entry to a receptor-only, single-polymer template mmCIF path.  Assembly rows use the same physical per-chain assets as the matched single-chain rows; raw multi-chain/B-containing source files are never passed to stock template featurisation. |
| `chain_map` | object | yes | Maps an AF3 input-chain ID to the polymer chain ID inside the referenced template mmCIF. |
| `query_to_template` | object | yes | Maps an AF3 input-chain ID to a JSON object of 0-based query-token-to-template-residue indices. |
| `allowed_cross_chain_groups` | string-array array | yes | Per-slot permissions.  This must be empty for a `single_chain` slot and may be empty for an explicit no-cross `assembly` slot.  Only ordered two-chain groups of registered fixed receptors in this slot may appear. |
| `geometry_valid` | boolean | yes | Confirms that all listed chains share the declared parent frame and have usable coordinates. |
| `source_digest` | string | yes | `sha256:<hex>` of the physical file content for this slot. |

## Adapter semantics

* `mode: off` never patches template featurisation or template embedding.
* For `intra` and `cross`, the adapter creates the same ordered rows: one row
  for each physical single-chain template, followed by one row for each declared
  assembly slot.  It therefore produces identical template tensor hashes, row
  counts, weights, module names, and template averaging in both modes.
* The only intended model-graph difference between matched `intra` and `cross`
  policies is the per-row slot mask.  `intra` keeps the stock same-chain and
  padding behavior on every row.  `cross` ORs in only the pairs declared in that
  row's own `allowed_cross_chain_groups`.
* Matched `intra` and `cross` conditions reuse the same ordered per-chain
  and assembly-slot row layout,
  input JSON template assets, residue maps, and physical file hashes; an
  explicit no-cross assembly slot has an empty permission list even in `cross`
  mode.  Preparation emits both slots in both modes.  There is no cross-slot
  permission transfer and no token-count heuristic.
* The runtime derives asym IDs from stock `TokenFeatures.compute_features` for
  the actual token chain order.  Every input chain must be assigned exactly one
  fixed or variable role.  Missing or overlapping donor geometry, non-finite
  coordinates, unassigned tokens, or undeclared geometry are rejected.
* The top-level `allowed_cross_chain_groups` is only a summary aggregate of
  slot permissions in policy order; the adapter does not use it as permission.
* Variable chains, ligands, waters, ions, and other background chains are absent
  from prepared donor mmCIF files.  Thus they cannot contribute geometry.
* Padding rows and invalid residues remain masked.  No coordinate is inferred
  for missing atoms or missing residues.
* The adapter records its applied policy digest, slot layout, and physical-copy
  decision in stdout; downstream deduplication should include the file digest.
