#!/usr/bin/env python
"""Prepare receptor-only AF3 assembly templates and a template policy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from alphafold3.constants import atom_types
from alphafold3.constants import mmcif_names
from alphafold3.model import assembly_templates
from alphafold3 import structure


_TEMPLATE_ATOM_NAMES = ("N", "CA", "C", "O", "CB")


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--assembly-cif", required=True, type=Path)
  parser.add_argument("--input-json", type=Path, default=None)
  parser.add_argument("--query-sequence", action="append", default=[])
  parser.add_argument("--parent-assembly-id", required=True)
  parser.add_argument("--fixed-chain", action="append", required=True)
  parser.add_argument("--chain-map", action="append", default=[])
  parser.add_argument("--allowed-cross", action="append", default=[])
  parser.add_argument("--mode", choices=("intra", "cross"), default="cross")
  parser.add_argument("--output-dir", required=True, type=Path)
  parser.add_argument("--policy-out", required=True, type=Path)
  parser.add_argument("--min-aligned-fraction", type=float, default=0.85)
  parser.add_argument(
      "--overwrite",
      action="store_true",
      help="Explicitly permit replacement of files under --output-dir.",
  )
  return parser


def _parse_pairs(values: list[str], option: str) -> list[tuple[str, str]]:
  pairs = []
  for value in values:
    parts = value.split("=")
    if len(parts) != 2 or not parts[0] or not parts[1]:
      raise ValueError(f"Expected {option} INPUT_ID=DONOR_ID, got {value!r}")
    pairs.append((parts[0], parts[1]))
  return pairs


def _parse_cross_groups(values: list[str]) -> list[list[str]]:
  groups = []
  for value in values:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != 2:
      raise ValueError(f"Expected --allowed-cross CHAIN_A,CHAIN_B, got {value!r}")
    groups.append(parts)
  return groups


def _query_sequences(
    input_json: Path | None, overrides: list[str]
) -> tuple[dict[str, str], set[str]]:
  if input_json and overrides:
    raise ValueError("Use either --input-json or --query-sequence, not both.")
  if overrides:
    sequences = _parse_pairs(overrides, "--query-sequence")
    if len(set(chain_id for chain_id, _ in sequences)) != len(sequences):
      raise ValueError("Duplicate AF3 query-chain ID in --query-sequence.")
    return dict(sequences), set(sequences)
  if input_json is None:
    raise ValueError("Provide --input-json or --query-sequence.")
  with input_json.open("r", encoding="utf-8") as handle:
    raw = json.load(handle)
  sequences = {}
  all_chain_ids = set()
  for sequence_entry in raw["sequences"]:
    for sequence_type, chain_value in sequence_entry.items():
      if sequence_type == "ligand":
        chain_values = [chain_value]
      else:
        chain_values = chain_value if isinstance(chain_value, list) else [chain_value]
      for chain_value in chain_values:
        chain_id = chain_value["id"]
        all_chain_ids.add(chain_id)
        if sequence_type == "protein":
          sequences[chain_id] = chain_value["sequence"]
  return sequences, all_chain_ids


def _global_align(query: str, hit: str) -> dict[int, int]:
  """Returns a conservative global-protein alignment (0-based indices)."""
  rows = len(query) + 1
  columns = len(hit) + 1
  score = [[0 for _ in range(columns)] for _ in range(rows)]
  traceback = [[None for _ in range(columns)] for _ in range(rows)]
  for query_index in range(1, rows):
    score[query_index][0] = score[query_index - 1][0] - 2
    traceback[query_index][0] = "up"
  for hit_index in range(1, columns):
    score[0][hit_index] = score[0][hit_index - 1] - 2
    traceback[0][hit_index] = "left"
  for query_index in range(1, rows):
    for hit_index in range(1, columns):
      diagonal = score[query_index - 1][hit_index - 1] + (
          2 if query[query_index - 1] == hit[hit_index - 1] else -1
      )
      up = score[query_index - 1][hit_index] - 2
      left = score[query_index][hit_index - 1] - 2
      best = max(diagonal, up, left)
      score[query_index][hit_index] = best
      traceback[query_index][hit_index] = {
          diagonal: "diagonal",
          up: "up",
          left: "left",
      }[best]
  mapping = {}
  query_index = len(query)
  hit_index = len(hit)
  while query_index > 0 and hit_index > 0:
    direction = traceback[query_index][hit_index]
    if direction == "diagonal":
      mapping[query_index - 1] = hit_index - 1
      query_index -= 1
      hit_index -= 1
    elif direction == "up":
      query_index -= 1
    else:
      hit_index -= 1
  return mapping


def _backbone_coverage(chain_struc: structure.Structure) -> float:
  res_arrays = chain_struc.to_res_arrays(
      include_missing_residues=True,
      atom_order=atom_types.ATOM37_ORDER,
  )
  backbone_atoms = [
      atom_types.ATOM37_ORDER[atom_name]
      for atom_name in ("N", "CA", "C")
  ]
  present = np.any(res_arrays.atom_mask[:, backbone_atoms] > 0, axis=1)
  return float(np.mean(present)) if present.size else 0.0


def _prepare_chain(
    *,
    full_structure: structure.Structure,
    input_chain_id: str,
    donor_chain_id: str,
    source_cif: Path,
    output_path: Path,
    query_sequence: str,
    min_aligned_fraction: float,
    overwrite: bool,
) -> tuple[dict[str, Any], float]:
  if output_path.exists() and not overwrite:
    raise FileExistsError(f"Refusing to overwrite {output_path}")
  chain_struc = full_structure.filter(
      chain_id=donor_chain_id, atom_name=_TEMPLATE_ATOM_NAMES
  )
  if chain_struc.num_chains != 1:
    raise ValueError(
        f"Donor chain {donor_chain_id} resolved to {chain_struc.num_chains} chains."
    )
  if chain_struc.num_atoms == 0:
    raise ValueError(f"Donor chain {donor_chain_id} has no atoms.")
  if chain_struc.group_by_chain.chain_type[0] != mmcif_names.PROTEIN_CHAIN:
    raise ValueError(f"Donor chain {donor_chain_id} is not a protein chain.")
  template_sequence = chain_struc.chain_single_letter_sequence(
      include_missing_residues=True
  )[donor_chain_id]
  mapping = _global_align(query_sequence, template_sequence)
  aligned_fraction = len(mapping) / len(query_sequence)
  if aligned_fraction < min_aligned_fraction:
    raise ValueError(
        f"Donor chain {donor_chain_id} alignment covers {aligned_fraction:.3f}, "
        f"below {min_aligned_fraction:.3f}."
    )
  coverage = _backbone_coverage(chain_struc)
  if coverage < min_aligned_fraction:
    raise ValueError(
        f"Donor chain {donor_chain_id} backbone coverage is {coverage:.3f}."
    )
  source_coords = np.asarray(chain_struc.coords, dtype=np.float64)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(chain_struc.to_mmcif(), encoding="utf-8")
  written = structure.from_mmcif(
      output_path.read_text(encoding="utf-8"),
      fix_mse_residues=True,
      fix_arginines=True,
      include_water=False,
      include_other=False,
      include_bonds=False,
  )
  if written.num_chains != 1 or set(written.chain_id) != {donor_chain_id}:
    raise ValueError(
        f"Prepared chain {input_chain_id} does not map exclusively to donor "
        f"{donor_chain_id}: chains={sorted(set(written.chain_id))}"
    )
  if set(written.atom_name) - set(_TEMPLATE_ATOM_NAMES):
    raise ValueError(f"Prepared chain {input_chain_id} contains non-required atoms.")
  if written.chain_single_letter_sequence(include_missing_residues=True)[
      donor_chain_id
  ] != template_sequence:
    raise ValueError(f"Prepared chain {input_chain_id} changed its residue sequence.")
  written_coords = np.asarray(written.coords, dtype=np.float64)
  if written_coords.shape != source_coords.shape:
    raise ValueError(
        f"Prepared chain {input_chain_id} atom layout changed: "
        f"{written_coords.shape} != {source_coords.shape}"
    )
  coordinate_error = float(np.max(np.abs(written_coords - source_coords)))
  if coordinate_error > 0.00051:
    raise ValueError(
        f"Prepared chain {input_chain_id} coordinate integrity failed: "
        f"max_abs_error={coordinate_error}"
    )
  mapping_record = {
      "role": "fixed_receptor",
      "input_chain_id": input_chain_id,
      "source_chain_id": donor_chain_id,
      "source_cif": str(source_cif.resolve()),
      "source_cif_digest": assembly_templates.canonical_template_digest(
          [source_cif]
      ),
      "query_sequence": query_sequence,
      "template_sequence": template_sequence,
      "query_to_template": mapping,
      "aligned_fraction": aligned_fraction,
      "backbone_coverage": coverage,
      "atom_names": list(_TEMPLATE_ATOM_NAMES),
      "num_atoms": int(chain_struc.num_atoms),
      "roundtrip_max_abs_coordinate_error": coordinate_error,
  }
  output_path.with_suffix(".mapping.json").write_text(
      json.dumps(mapping_record, indent=2, sort_keys=True) + "\n",
      encoding="utf-8",
  )
  return {
      "path": output_path,
      "query_to_template": mapping,
      "aligned_fraction": aligned_fraction,
      "backbone_coverage": coverage,
      "mapping_record": mapping_record,
  }, coverage


def _relative(path: Path, policy_path: Path) -> str:
  return os.path.relpath(path.resolve(), policy_path.resolve().parent)


def main(argv: list[str] | None = None) -> int:
  args = _parser().parse_args(argv)
  if (
      not args.overwrite
      and args.output_dir.exists()
      and any(args.output_dir.iterdir())
  ):
    raise FileExistsError(
        "Output directory is non-empty; pass --overwrite to replace it: "
        f"{args.output_dir}"
    )
  query_sequences, all_chain_ids = _query_sequences(
      args.input_json, args.query_sequence
  )
  fixed_chains = args.fixed_chain
  if len(set(fixed_chains)) != len(fixed_chains):
    raise ValueError("Duplicate fixed chain ID.")
  missing = set(fixed_chains) - set(query_sequences)
  if missing:
    raise ValueError(f"Fixed chains missing query sequences: {sorted(missing)}")
  chain_map_values = _parse_pairs(args.chain_map, "--chain-map")
  chain_map = dict(chain_map_values)
  if len(chain_map_values) != len(chain_map):
    raise ValueError("Duplicate AF3 input chain in --chain-map.")
  if set(chain_map) - set(fixed_chains):
    raise ValueError("--chain-map contains a non-fixed AF3 chain.")
  for chain_id in fixed_chains:
    chain_map.setdefault(chain_id, chain_id)

  allowed_groups = _parse_cross_groups(args.allowed_cross)
  for group in allowed_groups:
    if set(group) - set(fixed_chains):
      raise ValueError(f"Cross-chain group is not fixed only: {group}")

  cif_text = args.assembly_cif.read_text(encoding="utf-8")
  full_structure = structure.from_mmcif(
      cif_text,
      fix_mse_residues=True,
      fix_arginines=True,
      include_water=False,
      include_other=False,
      include_bonds=False,
  )
  chains_dir = args.output_dir / "chains"
  prepared = {}
  output_paths = []
  for input_chain_id in fixed_chains:
    donor_chain_id = chain_map[input_chain_id]
    output_path = chains_dir / f"{input_chain_id}.mmcif"
    prepared[input_chain_id], _ = _prepare_chain(
        full_structure=full_structure,
        input_chain_id=input_chain_id,
        donor_chain_id=donor_chain_id,
        source_cif=args.assembly_cif,
        output_path=output_path,
        query_sequence=query_sequences[input_chain_id],
        min_aligned_fraction=args.min_aligned_fraction,
        overwrite=args.overwrite,
    )
    output_paths.append(output_path)
    record = prepared[input_chain_id]["mapping_record"]
    print(
        "PREPARED fixed_receptor "
        f"input={input_chain_id} source={args.assembly_cif} "
        f"donor={donor_chain_id} atoms={record['num_atoms']} "
        f"coordinate_max_abs_error={record['roundtrip_max_abs_coordinate_error']:.6g} "
        f"asset={output_path}"
    )

  variable_chains = sorted(all_chain_ids - set(fixed_chains))
  single_slots = []
  for slot_index, chain_id in enumerate(fixed_chains):
    single_slots.append({
        "slot": slot_index,
        "source": "single_chain",
        "chains": [chain_id],
        "templates_by_chain": {
            chain_id: _relative(prepared[chain_id]["path"], args.policy_out)
        },
        "chain_map": {chain_id: chain_map[chain_id]},
        "query_to_template": {
            chain_id: prepared[chain_id]["query_to_template"]
        },
        "allowed_cross_chain_groups": [],
        "geometry_valid": True,
        "source_digest": assembly_templates.canonical_template_digest(
            [prepared[chain_id]["path"]]
        ),
    })
  assembly_slot = {
      "slot": len(fixed_chains),
      "source": "assembly",
      "chains": fixed_chains,
      "templates_by_chain": {
          chain_id: _relative(prepared[chain_id]["path"], args.policy_out)
          for chain_id in fixed_chains
      },
      "chain_map": chain_map,
      "query_to_template": {
          chain_id: prepared[chain_id]["query_to_template"]
          for chain_id in fixed_chains
      },
      "allowed_cross_chain_groups": allowed_groups,
      "geometry_valid": True,
      "source_digest": assembly_templates.canonical_template_digest(output_paths),
  }
  slots = [*single_slots, assembly_slot]
  template_digest = assembly_templates.canonical_template_digest(output_paths)
  policy = {
      "schema": assembly_templates.POLICY_SCHEMA,
      "mode": args.mode,
      "independent_template_copies": True,
      "parent_assembly_id": args.parent_assembly_id,
      "fixed_chains": fixed_chains,
      "variable_chains": variable_chains,
      "allowed_cross_chain_groups": allowed_groups,
      "slots": slots,
      "template_digest": template_digest,
  }
  assembly_templates._validate_policy(policy)
  args.policy_out.parent.mkdir(parents=True, exist_ok=True)
  if args.policy_out.exists() and not args.overwrite:
    raise FileExistsError(f"Refusing to overwrite {args.policy_out}")
  args.policy_out.write_text(
      json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8"
  )
  manifest_path = args.output_dir / "preparation_manifest.json"
  manifest_path.write_text(
      json.dumps(
          {
              "parent_assembly_id": args.parent_assembly_id,
              "source_cif": str(args.assembly_cif.resolve()),
              "source_cif_digest": assembly_templates.canonical_template_digest(
                  [args.assembly_cif]
              ),
              "fixed_chains": fixed_chains,
              "variable_chains": variable_chains,
              "chain_map": chain_map,
              "mode": args.mode,
              "slots": slots,
              "template_digest": template_digest,
              "prepared_chains": {
                  chain_id: prepared[chain_id]["mapping_record"]
                  for chain_id in fixed_chains
              },
          },
          indent=2,
          sort_keys=True,
      )
      + "\n",
      encoding="utf-8",
  )
  for chain_id in variable_chains:
    print(f"EXCLUDED variable_or_background input={chain_id}")
  print(f"Wrote {args.policy_out}")
  print(f"Wrote {manifest_path}")
  print(f"Template digest: {template_digest}")
  print("Assembly assets are receptor-only per-chain mmCIFs; source B/background excluded.")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
