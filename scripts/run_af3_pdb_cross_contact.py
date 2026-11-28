"""Run AF3 INT8 QK with residuals on experimentally observed interface tokens."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphafold3.common import folding_input  # noqa: E402
from alphafold3.constants import mmcif_names  # noqa: E402
from alphafold3.structure import parsing  # noqa: E402
from mod.triattn import contact_mask  # noqa: E402
from scripts.run_af3_contact_precision import _expected_samples, _run_stage  # noqa: E402


def build_mask(input_path, fold_input, reference_path, assembly_id, bucket):
    structure = parsing.from_mmcif(reference_path.read_bytes()).generate_bioassembly(assembly_id)
    reference_sequences = structure.chain_single_letter_sequence()
    allowed_types = {
        folding_input.ProteinChain: mmcif_names.PROTEIN_CHAIN,
        folding_input.DnaChain: mmcif_names.DNA_CHAIN,
        folding_input.RnaChain: mmcif_names.RNA_CHAIN,
    }
    reference_types = dict(zip(structure.chains_table.id, structure.chains_table.type))
    for chain in fold_input.chains:
        if (type(chain) not in allowed_types
            or reference_types.get(chain.id) != allowed_types[type(chain)]
            or reference_sequences.get(chain.id) != chain.sequence):
            raise ValueError(f"Chain {chain.id} differs between AF3 input and PDB assembly")

    layout = [(c.id, i) for c in fold_input.chains for i in range(1, len(c.sequence) + 1)]
    polymer_residues = set(layout)
    modeled_chains = [c.id for c in fold_input.chains]
    heavy = np.isin(structure.chain_id, modeled_chains)
    heavy &= ~np.isin(np.char.upper(structure.atom_element.astype(str)), ["H", "D", "T"])
    coords = np.asarray(structure.coords[heavy], dtype=np.float64)
    atom_residues = list(zip(structure.chain_id[heavy].tolist(), structure.res_id[heavy].tolist()))
    observed_residues = set(atom_residues)
    if not np.isfinite(coords).all() or not observed_residues <= polymer_residues:
        raise ValueError("PDB assembly has invalid coordinates or residue IDs")

    pairs = set()
    for i, j in cKDTree(coords).query_pairs(5.0, output_type="ndarray"):
        left, right = atom_residues[i], atom_residues[j]
        if left[0] == right[0]:
            continue
        offset = coords[i] - coords[j]
        if offset @ offset < 25.0:
            pairs.add(tuple(sorted((left, right))))

    contacts = {r for pair in pairs for r in pair}
    p, q, total, p_count, q_count = contact_mask.token_masks(
        layout, polymer_residues, contacts, delta=0, bucket=bucket,
    )
    chain_counts = Counter(c for c, _ in contacts)
    pair_counts = Counter(f"{left[0]}-{right[0]}" for left, right in pairs)
    return dict(
        schema_version=1, input_name=fold_input.sanitised_name(),
        input_sha256=contact_mask.sha256(input_path), source="pdb",
        structure_sha256=contact_mask.sha256(reference_path), assembly_id=assembly_id,
        threshold_angstrom=5.0, delta=0, token_count=len(layout), bucket=bucket,
        token_residues=layout, p_tokens=p, q_tokens=q,
        polymer_residue_count=total, p_residue_count=p_count, q_residue_count=q_count,
        p_token_count=sum(p), q_token_count=sum(q),
        p_token_fraction=sum(p) / len(layout), q_token_fraction=sum(q) / len(layout),
        observed_residue_count=len(observed_residues),
        interface_tokens_by_chain={c: chain_counts[c] for c in modeled_chains},
        interface_residue_pairs=dict(sorted(pair_counts.items())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-path", required=True, type=Path)
    parser.add_argument("--pdb-cif", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--assembly-id", default="1")
    parser.add_argument("--bucket", type=int, default=384)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and args.model_dir is None:
        parser.error("--model-dir is required for inference")

    args.json_path = args.json_path.resolve(strict=True)
    reference = args.pdb_cif.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    inputs = tuple(folding_input.load_fold_inputs_from_path(args.json_path))
    if len(inputs) != 1 or inputs[0].sanitised_name() in ("", ".", ".."):
        parser.error("Expected one prepared AF3 input with a valid name")
    fold_input = inputs[0]
    document = build_mask(args.json_path, fold_input, reference, args.assembly_id, args.bucket)
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error("--output-dir must be empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = args.output_dir / "contact_mask.json"
    contact_mask.write_json(mask_path, document)
    summary = {key: value for key, value in document.items()
               if key not in ("token_residues", "p_tokens", "q_tokens")}
    print(json.dumps(summary, indent=2), flush=True)
    if args.prepare_only:
        return

    args.model_dir = args.model_dir.resolve(strict=True)
    args.jax_backend = "gpu"
    config = dict(jax_backend="gpu", flash_attention_implementation="triton",
                  buckets=str(args.bucket), num_recycles=10, num_diffusion_samples=5)
    prediction_root, layout, wall = _run_stage(
        args.output_dir / "candidate", args, config, "contact-residual", mask_path,
    )
    name = fold_input.sanitised_name()
    scores = contact_mask.ranked_samples(prediction_root / name, name)
    if {(r["seed"], r["sample"]) for r in scores} != _expected_samples(fold_input, 5):
        raise ValueError("Prediction ranking does not cover all requested seeds and samples")
    summary.update(mode="contact-residual", config=config, samples=scores,
                   inference_seconds=layout["inference_seconds"], wall_seconds=wall,
                   kernel_backend=layout["kernel_backend"], fixed_fp16_fraction=0.0,
                   fixed_int8_fraction=1.0)
    archive = args.output_dir / "predictions.tar.gz"
    pending = archive.with_suffix(".tmp")
    with tarfile.open(pending, "w:gz", compresslevel=1) as tar:
        tar.add(prediction_root / name, arcname=name)
        tar.add(mask_path, arcname=mask_path.name)
    pending.replace(archive)
    contact_mask.write_json(args.output_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
