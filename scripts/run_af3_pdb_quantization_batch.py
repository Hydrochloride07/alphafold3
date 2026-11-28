"""Prepare PDB interface masks and run four matched AF3 QK ablations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import tempfile
import tarfile

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphafold3.common import folding_input
from alphafold3.constants import mmcif_names
from alphafold3.structure import parsing
from mod.triattn import contact_mask
from scripts.run_af3_contact_precision import _expected_samples, _run_stage


def make_case(path, reference):
    fold_input, = folding_input.load_fold_inputs_from_path(path)
    structure = parsing.from_mmcif(reference.read_bytes()).generate_bioassembly("1")
    sequences = structure.chain_single_letter_sequence()
    kinds = dict(zip(structure.chains_table.id, structure.chains_table.type))
    types = {folding_input.ProteinChain: mmcif_names.PROTEIN_CHAIN,
             folding_input.DnaChain: mmcif_names.DNA_CHAIN,
             folding_input.RnaChain: mmcif_names.RNA_CHAIN}
    options = {
        c.id: [ref for ref, seq in sequences.items()
               if seq == c.sequence and kinds[ref] == types[type(c)]]
        for c in fold_input.chains
    }
    mapping = {chain: chain for chain, choices in options.items() if chain in choices}
    for chain, choices in options.items():
        if chain not in mapping:
            available = [label for label in choices if label not in mapping.values()]
            if not available:
                raise ValueError(f"No one-to-one reference assignment for {reference} chain {chain}")
            mapping[chain] = available[0]

    inverse = {ref: chain for chain, ref in mapping.items()}
    heavy = np.isin(structure.chain_id, list(inverse))
    heavy &= ~np.isin(np.char.upper(structure.atom_element.astype(str)), ["H", "D", "T"])
    coords = np.asarray(structure.coords[heavy], dtype=np.float64)
    atoms = [(inverse[c], r) for c, r in zip(structure.chain_id[heavy].tolist(),
                                            structure.res_id[heavy].tolist())]
    if not np.isfinite(coords).all():
        raise ValueError(f"Nonfinite coordinates in {reference}")
    contacts = set()
    for i, j in cKDTree(coords).query_pairs(5, output_type="ndarray"):
        if atoms[i][0] != atoms[j][0]:
            offset = coords[i] - coords[j]
            if offset @ offset < 25:
                contacts.update((atoms[i], atoms[j]))
    layout = [(c.id, i) for c in fold_input.chains for i in range(1, len(c.sequence) + 1)]
    bucket = (len(layout) + 127) // 128 * 128
    p, q, _, p_count, _ = contact_mask.token_masks(
        layout, set(layout), contacts, delta=0, bucket=bucket,
    )
    return dict(
        schema_version=1, source="pdb", assembly_id="1", delta=0,
        reference_chain_by_input_chain=mapping, threshold_angstrom=5,
        structure_sha256=contact_mask.sha256(reference), input_sha256=contact_mask.sha256(path),
        input_name=fold_input.sanitised_name(), token_residues=layout,
        token_count=len(layout), bucket=bucket, p_tokens=p, q_tokens=q,
        p_token_count=sum(p), q_token_count=sum(q), p_residue_count=p_count,
        interface_tokens_by_chain=dict(sorted(Counter(c for c, _ in contacts).items())),
    ), fold_input


def run_variant(args, case, document, fold_input, bits, compensated):
    label = f"int{bits}-{'compensated' if compensated else 'uncorrected'}"
    dest = args.output_dir / case.name / label
    dest.mkdir(parents=True)
    config = dict(jax_backend=args.jax_backend, flash_attention_implementation="triton",
                  buckets=str(document["bucket"]), num_recycles=10, num_diffusion_samples=5,
                  qk_bits=bits)
    args.json_path = (case / "input.json").resolve()
    record = dict(case=case.name, variant=label, qk_bits=bits,
                  residual_bits=bits if compensated else None,
                  compensated_tokens=document["q_token_count"] if compensated else 0)
    try:
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            stage = Path(temp) / "candidate"
            try:
                predictions, layout, wall = _run_stage(
                    stage, args, config, "contact-residual" if compensated else "int8",
                    dest.parent / "contact_mask.json" if compensated else None,
                )
                prediction = predictions / document["input_name"]
                scores = contact_mask.ranked_samples(prediction, document["input_name"])
                if {(r["seed"], r["sample"]) for r in scores} != _expected_samples(fold_input, 5):
                    raise ValueError("Incomplete sample output")
                for path in sorted(prediction.rglob("*")):
                    if path.is_file() and path.name.endswith(
                        ("_model.cif", "_summary_confidences.json", "_ranking_scores.csv"),
                    ):
                        target = dest / path.relative_to(prediction)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)
                record.update(samples=scores, inference_seconds=layout["inference_seconds"],
                              kernel_backend=layout["kernel_backend"], wall_seconds=wall)
            finally:
                if (stage / "af3.log").is_file():
                    shutil.copyfile(stage / "af3.log", dest / "af3.log")
        record["status"] = "succeeded"
    except (OSError, RuntimeError, ValueError) as exc:
        record.update(status="failed", error=str(exc))
    contact_mask.write_json(dest / "run_summary.json", record)
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and args.model_dir is None:
        parser.error("--model-dir is required for inference")
    args.output_dir = args.output_dir.resolve()
    args.jax_backend = "gpu"
    if args.model_dir is not None:
        args.model_dir = args.model_dir.resolve(strict=True)
    args.output_dir.mkdir()
    cases = []
    for case in sorted(p for p in args.data_dir.iterdir() if p.is_dir()):
        document, fold_input = make_case(case / "input.json", case / f"{case.name}.cif")
        dest = args.output_dir / case.name
        dest.mkdir()
        contact_mask.write_json(dest / "contact_mask.json", document)
        cases.append((case, document, fold_input))
        print(case.name, document["token_count"], document["q_token_count"],
              document["reference_chain_by_input_chain"], flush=True)
    if args.prepare_only:
        return 0
    records = [
        run_variant(args, case, doc, fold, bits, compensated)
        for case, doc, fold in cases for bits in (4, 8) for compensated in (False, True)
    ]
    contact_mask.write_json(args.output_dir / "run_summary.json", dict(runs=records))
    archive = args.output_dir / "predictions.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        for case, _, _ in cases:
            tar.add(args.output_dir / case.name, arcname=case.name)
    return int(any(row["status"] != "succeeded" for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
