"""Extract and serialize residue contact masks from native AF3 outputs."""

from bisect import bisect_left
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_CONTACT_ANGSTROM = 5.0


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def residue_contacts(coords, atom_residues):
    """Return endpoints of strict 5 Å non-adjacent residue contacts."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.shape != (len(atom_residues), 3) or not np.isfinite(coords).all():
        raise ValueError("Expected finite heavy-atom coordinates of shape [atoms, 3]")
    tree = cKDTree(coords)
    contacts = set()
    # Block the query so a crowded structure does not allocate all atom pairs.
    for start in range(0, len(coords), 256):
        neighbors = tree.query_ball_point(coords[start:start + 256], _CONTACT_ANGSTROM)
        for i, nearby in enumerate(neighbors, start):
            left = atom_residues[i]
            for j in nearby:
                if j <= i:
                    continue
                right = atom_residues[j]
                if left[0] == right[0] and abs(left[1] - right[1]) <= 1:
                    continue
                offset = coords[i] - coords[j]
                if offset @ offset < _CONTACT_ANGSTROM**2:
                    contacts.update((left, right))
    return contacts


def token_masks(token_residues, polymer_residues, contacts, *, delta, bucket):
    """Project chain-local sequence windows onto the original AF3 token order."""
    if type(delta) is not int or delta < 0 or bucket < len(token_residues):
        raise ValueError("Expected a nonnegative delta and a bucket covering all tokens")
    if not contacts <= polymer_residues <= set(token_residues):
        raise ValueError("Contact residues and AF3 token mapping disagree")

    # Sequence positions are chain-local mmCIF label_seq_id values. Search the
    # sorted contact positions instead of iterating over a possibly large delta.
    per_chain = {}
    for chain, position in sorted(contacts):
        per_chain.setdefault(chain, []).append(position)
    expanded = set()
    for residue in polymer_residues:
        chain, position = residue
        positions = per_chain.get(chain, ())
        index = bisect_left(positions, position - delta)
        if index < len(positions) and positions[index] <= position + delta:
            expanded.add(residue)
    padding = [False] * (bucket - len(token_residues))
    return (
        [residue in contacts for residue in token_residues] + padding,
        [residue in expanded for residue in token_residues] + padding,
        len(polymer_residues), len(contacts), len(expanded),
    )


def ranked_samples(prediction, name):
    with (prediction / f"{name}_ranking_scores.csv").open(newline="") as stream:
        rows = [
            dict(seed=int(row["seed"]), sample=int(row["sample"]),
                 ranking_score=float(row["ranking_score"]))
            for row in csv.DictReader(stream)
        ]
    keys = {(row["seed"], row["sample"]) for row in rows}
    if not rows or len(keys) != len(rows) or any(
        row["sample"] < 0 or not math.isfinite(row["ranking_score"]) for row in rows
    ):
        raise ValueError(f"Invalid AF3 ranking in {prediction}")
    return rows


def from_prediction(prediction, name, *, input_digest, delta, bucket=None,
                    expected_samples=None):
    """Read the highest-ranked sample and map its contacts to AF3 tokens."""
    from alphafold3.constants import mmcif_names
    from alphafold3.structure import parsing

    prediction = Path(prediction)
    samples = ranked_samples(prediction, name)
    if expected_samples is not None and {
        (row["seed"], row["sample"]) for row in samples
    } != expected_samples:
        raise ValueError("Baseline ranking does not cover the requested seeds and samples")
    # max preserves AF3's first-in-file tie breaking.
    best = max(samples, key=lambda row: row["ranking_score"])
    sample_name = f"seed-{best['seed']}_sample-{best['sample']}"
    stem = prediction / sample_name / f"{name}_{sample_name}"
    confidence_path = stem.with_name(f"{stem.name}_confidences.json")
    cif_path = stem.with_name(f"{stem.name}_model.cif")
    confidence = json.loads(confidence_path.read_text())
    residues = list(zip(confidence["token_chain_ids"], confidence["token_res_ids"], strict=True))
    if not residues or any(type(c) is not str or type(i) is not int for c, i in residues):
        raise ValueError(f"Invalid AF3 token mapping in {confidence_path}")

    st = parsing.from_mmcif(cif_path.read_bytes())
    polymer_types = set(mmcif_names.STANDARD_POLYMER_CHAIN_TYPES)
    polymer_chains = {chain for chain, kind in zip(st.chains_table.id, st.chains_table.type)
                      if kind in polymer_types}
    polymer_residues = {residue for residue in residues if residue[0] in polymer_chains}
    structure_residue_chains = st.chains_table.apply_array_to_column(
        "id", st.residues_table.chain_key,
    )
    structure_polymer = {
        (chain, position) for chain, position in zip(structure_residue_chains, st.residues_table.id)
        if chain in polymer_chains
    }
    if structure_polymer != polymer_residues:
        raise ValueError("Polymer residue IDs in the mmCIF disagree with the AF3 token order")
    polymer = np.isin(st.chain_type, list(polymer_types))
    heavy = polymer & ~np.isin(np.char.upper(st.atom_element.astype(str)), ["H", "D", "T"])
    heavy_residues = list(zip(st.chain_id[heavy].tolist(), st.res_id[heavy].tolist()))
    contacts = residue_contacts(st.coords[heavy], heavy_residues)
    bucket = len(residues) if bucket is None else bucket
    p, q, total, p_count, q_count = token_masks(
        residues, polymer_residues, contacts, delta=delta, bucket=bucket,
    )
    return dict(
        schema_version=1, input_name=name, input_sha256=input_digest, baseline=best,
        structure_sha256=sha256(cif_path), confidence_sha256=sha256(confidence_path),
        delta=delta, bucket=bucket, token_count=len(residues), token_residues=residues,
        p_tokens=p, q_tokens=q, polymer_residue_count=total, p_residue_count=p_count,
        q_residue_count=q_count, p_token_count=sum(p), q_token_count=sum(q),
        p_token_fraction=sum(p) / len(residues), q_token_fraction=sum(q) / len(residues),
    )


def read_mask(path):
    document = json.loads(Path(path).read_text())
    n, bucket = document["token_count"], document["bucket"]
    if (
        document["schema_version"] != 1 or type(n) is not int or type(bucket) is not int
        or not 0 < n <= bucket
        or type(document["delta"]) is not int or document["delta"] < 0
        or len(document["token_residues"]) != n
        or any(
            not isinstance(pair, list) or len(pair) != 2
            or type(pair[0]) is not str or type(pair[1]) is not int
            for pair in document["token_residues"]
        )
    ):
        raise ValueError(f"Invalid token mapping in {path}")
    p, q = document["p_tokens"], document["q_tokens"]
    if any(
        len(bits) != bucket or any(type(bit) is not bool for bit in bits) or any(bits[n:])
        for bits in (p, q)
    ) or any(in_p and not in_q for in_p, in_q in zip(p, q)):
        raise ValueError(f"Invalid contact bits in {path}")
    return document


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract a contact mask from a saved native AF3 run")
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--json-path", type=Path, required=True, help="Prepared input used by the baseline")
    parser.add_argument("--bucket", type=int, required=True)
    parser.add_argument("--delta", type=int, required=True)
    parser.add_argument("--num-diffusion-samples", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from alphafold3.common import folding_input

    inputs = tuple(folding_input.load_fold_inputs_from_path(args.json_path))
    if len(inputs) != 1:
        parser.error("Expected one prepared input")
    fold_input = inputs[0]
    name = fold_input.sanitised_name()
    if name in ("", ".", ".."):
        parser.error("The AF3 input needs a valid filesystem name")
    snapshot = args.prediction_dir / f"{name}_data.json"
    if snapshot.exists():
        saved = tuple(folding_input.load_fold_inputs_from_path(snapshot))
        if len(saved) != 1 or saved[0].to_json() != fold_input.to_json():
            parser.error("The saved baseline input differs from --json-path")
    document = from_prediction(
        args.prediction_dir, name, input_digest=sha256(args.json_path),
        delta=args.delta, bucket=args.bucket,
        expected_samples={(seed, sample) for seed in fold_input.rng_seeds
                          for sample in range(args.num_diffusion_samples)},
    )
    polymer = {
        chain.id: len(chain.sequence) for chain in fold_input.chains
        if isinstance(chain, (folding_input.ProteinChain, folding_input.DnaChain, folding_input.RnaChain))
    }
    observed = {(chain, i) for chain, i in document["token_residues"] if chain in polymer}
    if observed != {(chain, i) for chain, n in polymer.items() for i in range(1, n + 1)}:
        parser.error("The historical baseline does not match the input polymer token IDs")
    document["baseline_input_verified"] = snapshot.exists()
    write_json(args.output, document)


if __name__ == "__main__":
    main()
