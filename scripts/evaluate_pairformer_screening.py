#!/usr/bin/env python3
"""Compare candidate rankings from two sets of AF3 scoring outputs."""

import argparse
import csv
import json
import math
from pathlib import Path


SCORE_SUFFIX = "_ranking_scores.csv"
SCORE_NAME = "ranking_scores.csv"


def find_scores(root: Path) -> dict[str, Path]:
    candidates = {}
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            score_files = [
                path
                for path in entry.iterdir()
                if path.is_file()
                and (path.name == SCORE_NAME or path.name.endswith(SCORE_SUFFIX))
            ]
            if len(score_files) != 1:
                raise ValueError(
                    f"{entry} must contain exactly one ranking CSV, "
                    f"found {len(score_files)}"
                )
            candidate = entry.name
            path = score_files[0]
        elif entry.is_file() and entry.name.endswith(SCORE_SUFFIX):
            candidate = entry.name.removesuffix(SCORE_SUFFIX)
            path = entry
        else:
            continue
        if not candidate:
            raise ValueError(f"{path} has an empty candidate ID")
        if candidate in candidates:
            raise ValueError(f"{root} contains multiple outputs for {candidate!r}")
        candidates[candidate] = path
    if not candidates:
        raise ValueError(f"{root} contains no candidate outputs")
    return candidates


def read_scores(path: Path) -> dict[tuple[int, int], float]:
    scores = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        expected = {"seed", "sample", "ranking_score"}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            raise ValueError(f"{path} requires the seed, sample, ranking_score columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path} has duplicate columns")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{location} has the wrong number of columns")
            try:
                pair = (int(row["seed"]), int(row["sample"]))
                score = float(row["ranking_score"])
            except ValueError as exc:
                raise ValueError(f"{location} has an invalid seed, sample or score") from exc
            if pair[1] < 0 or not math.isfinite(score):
                raise ValueError(f"{location} requires a nonnegative sample and finite score")
            if pair in scores:
                raise ValueError(f"{location} has duplicate (seed, sample) {pair}")
            scores[pair] = score
    if not scores:
        raise ValueError(f"{path} contains no ranking rows")
    return scores


def require_matching_keys(reference, comparison, label):
    reference_keys = set(reference)
    comparison_keys = set(comparison)
    missing = sorted(reference_keys - comparison_keys)
    extra = sorted(comparison_keys - reference_keys)
    if missing or extra:
        raise ValueError(f"{label} mismatch. Missing from comparison: {missing}. "
                         f"Only in comparison: {extra}.")


def read_candidate_list(path: Path) -> set[str]:
    candidates = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        candidate = line.strip()
        if not candidate:
            continue
        if candidate.startswith(".") or "/" in candidate or "\\" in candidate:
            raise ValueError(f"{path}:{line_number} requires a candidate ID, not a path")
        if candidate in candidates:
            raise ValueError(f"{path}:{line_number} repeats candidate {candidate!r}")
        candidates.add(candidate)
    if not candidates:
        raise ValueError(f"{path} contains no candidate IDs")
    return candidates


def rank(scores):
    return sorted(scores, key=lambda candidate: (-scores[candidate], candidate))


def boundary(ranking, scores, k):
    kth = scores[ranking[k - 1]]
    next_score = scores[ranking[k]] if k < len(ranking) else None
    return {
        "kth_score": kth,
        "next_score": next_score,
        "margin": kth - next_score if next_score is not None else None,
    }


def evaluate(reference_root, comparison_root, k, min_recall, *, candidate_list=None):
    reference_files = find_scores(reference_root)
    comparison_files = find_scores(comparison_root)
    if candidate_list is not None:
        candidates = read_candidate_list(candidate_list)
        require_matching_keys(candidates, reference_files, "Reference candidate coverage")
        require_matching_keys(candidates, comparison_files, "Comparison candidate coverage")
    require_matching_keys(reference_files, comparison_files, "Candidate ID")
    if not 1 <= k <= len(reference_files):
        raise ValueError(f"K must be between 1 and {len(reference_files)}")

    reference_best = {}
    comparison_best = {}
    for candidate, reference_path in reference_files.items():
        reference_scores = read_scores(reference_path)
        comparison_scores = read_scores(comparison_files[candidate])
        require_matching_keys(reference_scores, comparison_scores,
                              f"(seed, sample) for {candidate!r}")
        reference_best[candidate] = max(reference_scores.values())
        comparison_best[candidate] = max(comparison_scores.values())

    reference_rank = rank(reference_best)
    comparison_rank = rank(comparison_best)
    reference_top = reference_rank[:k]
    comparison_top = comparison_rank[:k]
    reference_top_set = set(reference_top)
    comparison_top_set = set(comparison_top)
    overlap = reference_top_set & comparison_top_set
    recall = len(overlap) / k
    report = {
        "reference_root": str(reference_root),
        "comparison_root": str(comparison_root),
        "candidate_count": len(reference_files),
        "candidate_score": "maximum AF3 ranking_score across matched seed/sample rows",
        "tie_break": "ascending candidate ID",
        "k": k,
        "overlap_count": len(overlap),
        "recall_at_k": recall,
        "reference_top_k": reference_top,
        "comparison_top_k": comparison_top,
        "shared_top_k": [candidate for candidate in reference_top if candidate in overlap],
        "reference_only_top_k": [
            candidate for candidate in reference_top if candidate not in comparison_top_set
        ],
        "comparison_only_top_k": [
            candidate for candidate in comparison_top if candidate not in reference_top_set
        ],
        "reference_boundary": boundary(reference_rank, reference_best, k),
        "comparison_boundary": boundary(comparison_rank, comparison_best, k),
        "candidates": [
            {
                "id": candidate,
                "reference_score": reference_best[candidate],
                "comparison_score": comparison_best[candidate],
                "score_delta": comparison_best[candidate] - reference_best[candidate],
            }
            for candidate in reference_rank
        ],
    }
    if candidate_list is not None:
        report["candidate_list"] = str(candidate_list)
    if min_recall is not None:
        report["min_recall"] = min_recall
        report["passed"] = recall >= min_recall
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report candidate-level AF3 ranking overlap as JSON.",
        epilog=(
            "Point each root at a collection of candidate outputs. Use either "
            "ROOT/ID/JOB_ranking_scores.csv, ROOT/ID/ranking_scores.csv, "
            "or ROOT/ID_ranking_scores.csv. Each visible candidate directory "
            "must contain exactly one ranking CSV. Candidate IDs and their "
            "(seed, sample) sets must match across runs. Each candidate is scored "
            "by its maximum ranking_score. Equal scores sort by ascending ID. "
            "Cutoff margins equal the Kth score minus the next score, or null "
            "if K includes all candidates. Exit codes are 0 for a report or a "
            "passing gate, 1 for a failed gate, and 2 for invalid inputs."
        ),
    )
    parser.add_argument("--reference", required=True, type=Path, help="reference output root")
    parser.add_argument("--comparison", required=True, type=Path, help="comparison output root")
    parser.add_argument("--candidate-list", type=Path,
                        help="complete cohort manifest with one candidate ID per nonblank line")
    parser.add_argument("--top-k", "-k", required=True, type=int, help="number of top candidates")
    parser.add_argument("--min-recall", type=float, help="optional minimum recall in [0, 1]")
    args = parser.parse_args()
    if args.min_recall is not None and not 0 <= args.min_recall <= 1:
        parser.error("--min-recall must be between 0 and 1")
    try:
        report = evaluate(args.reference, args.comparison, args.top_k, args.min_recall,
                          candidate_list=args.candidate_list)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
