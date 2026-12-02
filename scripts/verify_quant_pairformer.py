"""Apply the INT8 accuracy gate to a completed AF3 frozen replay."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path


RELATIVE_L2_LIMIT = 0.04
CAPTURE = "capture_vs_fp64"
CANDIDATE = "candidate_vs_fp64"
KEY_COLUMNS = ("input", "direction", "source_event", "i", "head")
EXPECTED_COVERAGE = {
    f"{case}/{direction}": count
    for case, count in (("theta", 1), ("beta", 4), ("demo", 10))
    for direction in ("starting", "ending")
}


def group_key(row):
    return row["input"], row["direction"], row["mask_group"]


def error_value(raw):
    if raw == "":
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid replay error {raw!r}")
    return value


def assess(directory):
    summary = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
    original = summary["accuracy_gate"]
    counts = tuple(summary[field] for field in ("event_count", "i_count", "metric_rows"))
    if counts != (30, 1300, 10400) or summary["coverage"] != EXPECTED_COVERAGE:
        raise ValueError(f"expected full frozen coverage, got {counts} and {summary['coverage']}")
    if original["scope"] != "full" or original.get("reasons") or summary["failures"]:
        raise ValueError(f"frozen replay failed integrity checks: {original.get('reasons', [])}")
    before = summary["source_hashes_before"]
    if not before or not summary["inputs_unchanged"] or before != summary["source_hashes_after"]:
        raise ValueError("frozen sources changed")

    all_masked_limits = {
        group_key(group): group["thresholds"]
        for group in original["groups"] if group["mask_group"] == "all_masked"
    }
    keys = {CAPTURE: {}, CANDIDATE: {}}
    groups = defaultdict(list)
    with (directory / "errors.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            comparison = row["comparison"]
            key = tuple(row[column] for column in KEY_COLUMNS)
            if comparison not in keys or key in keys[comparison]:
                raise ValueError(f"unexpected or duplicate metric row {comparison}/{key}")
            if int(row["nonfinite_count"]):
                raise ValueError(f"nonfinite output at {key}")
            key_count = int(row["key_count"])
            expected_group = "has_keys" if key_count else "all_masked"
            if key_count < 0 or row["mask_group"] != expected_group:
                raise ValueError(f"invalid mask coverage at {key}")
            keys[comparison][key] = key_count
            row["relative_l2"] = error_value(row["relative_l2"])
            row["max_abs"] = error_value(row["max_abs"])
            if row["max_abs"] is None:
                raise ValueError(f"missing absolute error at {key}")
            if comparison == CANDIDATE:
                groups[group_key(row)].append(row)

    if len(keys[CANDIDATE]) != 5200 or keys[CANDIDATE] != keys[CAPTURE]:
        raise ValueError("candidate and capture rows must cover the same 5,200 i/head keys")

    results = []
    for key, rows in sorted(groups.items()):
        if key[2] == "all_masked":
            limits = all_masked_limits[key]
        else:
            limits = {"relative_l2": RELATIVE_L2_LIMIT, "max_abs": None}

        violations = []
        for row in rows:
            for metric, limit in limits.items():
                value = row[metric]
                if limit is not None and value is not None and value > limit:
                    violations.append({"metric": metric, "row": row})
            if row["relative_l2"] is None and limits["max_abs"] is None and row["max_abs"]:
                violations.append({"metric": "zero_reference_norm", "row": row})

        worst = {
            metric: max((row for row in rows if row[metric] is not None),
                        key=lambda row: row[metric], default=None)
            for metric in ("relative_l2", "max_abs")
        }
        results.append({
            **dict(zip(("input", "direction", "mask_group"), key, strict=True)),
            "rows": len(rows), "thresholds": limits, "worst": worst,
            "passed": not violations, "violations": violations,
        })
    violations = sum(len(group["violations"]) for group in results)
    return {
        "passed": not violations,
        "violation_count": violations,
        "groups": results,
        "event_count": counts[0], "i_count": counts[1], "metric_rows": counts[2],
        "legacy_gate_passed": original["passed"],
        "candidate": summary["candidate"],
        "environment": summary["environment"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = assess(args.replay_dir)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"Invalid frozen replay: {error}\n")
    path = args.replay_dir / "quant_accuracy_gate.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"INT8 frozen gate passed={report['passed']}, violations={report['violation_count']}: {path}")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
