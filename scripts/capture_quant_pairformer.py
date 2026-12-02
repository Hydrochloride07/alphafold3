"""Capture native AF3 operands or fit shared scales from calibration captures."""

import argparse
import json
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--mode", choices=("calibration", "holdout"))
    modes.add_argument("--calibrate", action="store_true")
    parser.add_argument("--case", help="PDB ID from the cohort manifest")
    parser.add_argument("--output-dir", type=Path, help="empty directory for one capture")
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--captures", type=Path, nargs="+", help="calibration capture directories")
    parser.add_argument("--output", type=Path, help="shared scale JSON output")
    parser.add_argument("--cohort-manifest", type=Path, default=root / "scripts/cohort_manifest.json")
    argv = sys.argv[1:]
    boundary = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:boundary])
    cases = json.loads(args.cohort_manifest.read_text(encoding="utf-8"))["cases"]
    expected = {item["pdb_id"].upper(): item for item in cases}
    sys.path.insert(0, str(root))
    from mod.quant_pairformer import capture

    if args.calibrate:
        if not args.captures or not args.output or boundary != len(argv):
            parser.error("offline calibration requires --captures and --output")
        calibration_cases = {case for case, item in expected.items() if item["split"] == "calibration"}
        capture.calibrate(args.captures, expected_cases=calibration_cases, output=args.output)
        return

    case = expected.get((args.case or "").upper(), {})
    if (not args.case or not args.output_dir or args.sample_count <= 0 or boundary == len(argv)
            or case.get("split") != args.mode):
        parser.error("capture requires a matching cohort --case, --output-dir, and AF3 flags after --")

    from absl import app, flags
    from alphafold3.model.network import modules
    import run_alphafold

    stock = root / "src/alphafold3/model/network/modules.py"
    if Path(modules.__file__).read_bytes() != stock.read_bytes():
        parser.error("install AlphaFold 3 from this worktree before running the wrapper")
    writer = capture.Capture(args.output_dir, case=args.case, mode=args.mode, sample_count=args.sample_count)

    def run(remaining):
        json_path = flags.FLAGS["json_path"].value
        if json_path is None:
            raise app.UsageError("capture requires the AF3 --json_path flag with a single case")
        writer.identify_input(json_path, input_name=f"{args.case.upper()}_assembly{case['assembly_id']}")
        run_alphafold.main(remaining)
        writer.finish()

    flags.mark_flags_as_required(["output_dir"])
    with capture.installed(run_alphafold, writer):
        app.run(run, argv=[str(root / "run_alphafold.py"), *argv[boundary + 1:]])


if __name__ == "__main__":
    main()
