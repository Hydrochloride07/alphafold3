"""Run stock AF3 with the shared-scale or independent-scale INT8 add-on."""

import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("shared", "independent"), required=True)
    parser.add_argument("--stage", choices=("base", "fused"), default="base")
    parser.add_argument("--group-size", type=int, choices=(0, 16), default=0,
                        help="0 uses the whole head, 16 is the independent-scale ablation")
    parser.add_argument("--calibration", type=Path, help="frozen shared-scale JSON")
    parser.add_argument("--dispatch-report", type=Path)
    parser.add_argument("--runtime-records", action="store_true")
    parser.add_argument("--cpu-interpret", action="store_true")
    argv = sys.argv[1:]
    boundary = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:boundary])
    if args.mode == "shared" and (args.calibration is None or args.group_size):
        parser.error("shared mode requires --calibration and one scale per head")

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from absl import app
    from alphafold3.model.network import modules
    import run_alphafold
    from mod.flash_pairformer import af3 as flash
    from mod.quant_pairformer import af3 as quant

    stock = root / "src/alphafold3/model/network/modules.py"
    if Path(modules.__file__).read_bytes() != stock.read_bytes():
        parser.error("install AlphaFold 3 from this worktree before running the wrapper")

    with quant.installed(
        run_alphafold, mode=args.mode, stage=args.stage, group_size=args.group_size,
        calibration_path=args.calibration, interpret=args.cpu_interpret,
        runtime_records=args.runtime_records,
    ):
        try:
            app.run(run_alphafold.main, argv=[str(root / "run_alphafold.py"), *argv[boundary + 1:]])
        finally:
            if args.dispatch_report:
                payload = flash.dispatch_report()
                payload["quantization"] = {"mode": args.mode, "stage": args.stage,
                                           "group_size": args.group_size,
                                           "calibration": str(args.calibration) if args.calibration else None}
                args.dispatch_report.parent.mkdir(parents=True, exist_ok=True)
                args.dispatch_report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
