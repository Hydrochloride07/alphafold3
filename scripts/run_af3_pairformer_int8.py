"""Run AF3 with one optional trunk Pairformer precision ablation.

Pass native AF3 flags after --. Use prepared inputs with --run_data_pipeline=false
when comparing variants, with the same seeds, bucket and other AF3 flags.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mod.pairformer_int8.af3 import MODES, inference_hooks  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    separator = argv.index('--') if '--' in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, default='bf16')
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--capture-replay', type=Path)
    parser.add_argument('--capture-layer', type=int, default=0,
                        help='Zero-based trunk layer for BF16 replay capture')
    args = parser.parse_args(argv[:separator])
    native_args = argv[separator + 1:]
    if not native_args:
        parser.error('Pass native AF3 flags after --')
    if args.capture_replay and args.mode != 'bf16':
        parser.error('--capture-replay requires --mode=bf16')
    for path in (args.report, args.capture_replay):
        if path is not None and path.exists():
            parser.error(f'Output already exists: {path}')
    if args.capture_replay and args.report.resolve() == args.capture_replay.resolve():
        parser.error('--report and --capture-replay must be different paths')
    if args.capture_replay:
        import jax

        # The GPU debug callback places captured tensors on a local CPU device.
        platforms = jax.config.jax_platforms
        if platforms and 'cpu' not in platforms.split(','):
            jax.config.update('jax_platforms', f'{platforms},cpu')

    from absl import app
    import run_alphafold as af3

    def run(parsed):
        report = {
            'mode': args.mode,
            'inference_seconds': [],
            'first_inference_per_bucket_may_include_compilation': True,
        }
        with inference_hooks(af3, mode=args.mode, report=report,
                             capture_path=args.capture_replay, capture_layer=args.capture_layer):
            af3.main(parsed)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')

    app.run(run, argv=[af3.__file__, *native_args])


if __name__ == '__main__':
    main()
