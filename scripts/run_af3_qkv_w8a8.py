"""Run independent AF3 QKV projection and QK precision controls."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    separator = argv.index('--') if '--' in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qkv-projection', choices=('bf16', 'w8a8'), default='bf16')
    parser.add_argument('--attention-mode', choices=('bf16', 'qk-int8-fp16-pv'), default='bf16')
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args(argv[:separator])
    native = argv[separator + 1:]
    if not native:
        parser.error('Pass native AF3 options after --')
    if any(arg.startswith('--triangle_attention_kernel') for arg in native):
        parser.error('Select the attention implementation with --attention-mode')
    if args.report.exists():
        parser.error(f'Report already exists: {args.report}')

    from absl import app
    from mod.qkv_w8a8 import af3 as qkv
    from mod.triattn import contact_precision, contact_precision_af3
    import run_alphafold as af3

    use_qk_int8 = args.attention_mode == 'qk-int8-fp16-pv'
    if use_qk_int8:
        native.append(f'--triangle_attention_kernel={contact_precision.KERNEL}')

    def run(parsed):
        report = {
            'qkv_projection': args.qkv_projection,
            'attention_mode': args.attention_mode,
            'inference_seconds': [],
        }
        with ExitStack() as hooks:
            if args.qkv_projection == 'w8a8':
                hooks.enter_context(qkv.projection_hooks(af3, report))
            if use_qk_int8:
                hooks.enter_context(contact_precision_af3.inference_hooks(
                    af3, mode='int8', document=None, report=report, qk_bits=8,
                ))
            af3.main(parsed)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')

    app.run(run, argv=[af3.__file__, *native])


if __name__ == '__main__':
    main()
