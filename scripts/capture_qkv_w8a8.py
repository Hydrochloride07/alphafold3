"""Capture paired, native BF16 trunk projection inputs for one historical PDB case."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BUCKETS = {'1s1q': 256, '3von': 640, '1kln': 640}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=sorted(BUCKETS), required=True)
    parser.add_argument('--json-path', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(f'Choose a new output directory: {args.output_dir}')

    from absl import app
    from mod.qkv_w8a8 import capture, capture_scope
    import run_alphafold as af3

    document = json.loads(args.json_path.read_text(encoding='utf-8'))
    seed, = document['modelSeeds']
    checksum = capture.checkpoint_sha256(args.model_dir)
    bucket = BUCKETS[args.case]
    writer = None
    original_runner = af3.ModelRunner

    class CaptureRunner(original_runner):
        def run_inference(self, featurised_example, rng_key):
            nonlocal writer
            if writer is not None:
                raise RuntimeError('Expected exactly one seed in the supplemental capture')
            if featurised_example['seq_mask'].shape != (bucket,):
                raise ValueError(f'Prepared input differs from capture bucket {bucket}')
            writer = capture.CaptureWriter(
                args.output_dir, case=args.case, seed=seed, bucket=bucket,
                checkpoint_sha256=checksum, weights=capture.projection_weights(self.model_params),
            )
            print(f'Capturing {args.case} at bucket {bucket} for seed {seed}', flush=True)
            with capture_scope.native_release_scope(), capture.native_attention_hooks(writer):
                result = super().run_inference(featurised_example, rng_key)
            print(f'Saved capture manifest: {writer.finalize()}', flush=True)
            return result

    def run(parsed):
        af3.ModelRunner = CaptureRunner
        try:
            af3.main(parsed)
            if writer is None:
                raise RuntimeError('Native AF3 did not run capture inference')
        finally:
            af3.ModelRunner = original_runner

    app.run(run, argv=[
        af3.__file__, f'--json_path={args.json_path.resolve(strict=True)}',
        f'--model_dir={args.model_dir.resolve(strict=True)}',
        f'--output_dir={args.output_dir.resolve().parent / "capture_smoke_prediction"}',
        '--run_data_pipeline=false', '--run_inference=true', '--jax_backend=gpu',
        '--flash_attention_implementation=triton', f'--buckets={bucket}',
        '--num_recycles=10', '--num_diffusion_samples=1',
    ])


if __name__ == '__main__':
    main()
