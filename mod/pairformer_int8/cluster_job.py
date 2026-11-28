"""Run an A100 Pairformer job from the cluster's project template catalog."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


BUNDLE = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('bench', 'capture', 'inference'))
    parser.add_argument('--runtime', type=Path, required=True, help='Installed AF3 release root')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--case', type=Path, help='Prepared AF3 input for capture or inference')
    parser.add_argument('--mode', default='bf16')
    parser.add_argument('--input-kind', choices=('synthetic', 'replay'), default='replay')
    parser.add_argument('--bucket', type=int, default=128)
    parser.add_argument('--capture-layer', type=int, default=0)
    parser.add_argument('--replay-file', type=Path, default=BUNDLE / 'replay.npz')
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = args.runtime.resolve(strict=True)
    python = runtime / '.venv/bin/python'
    env = {
        **os.environ,
        'PYTHONPATH': os.pathsep.join((str(BUNDLE), str(runtime))),
        'JAX_PLATFORMS': 'cuda',
        'PYTHONUNBUFFERED': '1',
        'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
    }
    if args.task == 'bench':
        input_flags = (
            ['--synthetic', f'--tokens={args.bucket}'] if args.input_kind == 'synthetic'
            else [f'--replay-npz={args.replay_file.resolve(strict=True)}']
        )
        subprocess.run([
            str(python), '-B', str(BUNDLE / 'scripts/bench_pairformer_int8.py'),
            '--backend=gpu', '--warmup=5', '--repeats=25',
            f'--output-json={output / "run_summary.json"}', *input_flags,
        ], env=env, check=True)
        return

    if args.case is None:
        parser.error('Provide --case for capture or inference')
    case = args.case.resolve(strict=True)
    if args.task == 'capture' and args.mode != 'bf16':
        parser.error('Capture uses BF16 mode')
    report = output / 'run_summary.json'
    prediction_dir = output / 'predictions'
    capture_flags = (
        f'--capture-replay={output / "replay.npz"}', f'--capture-layer={args.capture_layer}',
    ) if args.task == 'capture' else ()
    subprocess.run([
        str(python), '-B', str(BUNDLE / 'scripts/run_af3_pairformer_int8.py'),
        f'--mode={args.mode}', f'--report={report}', *capture_flags, '--',
        f'--json_path={case}', f'--model_dir={runtime / "model"}',
        f'--output_dir={prediction_dir}', '--jax_backend=gpu',
        '--run_data_pipeline=false', f'--buckets={args.bucket}', '--num_recycles=1',
        '--num_diffusion_samples=1', '--flash_attention_implementation=triton',
    ], env=env, check=True)
    rankings = list(prediction_dir.glob('*/*_ranking_scores.csv'))
    if len(rankings) != 1:
        raise RuntimeError(f'Expected one AF3 ranking file, got {rankings}')
    shutil.copyfile(rankings[0], output / 'ranking_scores.csv')
    summary = json.loads(report.read_text())
    summary.update(case=case.name, num_recycles=1, num_diffusion_samples=1)
    report.write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
