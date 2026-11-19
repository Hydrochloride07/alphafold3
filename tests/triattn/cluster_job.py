"""MCP entry points for the triangle attention benchmark and its acceptance jobs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


TRIATTN = Path(__file__).resolve().parent
ROOT = TRIATTN.parents[1]
PRESET = {'xla': 'tokamax:xla', 'dense-jax': 'mod.triattn.example_attention:attention'}


def run_python(script, arguments, output):
    env = {
        **os.environ,
        'JAX_PLATFORMS': 'cuda',
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
        'PYTHONPATH': os.pathsep.join(filter(None, (str(ROOT), os.environ.get('PYTHONPATH')))),
    }
    return subprocess.call(
        [str(ROOT / '.venv/bin/python'), '-B', str(TRIATTN / script),
         *arguments, '--output-dir', str(output)], cwd=ROOT, env=env,
    )


def accuracy(variant, output):
    spec = PRESET[variant]
    selector = ('--flash_attention_implementation=xla' if variant == 'xla'
                else f'--triangle_attention_kernel={spec}')
    baseline = TRIATTN / 'data' / 'accuracy_baseline.json'
    baseline_before = hashlib.sha256(baseline.read_bytes()).hexdigest()
    code = run_python('verify.py', ['--all', selector], output)
    details = output / 'run_summary.json'
    if not details.is_file():
        return code or 1
    report = json.loads(details.read_text(encoding='utf-8'))
    gate = report['accuracy_gate']
    passed = (code == 0 and gate['passed'] is True and gate['scope'] == 'full'
              and report['inputs_unchanged']
              and report['candidate']['name'] == spec
              and (report['event_count'], report['i_count'], report['metric_rows'])
              == (30, 1300, 10400)
              and baseline_before == hashlib.sha256(baseline.read_bytes()).hexdigest())
    summary = {
        'passed': passed, 'variant': report['candidate'], 'environment': report['environment'],
        'scope': gate['scope'], 'accuracy_gate': gate['status'],
        'violation_count': gate.get('violation_count'), 'event_count': report['event_count'],
        'i_count': report['i_count'], 'metric_rows': report['metric_rows'],
        'accuracy_baseline_sha256': baseline_before,
    }
    (output / 'accuracy_status.json').write_text(json.dumps(summary) + '\n', encoding='utf-8')
    return code or int(not passed)


def cuda_event(output):
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='triattn-cuda-') as temporary:
        binary = Path(temporary) / 'cuda_event_example'
        subprocess.run(
            ['nvcc', '-std=c++17', '-O3', '-arch=sm_80',
             str(TRIATTN / 'cuda_event_example.cu'), '-o', str(binary)], check=True,
        )
        result = subprocess.run([str(binary)], check=True, stdout=subprocess.PIPE, text=True)
    summary = json.loads(result.stdout)
    (output / 'run_summary.json').write_text(json.dumps(summary) + '\n', encoding='utf-8')
    print(result.stdout, end='', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='job', required=True)
    bench = subparsers.add_parser('benchmark')
    bench.add_argument('--scope', choices=('full', 'smoke'), default='full')
    bench.add_argument('--timing', choices=('wall', 'gpu', 'both'), default='both')
    accept = subparsers.add_parser('accuracy')
    accept.add_argument('--variant', choices=tuple(PRESET), default='xla')
    cuda = subparsers.add_parser('cuda-event')
    for command in (bench, accept, cuda):
        command.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    if args.job == 'accuracy':
        return accuracy(args.variant, args.output_dir)
    if args.job == 'cuda-event':
        return cuda_event(args.output_dir)
    arguments = [f'--timing={args.timing}', *(f'--variant={spec}' for spec in PRESET.values())]
    if args.scope == 'smoke':
        arguments.append('--smoke')
    return run_python('benchmark.py', arguments, args.output_dir)


if __name__ == '__main__':
    raise SystemExit(main())
