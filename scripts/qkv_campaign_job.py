"""Run one QKV W8A8 precision job through the project cluster job service."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
from uuid import UUID


BUCKETS = {
    '1aie': 128, '1f41': 512, '1j7d': 384, '1kln': 640, '1s1q': 256,
    '2jo9': 128, '3ahp': 384, '3von': 640, '9y18': 384,
}
CAPTURE_CASES = frozenset(('1s1q', '3von', '1kln'))
INFERENCE_MODES = {
    'bf16': ('bf16', 'bf16'),
    'qkv-w8a8': ('w8a8', 'bf16'),
    'joint': ('w8a8', 'qk-int8-fp16-pv'),
}
RELEASE_DIRECTORY = '.local/demo-ablation/release-32946d9-v1'
PDB_DIRECTORY = '.local/pdb-quant-batch-20261126/data'


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def run_af3(source, release, entry, arguments, *, capture=False):
    env = {
        **os.environ,
        'PYTHONPATH': os.pathsep.join(map(str, (source, release))),
        'JAX_PLATFORMS': 'cuda,cpu' if capture else 'cuda',
        'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
        'PYTHONUNBUFFERED': '1',
    }
    subprocess.run(
        [str(release / '.venv/bin/python'), '-B', str(source / entry), *arguments],
        cwd=release, env=env, check=True,
    )


def capture_case(args, source, release, prepared, weights, output):
    raw = output / 'capture'
    run_af3(source, release, 'scripts/capture_qkv_w8a8.py', [
        f'--case={args.case}', f'--json-path={prepared}', f'--model-dir={weights}',
        f'--output-dir={raw}',
    ], capture=True)
    manifest = raw / 'manifest.json'
    document = json.loads(manifest.read_text(encoding='utf-8'))
    if document['case'].casefold() != args.case or document['bucket'] != BUCKETS[args.case]:
        raise ValueError('Capture manifest has the wrong case or bucket')
    expected_event_count = 3 * 3 * 2 * (BUCKETS[args.case] // 128)
    if len(document['events']) != expected_event_count:
        raise ValueError(f'Expected {expected_event_count} capture chunks')
    write_json(output / 'run_summary.json', {
        'stage': 'capture', 'case': args.case, 'events': expected_event_count,
        'checkpoint_sha256': document['checkpoint_sha256'],
        'manifest': str(manifest), 'manifest_sha256': sha256(manifest),
    })


def replay_case(args, source, release, output):
    if args.capture_run is None:
        raise ValueError('Replay requires the successful capture run ID')
    capture_id = str(UUID(args.capture_run))
    project = Path.cwd()
    run = project / '.cluster-mcp' / 'runs' / capture_id
    summary = json.loads((run / 'artifacts/run_summary.json').read_text(encoding='utf-8'))
    manifest = run / 'output/capture/manifest.json'
    if (summary.get('stage') != 'capture' or summary.get('case') != args.case
            or summary.get('manifest_sha256') != sha256(manifest)):
        raise ValueError('Capture identity or manifest hash does not match')
    destination = output / 'replay'
    run_af3(source, release, 'tests/triattn/replay_qkv_w8a8.py', [
        f'--manifest={manifest}', f'--output-dir={destination}', '--implementation=triton',
    ])
    report_path, = (destination / 'reports').glob('*.json.gz')
    with gzip.open(report_path, 'rt', encoding='utf-8') as stream:
        report = json.load(stream)
    if report.get('integrity', {}).get('status') != 'passed':
        raise ValueError('Single-operator replay did not pass integrity checks')
    report.update(stage='replay', case=args.case, capture_run=capture_id)
    with tarfile.open(output / 'replay.tar.gz', 'w:gz', compresslevel=1) as archive:
        for artifact in sorted(destination.rglob('*')):
            if artifact.is_file():
                archive.add(artifact, arcname=artifact.relative_to(destination).as_posix())
    write_json(output / 'run_summary.json', report)


def inference_case(args, source, release, prepared, weights, output):
    document = json.loads(prepared.read_text(encoding='utf-8'))
    seed, = document['modelSeeds']
    predictions = output / 'predictions'
    worker = output / 'worker.json'
    projection, attention = INFERENCE_MODES[args.stage]
    run_af3(source, release, 'scripts/run_af3_qkv_w8a8.py', [
        f'--qkv-projection={projection}', f'--attention-mode={attention}', f'--report={worker}', '--',
        f'--json_path={prepared}', f'--model_dir={weights}', f'--output_dir={predictions}',
        '--run_data_pipeline=false', '--run_inference=true', '--jax_backend=gpu',
        '--flash_attention_implementation=triton', f'--buckets={BUCKETS[args.case]}',
        '--num_recycles=10', '--num_diffusion_samples=5',
    ])
    paths = {}
    for path in predictions.glob('*/seed-*_sample-*'):
        match = re.fullmatch(r'seed-(\d+)_sample-(\d+)', path.name)
        if match is None or not path.is_dir():
            raise ValueError(f'Unexpected sample directory: {path}')
        key = tuple(map(int, match.groups()))
        if key in paths:
            raise ValueError(f'Duplicate sample: {key}')
        paths[key] = path
    expected = {(seed, sample) for sample in range(5)}
    if paths.keys() != expected:
        raise ValueError(f'Sample coverage differs: {sorted(paths)} versus {sorted(expected)}')
    samples = []
    with tarfile.open(output / 'predictions.tar.gz', 'w:gz', compresslevel=1) as archive:
        for (seed, sample), directory in sorted(paths.items()):
            model, = directory.glob('*_model.cif')
            confidence, = directory.glob('*_summary_confidences.json')
            for path in (model, confidence):
                archive.add(path, arcname=f'{directory.name}/{path.name}')
            samples.append({'seed': seed, 'sample': sample, 'model_sha256': sha256(model)})
    report = json.loads(worker.read_text(encoding='utf-8'))
    report.update(
        case=args.case, configuration=args.stage, samples=samples,
        prepared_sha256=sha256(prepared), bucket=BUCKETS[args.case],
        checkpoint_sha256=sha256(weights / 'af3.bin'), release=RELEASE_DIRECTORY,
        num_recycles=10, num_diffusion_samples=5, flash_attention_implementation='triton',
    )
    write_json(output / 'run_summary.json', report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=sorted(BUCKETS), required=True)
    parser.add_argument('--stage', choices=('capture', 'replay', *INFERENCE_MODES), required=True)
    parser.add_argument('--capture-run')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.stage in ('capture', 'replay') and args.case not in CAPTURE_CASES:
        parser.error(f'{args.case} is outside the supplemental capture set')
    if args.stage != 'replay' and args.capture_run is not None:
        parser.error('--capture-run is only used for replay')

    project = Path.cwd()
    source = Path(__file__).resolve().parents[1]
    release = (project / RELEASE_DIRECTORY).resolve(strict=True)
    prepared = (project / PDB_DIRECTORY / args.case / 'input.json').resolve(strict=True)
    weights = (release / 'model').resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    if args.stage == 'capture':
        capture_case(args, source, release, prepared, weights, output)
    elif args.stage == 'replay':
        replay_case(args, source, release, output)
    else:
        inference_case(args, source, release, prepared, weights, output)


if __name__ == '__main__':
    main()
