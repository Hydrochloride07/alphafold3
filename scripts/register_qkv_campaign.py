"""Register the experiment-only templates and authorized per-case GPU limits."""

import argparse
import json
import os
from pathlib import Path
import tempfile
from uuid import UUID

from qkv_campaign_job import BUCKETS, CAPTURE_CASES, INFERENCE_MODES


PREFIX = 'af3-qkv-w8a8'
LIMITS = {case: 3000 if case in {'3von', '1kln'} else 1200 for case in BUCKETS}
OLD_LIMIT = '''        if type(duration) is not int or not 1 <= duration <= max_seconds:
'''


def template_name(case, stage):
    return f'{PREFIX}-{case}-{stage}'


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                    prefix=f'.{path.name}.', delete=False) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o600)
    os.replace(temporary, path)


def make_templates(entry, replay):
    templates = {}
    for case, seconds in LIMITS.items():
        stages = ['inference']
        if case in CAPTURE_CASES:
            stages.append('capture')
        if case in replay:
            stages.append('replay')
        for stage in stages:
            args = [f'--case={case}']
            artifacts = {'summary': 'run_summary.json'}
            parameters = {}
            if stage == 'inference':
                artifacts['predictions'] = 'predictions.tar.gz'
                parameters['stage'] = {'choices': list(INFERENCE_MODES), 'default': 'bf16'}
            else:
                args.append(f'--stage={stage}')
            if stage == 'replay':
                args.append(f'--capture-run={replay[case]}')
                artifacts['replay'] = 'replay.tar.gz'
            templates[template_name(case, stage)] = {
                'description': f'QKV W8A8 {stage} for {case.upper()}',
                'entry': entry,
                'args': args,
                'parameters': parameters,
                'resources': {'i1': {'seconds': seconds, 'min_free_mib': 73728}},
                'artifacts': artifacts,
            }
    return templates


def register(project, entry, replay):
    entry = entry.resolve(strict=True)
    entry_relative = entry.relative_to(project).as_posix()
    scheduler = project / 'tools/slurm_mcp/cluster.py'
    catalog = project / 'tools/slurm_mcp/templates.json'
    old_scheduler = scheduler.read_text(encoding='utf-8')
    old_catalog = catalog.read_text(encoding='utf-8')
    templates = json.loads(old_catalog)
    limits = {
        template_name(case, stage): seconds
        for case, seconds in LIMITS.items()
        for stage in (('inference', 'capture', 'replay') if case in CAPTURE_CASES else ('inference',))
    }
    marker = f'        # {PREFIX}: maximum duration for exact template and entry matches.\n'
    guard = (
        marker + f'        qkv_limits = {limits!r}\n'
        f'        if backend == "i1" and spec["entry"] == {entry_relative!r} and template in qkv_limits:\n'
        '            max_seconds = qkv_limits[template]\n'
    )
    if marker in old_scheduler:
        if guard not in old_scheduler:
            raise ValueError('An incompatible QKV limit block is already installed')
        new_scheduler = old_scheduler
    elif old_scheduler.count(OLD_LIMIT) == 1:
        new_scheduler = old_scheduler.replace(OLD_LIMIT, guard + OLD_LIMIT)
    else:
        raise ValueError('Unsupported scheduler version')
    compile(new_scheduler, str(scheduler), 'exec')

    additions = make_templates(entry_relative, replay)
    for name, template in additions.items():
        existing = templates.get(name)
        if existing is not None and existing != template:
            if not name.endswith('-replay') or existing.get('entry') != entry_relative:
                raise ValueError(f'Template name already in use: {name}')
        templates[name] = template
    backups = entry.parents[2] / 'scheduler-backup'
    backups.mkdir(exist_ok=True)
    for path, contents in ((scheduler, old_scheduler), (catalog, old_catalog)):
        backup = backups / path.name
        if not backup.exists():
            atomic_write(backup, contents)
    if new_scheduler != old_scheduler:
        atomic_write(scheduler, new_scheduler)
    atomic_write(catalog, json.dumps(templates, indent=2, ensure_ascii=False) + '\n')
    return additions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--capture', action='append', default=[], metavar='CASE=UUID')
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    captures = {}
    for item in args.capture:
        case, raw_id = item.split('=', 1)
        if case not in CAPTURE_CASES or case in captures:
            parser.error(f'Unexpected or duplicate capture case: {case}')
        capture_id = str(UUID(raw_id))
        summary_path = project / '.cluster-mcp/runs' / capture_id / 'artifacts/run_summary.json'
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if summary.get('stage') != 'capture' or summary.get('case') != case:
            parser.error(f'Capture artifact does not match case {case}')
        captures[case] = capture_id
    entry = Path(__file__).with_name('qkv_campaign_job.py')
    additions = register(project, entry, captures)
    print(json.dumps({name: spec['resources']['i1']['seconds'] for name, spec in additions.items()}))


if __name__ == '__main__':
    main()
