"""Score available end-to-end predictions and preserve the full PXMeter JSON."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
LOCAL = ROOT / 'alphafold3/.local'
DATA = ROOT / 'data'
PDB = OUT / 'data/pdb'
records = []


def add(config, model, ref, assembly=None):
    records.append(dict(configuration=config, cif=str(model.resolve()),
                        reference_cif=str(ref.resolve()), reference_assembly=assembly))


for folder in sorted((DATA / '1125').glob('pdb_*')):
    target = folder.name[4:]
    ref = PDB / target / (target + '.cif')
    for model in sorted(folder.glob('*model_*.cif')):
        add(target + '/server', model, ref, '1')
    for model in sorted(LOCAL.glob(f'pdb-qk*/results/pdb-{target}-*/PDB_*/seed-*/*model.cif')):
        add(model.parents[2].name, model, ref, '1')

for archive in LOCAL.glob('*/**/predictions.tar.gz'):
    if not ('demo-' in str(archive) or 'flash2-topk' in str(archive)):
        continue
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name).name
            if not (member.isfile() and name.endswith('_model.cif') and 'sample-' in name):
                continue
            dest = OUT / 'extracted' / archive.parent.name / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with dest.open('wb') as f:
                    shutil.copyfileobj(tar.extractfile(member), f)
            ref = OUT / 'data/af3/demo/baseline' / name
            if not ref.exists():
                ref = OUT / 'data/af3/demo' / name
            add('demo/' + archive.parent.name, dest, ref)

for target in ('theta','beta'):
    files = list(LOCAL.glob(f'**/{target}_seed-*_sample-*_model.cif'))
    if target == 'beta':
        files += list((DATA/'af3_capture/beta_full_inference_offload').rglob('*sample-*_model.cif'))
    for model in sorted(files):
        config = str(model.relative_to(ROOT)).split('/seed-')[0]
        ref = OUT / f'data/af3/{target}' / model.name
        add(config,model,ref)

for model in sorted(LOCAL.glob('demo-ablation-smoke-results/*/model.cif')):
    ref = next(LOCAL.glob('demo-ablation-smoke-results/baseline*/model.cif'))
    add('demo/smoke/'+model.parent.name,model,ref)

for model in sorted((DATA/'af3_capture').glob('**/37aa_2JO9_seed-*_sample-*_model.cif')):
    add('2JO9/'+str(model.relative_to(DATA)).split('/37aa_2JO9/')[0],model,PDB/'2jo9/2jo9.cif')

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pxm', default='pxm')
    args = parser.parse_args()
    raw = OUT / 'raw'
    raw.mkdir(exist_ok=True)
    for i,row in enumerate(records):
        path = raw / f'{i:03}.json'
        cmd = [args.pxm,'-r',row['reference_cif'],'-m',row['cif'],'-o',str(path)]
        if row['reference_assembly']:
            cmd.extend(['--ref_assembly_id',row['reference_assembly']])
        if not path.is_file():
            with path.with_suffix('.log').open('w') as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        row['pxmeter'] = json.loads(path.read_text()) if path.is_file() else None
        print(i,row['configuration'],bool(row['pxmeter']),flush=True)
        temp = OUT/'batch_results.json.tmp'
        temp.write_text(json.dumps(records,ensure_ascii=False,indent=2))
        temp.replace(OUT/'batch_results.json')

if __name__ == '__main__':
    run()
