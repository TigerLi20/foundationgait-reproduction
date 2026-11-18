#!/usr/bin/env python3
"""Evaluate pinned, released GaitBase checkpoints on OSCAR, without retraining."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REVISION = '4967ed67cf529f8dd4f9d10165955c3930ae7839'
SPECS = {
    'CASIA-B': {'bytes': 58540051, 'sha256': 'ff16d73d76780a1775cb4c8441ed262a9bf8836b14fad5dcec024f839c234d77',
                'targets': {'NM@R1': 97.6, 'BG@R1': 94.0, 'CL@R1': 77.4}},
    'Gait3D': {'bytes': 154419027, 'sha256': '975a60098b7fe9414a8fc7e625f83a6ac189a89ea38322f1338cd2744fb1fc96',
               'targets': {'Rank-1': 64.6}},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--dataset', choices=SPECS, required=True)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('Use an OSCAR GPU allocation.')
    import yaml
    started = time.monotonic()
    work = args.work.resolve()
    spec = SPECS[args.dataset]
    repo_path = f'{args.dataset}/Baseline/GaitBase_DA/checkpoints/GaitBase_DA-60000.pt'
    checkpoint = work / f'checkpoints/GaitBase-{args.dataset}-60000.pt'
    if not checkpoint.exists():
        url = f'https://huggingface.co/opengait/OpenGait/resolve/{REVISION}/{repo_path}'
        part = checkpoint.with_suffix('.pt.partial')
        with urllib.request.urlopen(url, timeout=120) as src, part.open('wb') as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024**2)
        with part.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if part.stat().st_size != spec['bytes'] or digest != spec['sha256']:
            raise ValueError('Downloaded GaitBase checkpoint failed size/SHA256 verification.')
        part.replace(checkpoint)
    with checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != spec['sha256'] or checkpoint.stat().st_size != spec['bytes']:
        raise ValueError('GaitBase checkpoint checksum mismatch.')
    out = work / f'multiview/benchmarks/GaitBase-{args.dataset}-{os.environ["SLURM_JOB_ID"]}'
    out.mkdir(parents=True, exist_ok=False)
    config_name = 'gaitbase_da_casiab.yaml' if args.dataset == 'CASIA-B' else 'gaitbase_da_gait3d.yaml'
    cfg = yaml.safe_load((ROOT / 'configs/gaitbase' / config_name).read_text())
    cfg['data_cfg']['dataset_root'] = str(work / f'data/{args.dataset}-pkl')
    cfg['data_cfg']['cache'] = False
    cfg['evaluator_cfg']['restore_hint'] = str(checkpoint)
    cfg['evaluator_cfg']['restore_ckpt_strict'] = True
    cfg['evaluator_cfg']['sampler']['batch_size'] = 1
    cfg['evaluator_cfg']['save_name'] = f'multiview_reference_GaitBase_{args.dataset}'
    cfg['evaluator_cfg']['eval_func'] = 'evaluate_indoor_dataset' if args.dataset == 'CASIA-B' else 'evaluate_Gait3D'
    cfg['evaluator_cfg']['cross_view_gallery'] = False
    config = out / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    reference = ['--reference', str(ROOT / 'reproduction/foundationgait/casiab_reference.json')] if args.dataset == 'CASIA-B' else []
    subprocess.run([sys.executable, str(ROOT / 'reproduction/foundationgait/prepare.py'), 'check-data',
                    '--dataset', args.dataset, '--data', cfg['data_cfg']['dataset_root'],
                    '--output', str(out / 'dataset.json'), *reference], check=True)
    with (out / 'evaluation.log').open('w') as log:
        subprocess.run([str(Path(sys.executable).parent / 'torchrun'), '--standalone', '--nnodes=1', '--nproc_per_node=1',
                        'opengait/main.py', '--cfgs', str(config), '--phase', 'test', '--log_to_file'],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    text = (out / 'evaluation.log').read_text(errors='replace')
    metrics = {}
    metric_names = ['NM@R1', 'BG@R1', 'CL@R1'] if args.dataset == 'CASIA-B' else ['Rank-1', 'Rank-5', 'mAP', 'mINP']
    for metric in metric_names:
        pattern = re.escape(metric) + r':\s*([\d.]+)%' if args.dataset == 'CASIA-B' else r"['\"]scalar/test_accuracy/" + re.escape(metric) + r"['\"]:\s*([\d.eE+-]+)"
        found = re.findall(pattern, text)
        if not found:
            raise ValueError(f'No completed {metric} metric in evaluation log.')
        metrics[metric] = float(found[-1])
    result = {'model': 'GaitBase', 'dataset': args.dataset, 'setting': 'released dataset-supervised checkpoint; no retraining here',
              'observed': metrics, 'paper_targets': spec['targets'],
              'difference_percentage_points': {key: metrics[key] - val for key, val in spec['targets'].items()},
              'checkpoint_revision': REVISION, 'checkpoint_path': repo_path, 'checkpoint_sha256': digest,
              'elapsed_seconds': time.monotonic() - started, 'job_id': os.environ['SLURM_JOB_ID'], 'host': os.uname().nodename}
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'COMPLETE').write_text('Released GaitBase checkpoint evaluation complete.\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
