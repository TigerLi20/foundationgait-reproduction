#!/usr/bin/env python3
"""Prepare and audit evaluation of the released FoundationGait checkpoints."""
import argparse
import hashlib
import json
import pickle
import re
import shutil
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISION = '4967ed67cf529f8dd4f9d10165955c3930ae7839'
CHECKPOINTS = {
    'finetuned': {
        'path': 'FoundationGait/Gait3D/0.03B/1_FoundationGait_Scaling_L1484_C21_B1284_Stage1of1_5k_wd0-04000.pt',
        'size': 679053963,
        'sha256': '19a72b1685de99282e93178e3f45ae98f88224092de326248f4dcb10f74b897a',
        'targets': {'Rank-1': 77.7, 'Rank-5': 89.6, 'mAP': 71.1},
    },
    'zeroshot': {
        'path': 'FoundationGait/pretraining/0.03B/FoundationGait_Scaling_L1484_C8421.pt',
        'size': 790286603,
        'sha256': '8a6c19d34eedb22918a522387b193017c1e6173864efc4bdd0970f65b1f59fe9',
        'targets': {'Rank-1': 41.1, 'Rank-5': 59.0},
    },
    'zeroshot013': {
        'path': 'FoundationGait/pretraining/0.13B/FoundationGait_Scaling_L143216_C8421.pt',
        'size': 1981415821,
        'sha256': '5dee7955a3ffed583447181a2408f943f81ecdffe5d848249679a2738b52ab2e',
        'targets': {'Rank-1': 48.0, 'Rank-5': 66.5},
    },
}
CASIAB_TARGETS = {
    'zeroshot': {'NM@R1': 92.0, 'BG@R1': 72.9, 'CL@R1': 39.4},
    'zeroshot013': {'NM@R1': 94.0, 'BG@R1': 75.4, 'CL@R1': 40.2},
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_path(directory, mode):
    return directory / Path(CHECKPOINTS[mode]['path']).name


def verify(path, spec):
    if not path.is_file() or path.stat().st_size != spec['size']:
        raise ValueError(f'Missing checkpoint or incorrect size: {path}')
    if digest(path) != spec['sha256']:
        raise ValueError(f'Checkpoint SHA256 mismatch: {path}')


def download(args):
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        spec = CHECKPOINTS[mode]
        path = checkpoint_path(args.checkpoints, mode)
        if not path.exists():
            if shutil.disk_usage(args.checkpoints).free < spec['size'] + 1024**3:
                raise ValueError('Need checkpoint size plus 1 GiB of free space.')
            url = f'https://huggingface.co/opengait/OpenGait/resolve/{REVISION}/{spec["path"]}'
            temporary = path.with_suffix('.pt.partial')
            print(f'Downloading {mode}: {url}', flush=True)
            with urllib.request.urlopen(url, timeout=120) as src, temporary.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            verify(temporary, spec)
            temporary.replace(path)
        verify(path, spec)
        print(f'Verified {mode}: {path}', flush=True)
    (args.checkpoints / 'manifest.json').write_text(json.dumps({
        'repository': 'opengait/OpenGait', 'revision': REVISION,
        'checkpoints': CHECKPOINTS,
    }, indent=2) + '\n')


def configure(args):
    import yaml
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        if args.dataset == 'CASIA-B' and mode == 'finetuned':
            raise ValueError('The Gait3D fine-tuned checkpoint is outside the CASIA-B Table 3 experiment.')
        source = ('finetune_gait3d_0.03B.yaml' if mode == 'finetuned'
                  else f'pretrain_foundationgait_{"0.13B" if mode == "zeroshot013" else "0.03B"}.yaml')
        cfg = yaml.safe_load((ROOT / 'configs/foundationgait' / source).read_text())
        if mode != 'finetuned':
            # MultiDatasets expects a list and evaluates its first dataset.
            cfg['data_cfg'] = [next(d for d in cfg['data_cfg'] if d['dataset_name'] == args.dataset)]
            data = cfg['data_cfg'][0]
        else:
            data = cfg['data_cfg']
        data['dataset_root'] = str(args.data)
        data['cache'] = False
        data.pop('train_data_preload', None)
        cfg['evaluator_cfg']['eval_func'] = ('evaluate_indoor_dataset' if args.dataset == 'CASIA-B' else 'evaluate_Gait3D')
        cfg['evaluator_cfg']['cross_view_gallery'] = False
        cfg['evaluator_cfg']['restore_hint'] = str(checkpoint_path(args.checkpoints, mode))
        cfg['evaluator_cfg']['restore_ckpt_strict'] = True
        cfg['evaluator_cfg']['sampler']['batch_size'] = 1
        cfg['evaluator_cfg']['save_name'] = f'reproduce_foundationgait_{args.dataset}_{mode}'
        cfg['trainer_cfg']['restore_hint'] = 0
        cfg['trainer_cfg']['with_test'] = False
        cfg['trainer_cfg']['find_unused_parameters'] = False
        target = args.output / f'{mode}.yaml'
        target.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(target)


def check_data(args):
    import numpy as np
    if not args.data.is_dir():
        raise ValueError(f'Processed dataset directory does not exist: {args.data}')
    partition = json.loads((ROOT / f'datasets/{args.dataset}/{args.dataset}.json').read_text())
    expected_ids = set(partition['TEST_SET'])
    probes = set(partition.get('PROBE_SET', []))
    found, counts, errors, frame_count = set(), {}, [], 0
    for subject in sorted(expected_ids):
        directory = args.data / subject
        if not directory.is_dir():
            errors.append(f'Missing test subject {subject}')
            continue
        for sequence in sorted(directory.glob('*/*')):
            if not sequence.is_dir():
                continue
            files = sorted(sequence.iterdir())
            if len(files) != 1 or files[0].suffix != '.pkl':
                errors.append(f'Expected one silhouette pickle in {sequence}')
                continue
            with files[0].open('rb') as stream:
                frames = pickle.load(stream)
            if not isinstance(frames, np.ndarray) or frames.ndim != 3 or frames.shape[1:] != (64, 64) or frames.dtype != np.uint8 or len(frames) == 0:
                errors.append(f'Invalid silhouette array: {files[0]}')
                continue
            key = '-'.join((subject, sequence.parent.name, sequence.name))
            found.add(key)
            frame_count += len(frames)
            counts[subject] = counts.get(subject, 0) + 1
    if args.dataset == 'CASIA-B':
        views = [f'{v:03d}' for v in range(0, 181, 18)]
        conditions = [f'nm-{i:02d}' for i in range(1, 7)] + ['bg-01', 'bg-02', 'cl-01', 'cl-02']
        expected = {f'{s}-{c}-{v}' for s in expected_ids for c in conditions for v in views}
        absent = expected - found
        reference = json.loads(args.reference.read_text()) if args.reference else {}
        allowed = {'-'.join(p) for p in reference.get('processed_missing_sequences', [])}
        errors.extend(f'Missing test sequence {p}' for p in sorted(absent - allowed))
        errors.extend(f'Audited absent sequence unexpectedly present: {p}' for p in sorted(allowed - absent))
        errors.extend(f'Unexpected test sequence {p}' for p in sorted(found - expected))
        probes = {f'{s}-{c}-{v}' for s in expected_ids for c in conditions
                  for v in views if c not in ('nm-01', 'nm-02', 'nm-03', 'nm-04')}
        total = 5500 - len(allowed)
        if reference and frame_count != reference['processed_test_frames']:
            errors.append(f'Expected {reference["processed_test_frames"]} processed test frames, found {frame_count}')
    else:
        errors.extend(f'Missing probe {p}' for p in sorted(probes - found))
        gallery_ids = {k.split('-')[0] for k in found - probes}
        errors.extend(f'No gallery for subject {s}' for s in expected_ids - gallery_ids)
        total = 6369
    if len(found) != total:
        errors.append(f'Expected {total} test sequences from paper Table 1, found {len(found)}')
    report = {'dataset': args.dataset, 'subjects': len(counts), 'sequences': len(found), 'frames': frame_count,
              'probes': len(found & probes), 'gallery': len(found - probes), 'errors': errors}
    if args.dataset == 'CASIA-B':
        report['nominal_sequences'] = 5500
        report['absent_nominal_sequences'] = sorted(absent)
        report['reference'] = str(args.reference) if args.reference else None
        report['source_limitation'] = 'Audited public mirror; authors dataset equivalence still requires provenance confirmation.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if errors:
        raise ValueError('Dataset validation failed; see the JSON report.')


def report(args):
    log = args.log.read_text(errors='replace')
    if args.dataset == 'CASIA-B' and args.mode not in CASIAB_TARGETS:
        raise ValueError('No CASIA-B Table 3 target for the fine-tuned Gait3D checkpoint.')
    targets = CASIAB_TARGETS[args.mode] if args.dataset == 'CASIA-B' else CHECKPOINTS[args.mode]['targets']
    observed = {}
    for metric in targets:
        pattern = (re.escape(metric) + r':\s*([\d.]+)%' if args.dataset == 'CASIA-B' else
                   r"['\"]scalar/test_accuracy/" + re.escape(metric) + r"['\"]:\s*([\d.eE+-]+)")
        values = re.findall(pattern, log)
        if not values:
            raise ValueError(f'No completed evaluation result for {metric} in {args.log}')
        observed[metric] = float(values[-1])
    result = {'dataset': args.dataset, 'mode': args.mode, 'observed': observed,
              'paper_targets': targets,
              'difference_percentage_points': {
                  k: observed[k] - v for k, v in targets.items()},
              'interpretation': 'Differences are reported, not automatically declared a reproduction success.'}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('download')
    p.add_argument('--checkpoints', type=Path, required=True)
    p.add_argument('--modes', nargs='+', choices=CHECKPOINTS, default=['zeroshot', 'zeroshot013'])
    p.set_defaults(func=download)
    p = commands.add_parser('configure')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoints', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=['Gait3D', 'CASIA-B'], default='Gait3D')
    p.add_argument('--modes', nargs='+', choices=CHECKPOINTS, default=['zeroshot', 'zeroshot013'])
    p.set_defaults(func=configure)
    p = commands.add_parser('check-data')
    p.add_argument('--reference', type=Path)
    p.add_argument('--dataset', choices=['Gait3D', 'CASIA-B'], default='Gait3D')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(func=check_data)
    p = commands.add_parser('report')
    p.add_argument('--dataset', choices=['Gait3D', 'CASIA-B'], default='Gait3D')
    p.add_argument('--mode', choices=CHECKPOINTS, required=True)
    p.add_argument('--log', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(func=report)
    args = parser.parse_args()
    for key in ('data', 'checkpoints', 'output', 'log'):
        if hasattr(args, key):
            setattr(args, key, getattr(args, key).expanduser().resolve())
    try:
        args.func(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
