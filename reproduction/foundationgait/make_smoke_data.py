#!/usr/bin/env python3
"""Make tiny synthetic inputs to exercise the real DDP evaluation entry point.

These inputs have no scientific meaning. Never report their retrieval scores
as benchmark accuracy.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', choices=['Gait3D', 'CASIA-B'], default='Gait3D')
    parser.add_argument('--modes', nargs='+', default=['zeroshot', 'zeroshot013'])
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    partition = json.loads((ROOT / f'datasets/{args.dataset}/{args.dataset}.json').read_text())
    if args.dataset == 'CASIA-B':
        subjects = partition['TEST_SET'][:2]
        conditions = [f'nm-{i:02d}' for i in range(1, 7)] + ['bg-01', 'bg-02', 'cl-01', 'cl-02']
        sequences = [(s, c, v) for s in subjects for c in conditions for v in ('000', '018')]
    else:
        subjects = partition['TEST_SET'][:12]
        probe_subject, camera, sequence = partition['PROBE_SET'][0].split('-')
        assert probe_subject in subjects
        sequences = [(s, 'synthetic_gallery', 'seq0') for s in subjects]
        sequences.append((probe_subject, camera, sequence))
    rng = np.random.default_rng(0)
    for sid, cam, seq in sequences:
        dest = output / 'data' / sid / cam / seq
        dest.mkdir(parents=True, exist_ok=True)
        frames = rng.integers(0, 2, (8, 64, 64), dtype=np.uint8) * 255
        with (dest / f'{seq}.pkl').open('wb') as stream:
            pickle.dump(frames, stream)
    split = output / 'partition.json'
    split.write_text(json.dumps({'TRAIN_SET': [], 'TEST_SET': subjects}))
    for mode in args.modes:
        cfg = yaml.safe_load((args.configs / f'{mode}.yaml').read_text())
        data = cfg['data_cfg'][0] if isinstance(cfg['data_cfg'], list) else cfg['data_cfg']
        data['dataset_root'] = str(output / 'data')
        data['dataset_partition'] = str(split)
        cfg['evaluator_cfg']['save_name'] = f'synthetic_smoke_{mode}'
        (output / f'{mode}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    (output / 'SYNTHETIC_ONLY.txt').write_text(
        'Synthetic software check only. Retrieval scores do not measure recognition accuracy.\n')
    print(f'Synthetic software-check inputs: {output}')


if __name__ == '__main__':
    main()
