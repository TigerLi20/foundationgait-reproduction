#!/usr/bin/env python3
"""Extract frozen CASIA-B features on OSCAR with unchanged inference transforms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'opengait'))
sys.path.insert(0, str(ROOT / 'reproduction/foundationgait'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--mode', choices=['zeroshot', 'zeroshot013'], required=True)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('Use an OSCAR GPU allocation.')
    import numpy as np
    import torch
    import yaml
    from modeling import models
    from utils import config_loader, init_seeds, get_msg_mgr
    from evaluation.evaluator import evaluate_indoor_dataset
    from prepare import CHECKPOINTS, checkpoint_path, verify

    work = args.work.resolve()
    out = work / 'multiview/features' / args.mode
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        raise RuntimeError(f'Completed cache exists; reuse it instead of overwriting: {out}')
    ckpt = checkpoint_path(work / 'checkpoints', args.mode)
    verify(ckpt, CHECKPOINTS[args.mode])
    split = json.loads((ROOT / 'datasets/CASIA-B/CASIA-B.json').read_text())
    combined = work / 'multiview/data/CASIA-B-all-pkl'
    combined.mkdir(parents=True, exist_ok=True)
    for sid in split['TRAIN_SET'] + split['TEST_SET']:
        source = work / ('multiview/data/CASIA-B-train-pkl' if sid in split['TRAIN_SET'] else 'data/CASIA-B-pkl') / sid
        if not source.is_dir():
            raise ValueError(f'Missing subject {sid}: {source}')
        link = combined / sid
        if link.is_symlink() and link.resolve() != source.resolve():
            raise ValueError(f'Unexpected existing subject link: {link}')
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
    partition = out / 'extraction-partition.json'
    partition.write_text(json.dumps({'TRAIN_SET': [], 'TEST_SET': split['TRAIN_SET'] + split['TEST_SET']}, indent=2) + '\n')
    cfg = yaml.safe_load((work / f'configs/CASIA-B/{args.mode}.yaml').read_text())
    data = cfg['data_cfg'][0]
    data['dataset_root'] = str(combined)
    data['dataset_partition'] = str(partition)
    data['cache'] = False
    cfg['evaluator_cfg']['save_name'] = f'multiview_extract_{args.mode}'
    cfg['evaluator_cfg']['restore_hint'] = str(ckpt)
    cfg['evaluator_cfg']['restore_ckpt_strict'] = True
    cfg['evaluator_cfg']['sampler']['batch_size'] = 1
    config = out / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.distributed.init_process_group('nccl', init_method='env://')
    if torch.distributed.get_world_size() != 1 or not torch.cuda.is_available():
        raise RuntimeError('Exactly one GPU is required.')
    torch.cuda.set_device(0)
    init_seeds(0)
    get_msg_mgr().init_logger(str(out / 'logs'), True)
    cfg = config_loader(str(config))
    model = getattr(models, cfg['model_cfg']['model'])(cfg, training=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    ds = model.test_loader.dataset
    keys = list(zip(ds.label_list, ds.types_list, ds.views_list))
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate sequence keys.')
    features = None
    count = 0
    started = time.monotonic()
    with torch.inference_mode():
        for batch in model.test_loader:
            ipts = model.inputs_pretreament(batch)
            with torch.autocast('cuda', enabled=cfg['evaluator_cfg']['enable_float16']):
                result = model(ipts)['inference_feat']['embeddings']
            x = result.detach().cpu().numpy()
            if not np.isfinite(x).all() or x.shape[0] != 1:
                raise ValueError('Invalid embedding batch.')
            if features is None:
                features = np.lib.format.open_memmap(out / 'embeddings.npy', mode='w+', dtype=x.dtype,
                                                     shape=(len(keys), *x.shape[1:]))
            features[count] = x[0]
            count += 1
            if count % 500 == 0:
                print(f'{args.mode}: extracted {count}/{len(keys)} in {time.monotonic()-started:.1f}s', flush=True)
    if count != len(keys):
        raise ValueError('Metadata and feature count mismatch.')
    features.flush()
    (out / 'keys.json').write_text(json.dumps(keys) + '\n')
    mask = np.array([s in split['TEST_SET'] for s, _, _ in keys])
    metrics = evaluate_indoor_dataset({'embeddings': np.asarray(features[mask]),
                                      'labels': [k[0] for k, keep in zip(keys, mask) if keep],
                                      'types': [k[1] for k, keep in zip(keys, mask) if keep],
                                      'views': [k[2] for k, keep in zip(keys, mask) if keep]},
                                     'CASIA-B', metric='euc', cross_view_gallery=False)
    expected = {'zeroshot': [92.02, 72.94, 39.39], 'zeroshot013': [94.02, 75.46, 40.14]}[args.mode]
    for condition, target in zip(['NM', 'BG', 'CL'], expected):
        observed = float(metrics[f'scalar/test_accuracy/{condition}@R1'])
        if abs(observed - target) > 0.02:
            raise ValueError(f'Historical baseline discrepancy: {condition} {observed} versus {target}')
    report = {'mode': args.mode, 'sequences': count, 'embedding_shape': list(features.shape),
              'dtype': str(features.dtype), 'elapsed_seconds': time.monotonic()-started,
              'checkpoint_sha256': CHECKPOINTS[args.mode]['sha256'],
              'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
              'upstream_test_metrics': {k: float(v) for k, v in metrics.items()},
              'encoder_frozen': True, 'host': os.uname().nodename,
              'slurm_job_id': os.environ['SLURM_JOB_ID']}
    (out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
