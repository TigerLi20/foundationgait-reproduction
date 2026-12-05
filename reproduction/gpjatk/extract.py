"""Strict frozen FoundationGait inference on GPJATK; never fit on extraction data."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--mode', choices=['zeroshot', 'zeroshot013'], required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use an OSCAR GPU allocation.')
    import numpy as np
    import torch
    import yaml
    from modeling import models
    from utils import config_loader, init_seeds, get_msg_mgr
    from prepare import CHECKPOINTS, checkpoint_path, verify
    root = args.work / 'gpjatk'
    prepared = json.loads((root / 'prepared.json').read_text())
    if not prepared['ready_for_extraction']:
        raise ValueError('Dataset preparation not complete.')
    protocol_path = root / 'locked-protocol.json'
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if protocol_hash != prepared['protocol_sha256']:
        raise ValueError('Protocol changed after preprocessing lock.')
    out = root / ('pilot' if args.pilot else 'features') / args.mode
    out.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        import cv2
        import pickle
        canvas = np.zeros((4 * 84, 3 * 64 + 48), dtype=np.uint8)
        for row, camera in enumerate(['c1', 'c2', 'c3', 'c4']):
            record = next(r for r in prepared['records'] if r['subject'] == prepared['subjects'][0]
                          and r['take'] == 's01' and r['view'] == camera)
            with open(record['pkl'], 'rb') as stream:
                sequence = pickle.load(stream)
            cv2.putText(canvas, camera, (2, row * 84 + 35), cv2.FONT_HERSHEY_SIMPLEX, .4, 255, 1)
            for col, frame in enumerate([len(sequence)//4, len(sequence)//2, 3*len(sequence)//4]):
                canvas[row*84:row*84+64, 48+col*64:48+(col+1)*64] = sequence[frame]
        cv2.imwrite(str(out / 'preprocessed-preview.png'), canvas)
    manifest = out / 'manifest.json'
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old['protocol_sha256'] != protocol_hash or old['checkpoint_sha256'] != CHECKPOINTS[args.mode]['sha256']:
            raise ValueError('Existing cache belongs to different protocol or checkpoint.')
        print(f'Reusing completed cache: {out}', flush=True)
        return
    checkpoint = checkpoint_path(args.work / 'checkpoints', args.mode)
    verify(checkpoint, CHECKPOINTS[args.mode])
    cfg = yaml.safe_load((args.work / 'configs/CASIA-B' / f'{args.mode}.yaml').read_text())
    data = cfg['data_cfg'][0]
    data.update(dataset_name='GPJATK', test_dataset_name='GPJATK', dataset_root=str(root / 'data-pkl'),
                dataset_partition=str(root / 'extraction-partition.json'), cache=False, num_workers=1)
    cfg['evaluator_cfg'].update(save_name='gpjatk_' + args.mode,
                               restore_hint=str(checkpoint), restore_ckpt_strict=True)
    cfg['evaluator_cfg']['sampler']['batch_size'] = 1
    config_path = out / 'config.yaml'
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.distributed.init_process_group('nccl', init_method='env://')
    if torch.distributed.get_world_size() != 1:
        raise ValueError('Exactly one GPU required.')
    torch.cuda.set_device(0)
    init_seeds(0)
    get_msg_mgr().init_logger(str(out / 'logs'), True)
    cfg = config_loader(str(config_path))
    model = getattr(models, cfg['model_cfg']['model'])(cfg, training=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    ds = model.test_loader.dataset
    keys = list(zip(ds.label_list, ds.types_list, ds.views_list))
    metadata = {(r['subject'], r['take'], r['view']): r for r in prepared['records']}
    if len(keys) != len(set(keys)) or set(keys) != set(metadata):
        raise ValueError('Data loader and validated metadata disagree.')
    if args.pilot:
        keys = keys[:8]
    started = time.monotonic()
    features = None
    with torch.inference_mode():
        for index, batch in enumerate(model.test_loader):
            if index >= len(keys):
                break
            inputs = model.inputs_pretreament(batch)
            with torch.autocast('cuda', enabled=cfg['evaluator_cfg']['enable_float16']):
                result = model(inputs)['inference_feat']['embeddings']
            x = result.detach().cpu().numpy()
            if not np.isfinite(x).all() or len(x) != 1:
                raise ValueError('Invalid embedding.')
            if features is None:
                features = np.lib.format.open_memmap(out / 'embeddings.npy', mode='w+',
                    dtype=x.dtype, shape=(len(keys), *x.shape[1:]))
            features[index] = x[0]
            if (index + 1) % 50 == 0:
                print(f'{args.mode}: extracted {index+1}/{len(keys)} in {time.monotonic()-started:.1f}s', flush=True)
    if features is None or index + 1 < len(keys):
        raise ValueError('Incomplete extraction.')
    features.flush()
    np.save(out / 'quality.npy', np.asarray([metadata[k]['quality'] for k in keys], dtype=np.float32))
    (out / 'keys.json').write_text(json.dumps(keys) + '\n')
    report = {'mode': args.mode, 'pilot_only': args.pilot, 'encoder_frozen': True,
              'sequences': len(keys), 'embedding_shape': list(features.shape), 'dtype': str(features.dtype),
              'protocol_sha256': protocol_hash, 'checkpoint_sha256': CHECKPOINTS[args.mode]['sha256'],
              'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
              'source_sha256': prepared['source_sha256'], 'elapsed_seconds': time.monotonic() - started,
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'host': os.uname().nodename}
    manifest.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
