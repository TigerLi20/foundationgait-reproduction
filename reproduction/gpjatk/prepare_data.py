"""Extract and preprocess synchronized GPJATK silhouettes with upstream OpenGait."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import pickle
import re
import sys
import time
import zlib
import gc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'datasets'))


def prepare_group(item):
    key, paths, output, checks = item
    import cv2
    import numpy as np
    from pretreatment import imgs2pickle
    cv2.setNumThreads(1)
    areas, borders, ious, previous = [], [], [], None
    shapes = set()
    for path in paths:
        payload = Path(path).read_bytes()
        expected = checks[path]
        if len(payload) != expected['bytes'] or zlib.crc32(payload) != expected['crc32']:
            raise ValueError(f'Extracted PNG size/CRC mismatch: {path}')
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or image.dtype != np.uint8:
            raise ValueError(f'Cannot read uint8 silhouette: {path}')
        shapes.add(tuple(image.shape))
        mask = image > 0
        area = mask.sum()
        areas.append(float(mask.mean()))
        boundary = np.zeros_like(mask)
        boundary[0] = boundary[-1] = True
        boundary[:, 0] = boundary[:, -1] = True
        borders.append(float((mask & boundary).sum() / max(1, area)))
        if previous is not None:
            ious.append(float((previous & mask).sum() / max(1, (previous | mask).sum())))
        previous = mask
    imgs2pickle((key, [Path(p) for p in paths]), Path(output), img_size=64)
    path = Path(output).joinpath(*key, key[-1] + '.pkl')
    if not path.exists():
        raise ValueError(f'No valid preprocessed frames for {key}')
    with path.open('rb') as stream:
        processed = pickle.load(stream)
    if processed.dtype != np.uint8 or processed.ndim != 3 or processed.shape[1:] != (64, 64):
        raise ValueError(f'Unexpected preprocessed shape: {key}, {processed.shape}')
    if len(processed) < 5 or not np.isfinite(processed).all():
        raise ValueError(f'Invalid preprocessed sequence: {key}')
    mean_area = float(np.mean(areas))
    quality = [float(np.log1p(len(paths))), mean_area,
               float(np.mean(np.asarray(areas) == 0)), float(np.mean(borders)),
               float(np.mean(ious)) if ious else 0.,
               float(np.std(areas) / max(mean_area, 1e-6))]
    return {'subject': key[0], 'take': key[1], 'view': key[2],
            'raw_frames': len(paths), 'processed_frames': len(processed),
            'raw_shapes': sorted(shapes), 'quality': quality, 'pkl': str(path),
            'frame_numbers': [int(Path(p).stem) for p in paths]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--reuse-extracted', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use a Slurm CPU allocation.')
    root = args.work / 'gpjatk'
    if (root / 'prepared.json').exists():
        print('Completed preparation exists; reuse it.', flush=True)
        return
    source = json.loads((root / 'source.json').read_text())
    if source.get('verified') is not True:
        raise ValueError('Need a checksum-verified source archive.')
    names = json.loads((root / 'archive-members.json').read_text())
    selected = [n for n in names if '/Silhouettes/' in n and n.endswith('.png')]
    selected_set = set(selected)
    import py7zr
    with py7zr.SevenZipFile(root / 'GPJATK.7z') as packed:
        checks = {str(root / 'raw' / item.filename): {'bytes': item.uncompressed, 'crc32': item.crc32}
                  for item in packed.list() if item.filename in selected_set}
        if not args.reuse_extracted:
            packed.extract(path=root / 'raw', targets=selected)
    del packed
    gc.collect()
    if len(checks) != len(selected) or any(c['crc32'] is None for c in checks.values()):
        raise ValueError('Every silhouette PNG must have an archive CRC.')
    print(f'Validating {len(selected)} extracted PNGs against archive sizes/CRCs.', flush=True)
    groups = {}
    for name in selected:
        match = re.fullmatch(r'Sequences/p(\d+)s(\d+)/Silhouettes/(c[1-4])/(\d+)\.png', name)
        if not match:
            raise ValueError(f'Unexpected silhouette member: {name}')
        sid, take, camera, frame = match.groups()
        key = (f'{int(sid):03d}', f's{int(take):02d}', camera)
        groups.setdefault(key, []).append(str(root / 'raw' / name))
    if len(groups) != 664:
        raise ValueError(f'Expected 664 camera sequences, found {len(groups)}.')
    for key, paths in groups.items():
        paths.sort(key=lambda p: int(Path(p).stem))
        numbers = [int(Path(p).stem) for p in paths]
        if len(set(numbers)) != len(numbers):
            raise ValueError(f'Duplicate frame numbers in {key}')
    output = root / 'data-pkl'
    started = time.monotonic()
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(prepare_group, [(key, paths, str(output), {p: checks[p] for p in paths})
                                               for key, paths in sorted(groups.items())]):
            records.append(record)
            if len(records) % 50 == 0:
                print(f'Preprocessed {len(records)}/{len(groups)} camera sequences.', flush=True)
    subjects = sorted({r['subject'] for r in records})
    if len(subjects) != 32:
        raise ValueError('Expected 32 subjects.')
    grouped = {}
    for record in records:
        grouped.setdefault((record['subject'], record['take']), []).append(record)
    if len(grouped) != 166 or any(len(g) != 4 for g in grouped.values()):
        raise ValueError('Each of the 166 walking takes must have four cameras.')
    for key, group in grouped.items():
        if {r['view'] for r in group} != {'c1', 'c2', 'c3', 'c4'}:
            raise ValueError(f'Camera coverage mismatch: {key}')
    # Each subject receives an out-of-fold test assignment. Gallery contains all
    # 32 subjects at test time; fitting/validation galleries use only their split.
    ordered = sorted(subjects, key=lambda s: hashlib.sha256(('GPJATK-20261204:' + s).encode()).hexdigest())
    folds = []
    for fold in range(4):
        test = ordered[fold * 8:(fold + 1) * 8]
        remaining = [s for s in ordered if s not in test]
        validation = sorted(remaining, key=lambda s: hashlib.sha256((f'validation-{fold}:' + s).encode()).hexdigest())[:6]
        fitting = [s for s in remaining if s not in validation]
        folds.append({'fold': fold, 'fit': fitting, 'validation': validation, 'test': test})
    configs = {str(k): [{'gallery': gallery, 'probes': list(probes)}
                       for gallery in ('c1', 'c2', 'c3', 'c4')
                       for probes in itertools.combinations([v for v in ('c1', 'c2', 'c3', 'c4') if v != gallery], k)]
               for k in (1, 2, 3)}
    protocol = {'dataset': 'GPJATK', 'source_sha256': source['sha256'], 'encoder_frozen': True,
                'folds': folds, 'gallery_take': 's01', 'probe_takes': [f's{i:02d}' for i in range(2, 11)],
                'conditions': {'normal': ['s02', 's03', 's04'], 'clothes': ['s05', 's06', 's07', 's08'], 'bag': ['s09', 's10']},
                'camera_configurations': configs, 'training_seeds': [1, 2, 3],
                'training_steps': 500, 'validation_every': 50,
                'fixed_learning_rate': 0.01, 'adaptive_learning_rate': 0.001,
                'margin': 0.2, 'logit_penalty': 0.01,
                'selection_metric': 'mean of normal/clothes/bag validation Rank-1 where condition has probes',
                'validation_gallery': 'validation identities only', 'fitting_gallery': 'fitting identities only',
                'test_gallery': 'all 32 enrolled identities, fixed for every fold and method',
                'distance': 'float32 mean Euclidean distance over body parts',
                'coverage': 'all four raw camera streams exist; compare methods on identical complete query groups',
                'frame_budget': 'full preprocessed sequence per camera; no matched total frame-budget control',
                'bootstrap': '2000 probe-subject cluster draws, gallery and fitted heads fixed; omit draws with empty condition',
                'source_preprocessing': 'unchanged upstream datasets/pretreatment.py imgs2pickle, 64x64 then model crop to 64x44',
                'same_walk_provenance': 'official GPJATK describes each sequence as four synchronized camera streams; group by pXsY',
                'nominal_sync_frame_ranges_equal': all(len({tuple(r['frame_numbers']) for r in g}) == 1 for g in grouped.values()),
                'locked_before_feature_extraction': True}
    (root / 'locked-protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (root / 'extraction-partition.json').write_text(json.dumps({'TRAIN_SET': [], 'TEST_SET': subjects}) + '\n')
    report = {'subjects': subjects, 'walking_takes': len(grouped), 'camera_sequences': len(records),
              'source_sha256': source['sha256'], 'records': records,
              'preprocessing_elapsed_seconds': time.monotonic() - started,
              'preprocessing_source_sha256': hashlib.sha256((ROOT / 'datasets/pretreatment.py').read_bytes()).hexdigest(),
              'protocol_sha256': hashlib.sha256((root / 'locked-protocol.json').read_bytes()).hexdigest(),
              'all_silhouette_png_crcs_verified': True,
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'ready_for_extraction': True}
    (root / 'prepared.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
