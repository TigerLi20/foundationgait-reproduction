#!/usr/bin/env python3
"""Prepare CASIA-B training subjects on an OSCAR compute node only."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('Run on an allocated OSCAR compute node.')
    work = args.work.resolve()
    archive = work / 'downloads/CASIA-B-yeeandres-v1.zip'
    reference = json.loads((ROOT / 'reproduction/foundationgait/casiab_reference.json').read_text())
    digest = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
    if digest != reference['raw_archive_sha256']:
        raise ValueError('CASIA-B source checksum differs from the audited reference.')
    subjects = {f'{i:03d}' for i in range(1, 75)}
    counts = Counter()
    output = work / 'multiview/data/CASIA-B-train-pkl'
    with tempfile.TemporaryDirectory(prefix='multiview-casiab-', dir=os.environ.get('TMPDIR', '/tmp')) as tmp:
        raw = Path(tmp) / 'raw'
        with zipfile.ZipFile(archive) as src:
            for entry in src.infolist():
                parts = PurePosixPath(entry.filename).parts
                if entry.is_dir() or len(parts) < 4 or parts[-4] not in subjects:
                    continue
                sid, take, view, frame = parts[-4:]
                if not re.fullmatch(r'(nm-0[1-6]|bg-0[12]|cl-0[12])', take):
                    raise ValueError(entry.filename)
                if view not in {f'{v:03d}' for v in range(0, 181, 18)}:
                    raise ValueError(entry.filename)
                if not re.fullmatch(re.escape(f'{sid}-{take}-{view}-') + r'\d+\.png', frame):
                    raise ValueError(entry.filename)
                dest = raw / sid / take / view / frame
                dest.parent.mkdir(parents=True, exist_ok=True)
                with src.open(entry) as inp, dest.open('wb') as out:
                    shutil.copyfileobj(inp, out)
                counts[(sid, take, view)] += 1
        print(f'Extracted {sum(counts.values())} training frames in {len(counts)} sequences.', flush=True)
        subprocess.run([sys.executable, str(ROOT / 'datasets/pretreatment.py'),
                        '--input_path', str(raw), '--output_path', str(output),
                        '--n_workers', os.environ.get('SLURM_CPUS_PER_TASK', '4'),
                        '--log_file', str(work / 'multiview/training-pretreatment.log')], check=True)
    import numpy as np
    processed = {}
    for path in sorted(output.glob('*/*/*/*.pkl')):
        with path.open('rb') as stream:
            x = pickle.load(stream)
        if not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.ndim != 3 or x.shape[1:] != (64, 64) or not len(x):
            raise ValueError(f'Invalid processed sequence: {path}')
        processed[tuple(path.parts[-4:-1])] = len(x)
    if {k[0] for k in processed} != subjects:
        raise ValueError('Training identity coverage incomplete.')
    takes = [f'nm-{i:02d}' for i in range(1, 7)] + ['bg-01', 'bg-02', 'cl-01', 'cl-02']
    nominal = {(s, t, f'{v:03d}') for s in subjects for t in takes for v in range(0, 181, 18)}
    report = {'source_archive_sha256': digest, 'training_subjects': sorted(subjects),
              'raw_sequences': len(counts), 'raw_frames': sum(counts.values()),
              'processed_sequences': len(processed), 'processed_frames': sum(processed.values()),
              'raw_missing': sorted(nominal - set(counts)),
              'processed_missing': sorted(nominal - set(processed)),
              'preprocessing': 'unchanged upstream datasets/pretreatment.py, 64x64',
              'data_root': str(output)}
    manifests = work / 'multiview/manifests'
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / 'CASIA-B-training-data.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
