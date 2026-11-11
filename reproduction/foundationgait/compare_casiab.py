#!/usr/bin/env python3
"""Compare upstream-preprocessed arrays with the independently resized mirror."""
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import pickle
import sys
import zipfile

import cv2
import numpy as np

from prepare import ROOT, digest

work = Path(sys.argv[1])
reference = json.loads((ROOT / 'reproduction/foundationgait/casiab_reference.json').read_text())
archive_path = work / 'downloads/CASIA-B-kaggle-v1.zip'
if not archive_path.exists():
    archive_path = work / 'downloads/CASIA-B-trnquanghuyn-v1.zip'
assert digest(archive_path) == reference['processed_comparison_archive_sha256']
subjects = set(json.loads((ROOT / 'datasets/CASIA-B/CASIA-B.json').read_text())['TEST_SET'])
groups = defaultdict(list)
matched_frames = 0
mismatches = []
with zipfile.ZipFile(archive_path) as archive:
    for entry in archive.infolist():
        parts = PurePosixPath(entry.filename).parts
        if len(parts) >= 4 and parts[-4] in subjects and parts[-1].endswith('.png'):
            groups[tuple(parts[-4:-1])].append(entry)
    for i, (key, entries) in enumerate(sorted(groups.items()), 1):
        pkl = work / 'data/CASIA-B-pkl' / Path(*key) / f'{key[-1]}.pkl'
        with pkl.open('rb') as stream:
            actual = pickle.load(stream)
        expected = np.stack([cv2.imdecode(np.frombuffer(archive.read(entry), np.uint8), cv2.IMREAD_GRAYSCALE)
                             for entry in sorted(entries, key=lambda e: e.filename)])
        if not np.array_equal(actual, expected):
            mismatches.append({'sequence': key, 'actual_shape': actual.shape, 'expected_shape': expected.shape})
        else:
            matched_frames += len(actual)
        if i % 500 == 0:
            print(f'Compared {i}/{len(groups)} sequences; {len(mismatches)} mismatches.', flush=True)
result = {'compared_sequences': len(groups), 'matched_sequences': len(groups) - len(mismatches),
          'matched_frames': matched_frames, 'mismatches': mismatches,
          'meaning': 'Pixel equality after upstream preprocessing across two public mirrors; this is not an official-source checksum.'}
(work / 'CASIA-B-pixel-comparison.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
assert len(groups) == 5485 and matched_frames == 446551 and not mismatches, 'Public copies differ after preprocessing; investigate before benchmark claims.'
