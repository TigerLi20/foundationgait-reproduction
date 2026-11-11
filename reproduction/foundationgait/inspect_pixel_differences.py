#!/usr/bin/env python3
"""Quantify differences between the two public copies after preprocessing."""
import json
from pathlib import Path
import pickle
import sys
import zipfile

import cv2
import numpy as np

work = Path(sys.argv[1])
comparison = json.loads((work / 'CASIA-B-pixel-comparison.json').read_text())
results = []
with zipfile.ZipFile(work / 'downloads/CASIA-B-kaggle-v1.zip') as archive:
    names = archive.namelist()
    for mismatch in comparison['mismatches'][:10]:
        key = mismatch['sequence']
        prefix = 'output/' + '/'.join(key) + '/'
        selected = sorted(n for n in names if n.startswith(prefix) and n.endswith('.png'))
        with (work / 'data/CASIA-B-pkl' / Path(*key) / f'{key[-1]}.pkl').open('rb') as stream:
            actual = pickle.load(stream)
        expected = np.stack([cv2.imdecode(np.frombuffer(archive.read(n), np.uint8), cv2.IMREAD_GRAYSCALE) for n in selected])
        difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
        results.append({'sequence': key, 'shape': actual.shape,
                        'differing_frames': int(np.any(difference, axis=(1, 2)).sum()),
                        'differing_pixels': int(np.count_nonzero(difference)),
                        'total_pixels': int(difference.size), 'max_difference': int(difference.max()),
                        'mean_absolute_difference': float(difference.mean())})
output = {'sampled_mismatching_sequences': results}
(work / 'CASIA-B-pixel-differences.json').write_text(json.dumps(output, indent=2) + '\n')
print(json.dumps(output, indent=2), flush=True)
