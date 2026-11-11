#!/usr/bin/env python3
"""Inventory downloaded CASIA-B mirrors without extracting or altering data."""
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import struct
import sys
import zipfile

from prepare import ROOT, digest

work = Path(sys.argv[1])
subjects = json.loads((ROOT / 'datasets/CASIA-B/CASIA-B.json').read_text())['TEST_SET']
conditions = [f'nm-{i:02d}' for i in range(1, 7)] + ['bg-01', 'bg-02', 'cl-01', 'cl-02']
expected = {(s, c, f'{v:03d}') for s in subjects for c in conditions for v in range(0, 181, 18)}
reports = []
for path in sorted((work / 'downloads').glob('*.zip')):
    counts = Counter()
    samples = []
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if len(parts) >= 4 and parts[-1].endswith('.png') and parts[-4].isdigit():
                key = tuple(parts[-4:-1])
                counts[key] += 1
                if len(samples) < 2:
                    with archive.open(entry) as stream:
                        header = stream.read(24)
                    samples.append({'name': entry.filename,
                                    'png_width_height': struct.unpack('>II', header[16:24])})
    test = {k for k in counts if k[0] in subjects}
    reports.append({'archive': path.name, 'sha256': digest(path),
                    'all_sequences': len(counts), 'all_frames': sum(counts.values()),
                    'test_sequences': len(test), 'test_frames': sum(counts[k] for k in test),
                    'missing_test_sequences': sorted(expected - test), 'sample_headers': samples})
result = {'archives': reports, 'shared_missing': sorted(set.intersection(
    *(set(map(tuple, r['missing_test_sequences'])) for r in reports))) if reports else []}
output = work / 'CASIA-B-mirror-audit.json'
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
