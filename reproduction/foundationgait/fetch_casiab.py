#!/usr/bin/env python3
"""Acquire a versioned public CASIA-B mirror directly into OSCAR storage.

The official README URL is unreachable. Archive identity is recorded, but no
official archive checksum is available to establish byte-for-byte equivalence.
Only the official test identities are extracted; no training data is needed.
"""
import argparse
from collections import Counter
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from prepare import ROOT, digest

VERSION = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--raw-output', type=Path, help='Prefer compute-node temporary storage for the many tiny PNG files')
    parser.add_argument('--mirror', choices=['trnquanghuyn/casia-b', 'yeeandres/casiagdb'], default='yeeandres/casiagdb')
    parser.add_argument('--reference', type=Path, help='Explicit audited archive/gap reference; never invent missing sequences')
    args = parser.parse_args()
    work = args.work.resolve()
    downloads = work / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    ref = args.mirror
    url = f'https://www.kaggle.com/api/v1/datasets/download/{ref}?datasetVersionNumber={VERSION}'
    archive = downloads / f'CASIA-B-{ref.split("/")[0]}-v1.zip'
    # Preserve the first attempt for auditing instead of downloading it again.
    legacy = downloads / 'CASIA-B-kaggle-v1.zip'
    if ref == 'trnquanghuyn/casia-b' and legacy.exists() and not archive.exists():
        legacy.rename(archive)
    if not archive.exists():
        if shutil.disk_usage(work).free < 10 * 1024**3:
            raise ValueError('Need at least 10 GiB of free OSCAR space for acquisition and preprocessing.')
        part = archive.with_suffix('.zip.partial')
        print(f'Downloading public mirror directly onto OSCAR: {url}', flush=True)
        with urllib.request.urlopen(url, timeout=120) as src, part.open('wb') as dst:
            count = 0
            next_log = 64 * 1024**2
            while block := src.read(8 * 1024**2):
                dst.write(block)
                count += len(block)
                if count >= next_log:
                    print(f'Downloaded {count / 1024**2:.0f} MiB', flush=True)
                    next_log += 64 * 1024**2
        if not zipfile.is_zipfile(part):
            raise ValueError('Download did not return a ZIP archive; check access requirements.')
        part.replace(archive)
    metadata_url = f'https://www.kaggle.com/api/v1/datasets/view/{ref}'
    with urllib.request.urlopen(metadata_url, timeout=30) as src:
        metadata = json.load(src)
    split = json.loads((ROOT / 'datasets/CASIA-B/CASIA-B.json').read_text())
    subjects = set(split['TEST_SET'])
    conditions = [f'nm-{i:02d}' for i in range(1, 7)] + ['bg-01', 'bg-02', 'cl-01', 'cl-02']
    expected = {(s, c, f'{v:03d}') for s in subjects for c in conditions for v in range(0, 181, 18)}
    raw = args.raw_output.resolve() if args.raw_output else work / 'data/CASIA-B-raw'
    counts = Counter()
    selected = []
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            parts = PurePosixPath(entry.filename).parts
            if entry.is_dir() or len(parts) < 4 or parts[-4] not in subjects:
                continue
            sid, condition, view, name = parts[-4:]
            if (sid, condition, view) not in expected or not name.endswith('.png'):
                raise ValueError(f'Unexpected test data file: {entry.filename}')
            if not re.fullmatch(re.escape(f'{sid}-{condition}-{view}-') + r'\d+\.png', name):
                raise ValueError(f'Unexpected frame name: {entry.filename}')
            counts[(sid, condition, view)] += 1
            selected.append((entry, raw / sid / condition / view / name))
        missing = expected - set(counts)
        if missing:
            reference = json.loads(args.reference.read_text()) if args.reference else {}
            if digest(archive) != reference.get('raw_archive_sha256') or missing != set(map(tuple, reference.get('raw_missing_sequences', []))):
                raise ValueError(f'Mirror is missing {len(missing)} of the 5500 nominal test sequences: {sorted(missing)[:10]}')
            print(f'Archive matches explicit audited reference: {len(counts)} nonempty sequences; {len(missing)} absent nominal slots.', flush=True)
        print(f'Extracting {len(selected)} frames from {len(counts)} test sequences.', flush=True)
        for directory in {destination.parent for _, destination in selected}:
            directory.mkdir(parents=True, exist_ok=True)
        for i, (entry, destination) in enumerate(selected, 1):
            # Opening and fully reading members checks their ZIP CRCs. Paths are
            # reconstructed from validated names rather than trusting ZIP paths.
            if not destination.exists() or destination.stat().st_size != entry.file_size:
                temporary = destination.with_suffix('.png.partial')
                with source.open(entry) as src, temporary.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                temporary.replace(destination)
            if i % 50000 == 0:
                print(f'Extracted {i}/{len(selected)} test frames.', flush=True)
    provenance = {
        'source': f'https://www.kaggle.com/datasets/{ref}', 'version': VERSION,
        'download_url': url, 'official_readme_url': 'http://www.cbsr.ia.ac.cn/GaitDatasetB-silh.zip',
        'archive_bytes': archive.stat().st_size, 'archive_sha256': digest(archive),
        'mirror_metadata': metadata, 'test_subjects': sorted(subjects),
        'test_sequence_count': len(counts), 'test_frame_count': len(selected),
        'minimum_frames_per_sequence': min(counts.values()),
        'maximum_frames_per_sequence': max(counts.values()),
        'raw_root': str(raw),
        'nominal_test_sequence_count': 5500, 'absent_nominal_sequences': sorted(missing),
        'reference': str(args.reference) if args.reference else None,
        'limitation': 'Public mirror; equivalence to the unavailable official archive is not established by an official checksum.',
    }
    (work / 'CASIA-B-source.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Extracted original-layout test inputs to {raw}', flush=True)


if __name__ == '__main__':
    main()
