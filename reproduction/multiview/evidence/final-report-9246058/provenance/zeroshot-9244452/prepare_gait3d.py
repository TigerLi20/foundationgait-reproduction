#!/usr/bin/env python3
"""Download approved original Gait3D silhouettes and preprocess only on OSCAR."""
import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
FILE_ID = '1n4IN6-hRLVS6suqoUIWqIhBliY-ghBYF'
EXPECTED_SIZE = 6919133478


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'form':
            self.action = attrs.get('action')
        if tag == 'input' and attrs.get('type') == 'hidden':
            self.fields[attrs['name']] = attrs.get('value', '')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('Run on an OSCAR compute allocation.')
    work = args.work.resolve()
    downloads = work / 'multiview/downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    target = downloads / '2D_Silhouettes.zip'
    started = time.monotonic()
    if not target.exists():
        url = 'https://drive.google.com/uc?export=download&id=' + FILE_ID
        with urllib.request.urlopen(url, timeout=90) as stream:
            form = DownloadForm()
            form.feed(stream.read(65536).decode())
        if form.action != 'https://drive.usercontent.google.com/download':
            raise ValueError('No expected Drive download form; inspect access from OSCAR.')
        url = form.action + '?' + urllib.parse.urlencode(form.fields)
        part = target.with_suffix('.zip.partial')
        with urllib.request.urlopen(url, timeout=120) as src, part.open('wb') as dest:
            size = 0
            next_log = 512 * 1024**2
            while block := src.read(8 * 1024**2):
                dest.write(block)
                size += len(block)
                if size >= next_log:
                    print(f'Gait3D archive: downloaded {size / 1024**3:.2f} GiB', flush=True)
                    next_log += 512 * 1024**2
        if part.stat().st_size != EXPECTED_SIZE or not zipfile.is_zipfile(part):
            raise ValueError('Incomplete download or non-ZIP response.')
        part.replace(target)
    if target.stat().st_size != EXPECTED_SIZE:
        raise ValueError('Archive byte size differs from access audit.')
    with target.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    output = work / 'data/Gait3D-pkl'
    counts = Counter()
    with zipfile.ZipFile(target) as archive:
        selected = []
        for entry in archive.infolist():
            if entry.is_dir() or not entry.filename.endswith('.png'):
                continue
            parts = PurePosixPath(entry.filename).parts
            if '..' in parts or len(parts) < 4:
                raise ValueError('Unsafe archive member.')
            sid, camera, sequence, name = parts[-4:]
            if not sid.isdigit() or not camera.startswith('camid') or not sequence.startswith('seq'):
                raise ValueError(f'Unexpected silhouette layout: {entry.filename}')
            counts[(sid, camera, sequence)] += 1
            selected.append((entry, (sid, camera, sequence, name)))
        expanded = sum(e.file_size for e, _ in selected)
        print(f'ZIP inventory: {len(selected)} frames, {len(counts)} sequences, {expanded} expanded bytes.', flush=True)
        if len(counts) != 25309 or len(selected) != 3279239:
            raise ValueError('Original Gait3D archive counts differ from supplied README.')
        with tempfile.TemporaryDirectory(prefix='multiview-gait3d-', dir=os.environ.get('TMPDIR', '/tmp')) as tmp:
            raw = Path(tmp) / 'raw'
            if shutil.disk_usage(tmp).free < expanded + 5 * 1024**3:
                raise ValueError('Insufficient compute-node temporary storage.')
            for i, (entry, parts) in enumerate(selected, 1):
                dest = raw.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, dest.open('wb') as stream:
                    shutil.copyfileobj(src, stream)
                if i % 500000 == 0:
                    print(f'Extracted {i}/{len(selected)} Gait3D frames on compute-node temporary storage.', flush=True)
            subprocess.run([sys.executable, str(ROOT / 'datasets/pretreatment.py'),
                            '--input_path', str(raw), '--output_path', str(output),
                            '--n_workers', os.environ.get('SLURM_CPUS_PER_TASK', '4'),
                            '--log_file', str(work / 'multiview/gait3d-pretreatment.log')], check=True)
    subprocess.run([sys.executable, str(ROOT / 'reproduction/foundationgait/prepare.py'), 'check-data',
                    '--dataset', 'Gait3D', '--data', str(output),
                    '--output', str(work / 'multiview/manifests/Gait3D-test-validation.json')], check=True)
    report = {'file_id': FILE_ID, 'archive_bytes': target.stat().st_size, 'archive_sha256': digest,
              'raw_sequences': len(counts), 'raw_frames': sum(counts.values()), 'expanded_png_bytes': expanded,
              'data_root': str(output), 'elapsed_seconds': time.monotonic() - started,
              'synchronized_groups_verified': False}
    (work / 'Gait3D-source.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
